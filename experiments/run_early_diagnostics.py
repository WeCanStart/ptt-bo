"""Rescore stored prefixes and assess surrogate predictions without new BO runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

HERE = Path(__file__).resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(job):
    source, archive, output, problem, split, seed, methods = job
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1', JAX_PLATFORMS='cpu')
    sys.path.insert(0, source)
    import numpy as np
    import torch
    from pttbo.applied import get_applied_problem
    from pttbo.tt import FourierBasis
    from pttbo.infer import PTTRegressor
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    import warnings

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    target = Path(output) / problem / str(split) / (str(seed) + '.json')
    if target.exists():
        record = json.loads(target.read_text(encoding='utf-8'))
        if (record['problem'], record['split'], record['seed']) != (problem, split, seed):
            raise ValueError('existing result mismatch: ' + str(target))
        return problem, split, seed
    prefix = f'{problem}/{split}/{seed}/'
    with zipfile.ZipFile(archive) as z:
        design = json.loads(z.read(prefix + 'design.json'))
        runs = {m: json.loads(z.read(prefix + m + '.json')) for m in methods}
        tests = {m: json.loads(z.read(prefix + m + '_test.json')) for m in methods}
    p = get_applied_problem(problem, split_seed=split)
    if design['split_info'] != p.split_info:
        raise ValueError('partition differs from original')
    scores, cache = {}, {}
    for method in methods:
        run, original = runs[method], tests[method]
        if ((run['problem'], run['split_seed'], run['seed'], run['method']) != (problem, split, seed, method)
                or len(run['X']) != 40 or len(run['y']) != 40 or run['X'][:8] != design['X']
                or run['split_info'] != p.split_info or original['split_info'] != p.split_info):
            raise ValueError(f'invalid source trajectory: {prefix}{method}')
        scores[method] = {}
        for budget in (12, 20, 40):
            index = int(np.argmin(run['y'][:budget]))
            if budget == 40:
                if index != original['selected_index'] or run['y'][index] != original['validation_loss']:
                    raise ValueError('original heldout selection mismatch')
                value = float(original['test_loss'])
            else:
                point = np.asarray(run['X'][index], dtype=float)
                key = point.tobytes()
                if key not in cache:
                    cache[key] = float(p.score_test(point))
                value = cache[key]
                if index == original['selected_index'] and not math.isclose(
                        value, float(original['test_loss']), rel_tol=1e-9, abs_tol=1e-10):
                    raise ValueError('repeated test evaluation differs')
            if not math.isfinite(value):
                raise ValueError('nonfinite heldout score')
            scores[method][str(budget)] = dict(index=index, validation_loss=float(run['y'][index]),
                                               test_loss=value)

    random_run = runs['random']
    X, y = np.asarray(random_run['X'], dtype=float), np.asarray(random_run['y'], dtype=float)
    Xtest, ytest = X[20:40], y[20:40]
    diagnostics = {}
    for n in (12, 20):
        Xtrain, ytrain = X[:n], y[:n]
        if len({tuple(row) for row in Xtrain}) != len(Xtrain) or any(
                tuple(row) in {tuple(t) for t in Xtrain} for row in Xtest):
            raise ValueError('duplicate surrogate train/test candidate')
        basis = [FourierBasis(5, .25) for _ in range(X.shape[1])]
        ptt = PTTRegressor(basis, rank=4, method='lafull', prior='anova', seed=seed, maxiter=1500)
        ptt.fit(Xtrain, ytrain)
        ptt_mu, ptt_sd = ptt.predict(Xtest)
        torch.manual_seed(seed)
        xt = torch.as_tensor(Xtrain, dtype=torch.float64)
        yt = torch.as_tensor(-ytrain, dtype=torch.float64).reshape(-1, 1)
        gp = SingleTaskGP(xt, yt, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        failure = None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                fit_gpytorch_mll(mll)
            except Exception as exc:
                failure = f'{type(exc).__name__}: {exc}'
        with torch.no_grad():
            posterior = gp.posterior(torch.as_tensor(Xtest, dtype=torch.float64))
            gp_mu = -posterior.mean.reshape(-1).cpu().numpy()
            gp_sd = posterior.variance.clamp_min(0).sqrt().reshape(-1).cpu().numpy()
        for name, mu, sd in (('ptt', ptt_mu, ptt_sd), ('gp', gp_mu, gp_sd)):
            if not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd < 0):
                raise ValueError(f'invalid surrogate output: {prefix}{name}/{n}')
            errors = mu - ytest
            diagnostics[f'{name}_{n}'] = dict(
                rmse=float(np.sqrt(np.mean(errors ** 2))),
                coverage95=float(np.mean(np.abs(errors) <= 1.95996398454 * sd)),
                interval_width95=float(np.mean(2 * 1.95996398454 * sd)),
                mean=mu.tolist(), std=sd.tolist(), truth=ytest.tolist(),
                fit_error=failure if name == 'gp' else None,
                beta=float(ptt.beta_cv) if name == 'ptt' else None)
    record = dict(problem=problem, split=split, seed=seed, split_info=p.split_info,
                  scores=scores, diagnostics=diagnostics)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp')
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
    os.replace(tmp, target)
    return problem, split, seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit-units', type=int, help='Only for technical smoke tests')
    args = ap.parse_args()
    source, archive, output = args.source.resolve(), args.archive.resolve(), args.output.resolve()
    if args.workers < 1 or (args.limit_units is not None and args.limit_units < 1):
        ap.error('invalid number of workers or units')
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError('source archive is corrupt')
        original = json.loads(z.read('manifest.json'))
    for name, expected in original['code_sha256'].items():
        if digest(source / name) != expected:
            raise ValueError('frozen source hash mismatch: ' + name)
    for name, expected in original['data_sha256'].items():
        files = {'uci_airfoil': 'airfoil.dat', 'uci_wine_red': 'winequality-red.csv',
                 'uci_abalone': 'abalone.data', 'uci_concrete': 'concrete.csv'}
        if digest(source / 'data/uci_independent' / files[name]) != expected:
            raise ValueError('source data hash mismatch: ' + name)
    plan = dict(kind='exploratory_early_budget_and_surrogate', archive_sha256=digest(archive),
                script_sha256=digest(HERE), analysis_sha256=digest(HERE.with_name('analyze_early_diagnostics.py')),
                original=original, budgets=[12, 20, 40],
                surrogate_train=[12, 20], surrogate_test_positions=[21, 40],
                limit_units=args.limit_units)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != plan:
            raise ValueError('manifest mismatch, select a new directory')
    else:
        manifest.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    jobs = [(str(source), str(archive), str(output), p, s, seed, original['methods'])
            for p in original['problems'] for s in original['splits']
            for seed in original['optimizer_seeds_by_split'][str(s)]]
    if args.limit_units:
        jobs = jobs[:args.limit_units]
    errors, started = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(unit, job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                identity = future.result()
                if i % 10 == 0 or i == len(jobs):
                    print(f'[{i}/{len(jobs)}] {identity} complete; {time.time()-started:.0f}s', flush=True)
            except Exception as exc:
                errors.append((futures[future][3:6], repr(exc)))
                print(f'FAILED {errors[-1]}', flush=True)
    if errors:
        raise SystemExit(json.dumps(errors, indent=2))
    print('All diagnostics completed.', flush=True)


if __name__ == '__main__':
    main()

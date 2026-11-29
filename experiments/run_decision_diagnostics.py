"""Replay local TR-PTT and compare EI choices on a shared evaluated candidate pool."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit(job):
    source, archive, output, problem, split, seed = job
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1')
    sys.path.insert(0, source)
    import numpy as np
    import torch
    import warnings
    from scipy.stats import spearmanr
    from pttbo.applied import get_applied_problem
    from pttbo.bo import TrustRegion, ei_min
    from pttbo.infer import PTTRegressor
    from pttbo.tt import FourierBasis
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from botorch.acquisition.analytic import LogExpectedImprovement
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    dest = Path(output) / problem / str(split) / f'{seed}.json'
    if dest.exists():
        existing = json.loads(dest.read_text(encoding='utf-8'))
        if (existing['problem'], existing['split'], existing['seed']) != (problem, split, seed):
            raise ValueError('existing output identity mismatch')
        return problem, split, seed
    prefix = f'{problem}/{split}/{seed}/'
    with zipfile.ZipFile(archive) as z:
        design = json.loads(z.read(prefix + 'design.json'))
        run = json.loads(z.read(prefix + 'tt_tr.json'))
    p = get_applied_problem(problem, split_seed=split)
    if (design['split_info'] != p.split_info or run['split_info'] != p.split_info or
            run['X'][:8] != design['X'] or len(run['y']) != 40):
        raise ValueError('source design, partition or trajectory mismatch')
    X = np.asarray(run['X'][:20], float); y = np.asarray(run['y'][:20], float)
    tr = TrustRegion(p.d); model = None
    for n in range(8, 21):
        c = X[int(np.argmin(y[:n]))]
        tlb, tub = np.clip(c - tr.L / 2, 0, 1), np.clip(c + tr.L / 2, 0, 1)
        s = tr.L
        while True:
            mlb, mub = np.clip(c - s, 0, 1), np.clip(c + s, 0, 1)
            inside = np.all((X[:n] >= mlb) & (X[:n] <= mub), axis=1)
            if inside.sum() >= min(20, n) or s >= 1.0:
                break
            s *= 1.25
        loc = lambda z: (z - mlb) / (mub - mlb)
        m = PTTRegressor([FourierBasis(5, .25) for _ in range(p.d)], rank=4,
                         method='lafull', prior='anova', seed=seed,
                         maxiter=1500 if model is None else 250)
        m.fit(loc(X[:n][inside]), y[:n][inside], warm=model,
              reselect_beta=(model is None or (n - 8) % 15 == 0))
        model = m
        if n < 20:
            tr.update(y[n], y[:n].min())
    rng = np.random.default_rng(seed + 2000003)
    candidates = tlb + rng.random((64, p.d)) * (tub - tlb)
    truth = np.asarray(p(candidates), float)
    if not np.isfinite(truth).all():
        raise ValueError('nonfinite candidate objective')
    best = float(y.min())
    p_mu, p_sd = model.predict(loc(candidates))
    p_ei = ei_min(p_mu, p_sd, best)
    torch.manual_seed(seed)
    xt = torch.as_tensor(loc(X[inside]), dtype=torch.float64)
    yt = torch.as_tensor(-y[inside], dtype=torch.float64).reshape(-1, 1)
    gp = SingleTaskGP(xt, yt, outcome_transform=Standardize(m=1))
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter('always')
        fit_gpytorch_mll(mll)
    gp.eval()
    ct = torch.as_tensor(loc(candidates), dtype=torch.float64)
    with torch.no_grad():
        post = gp.posterior(ct)
        g_mu = -post.mean.reshape(-1).cpu().numpy()
        g_sd = post.variance.clamp_min(0).sqrt().reshape(-1).cpu().numpy()
        g_logei = LogExpectedImprovement(gp, best_f=yt.max())(ct.unsqueeze(1)).cpu().numpy()
    for a in (p_mu, p_sd, p_ei, g_mu, g_sd, g_logei):
        if not np.isfinite(a).all():
            raise ValueError('nonfinite surrogate output')
    oracle_gain = max(0., best - float(truth.min()))
    def result(mu, sd, acquisition):
        chosen = int(np.argmax(acquisition)); gain = max(0., best - float(truth[chosen]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            corr = float(spearmanr(mu, truth).statistic)
        return dict(mu=mu.tolist(), sd=sd.tolist(), acquisition=acquisition.tolist(),
                    chosen_index=chosen, selected_truth=float(truth[chosen]), gain=gain,
                    oracle_gap=oracle_gain-gain,
                    gain_fraction_of_oracle=gain/oracle_gain if oracle_gain > 0 else None,
                    spearman=corr if np.isfinite(corr) else None)
    record = dict(problem=problem, split=split, seed=seed, n_train=20,
                  local_points=int(inside.sum()), tr_length=float(tr.L),
                  best=best, beta=float(model.beta_cv), lb=tlb.tolist(), ub=tub.tolist(),
                  model_lb=mlb.tolist(), model_ub=mub.tolist(), candidates=candidates.tolist(),
                  gp_fit_warnings=sorted({str(w.message) for w in fit_warnings}),
                  truth=truth.tolist(), oracle_gain=oracle_gain,
                  ptt=result(p_mu, p_sd, p_ei), gp=result(g_mu, g_sd, g_logei))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
    return problem, split, seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit-units', type=int)
    ap.add_argument('--start-split', type=int, default=600)
    ap.add_argument('--num-splits', type=int, default=5)
    args = ap.parse_args()
    if args.workers < 1 or args.num_splits < 1 or (args.limit_units is not None and args.limit_units < 1):
        ap.error('invalid workers/limit')
    source, archive, output = args.source.resolve(), args.archive.resolve(), args.output.resolve()
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError('corrupt source archive')
        original = json.loads(z.read('manifest.json'))
    for name, expected in original['code_sha256'].items():
        if digest(source / name) != expected:
            raise ValueError('source code mismatch: ' + name)
    names = ['uci_airfoil', 'uci_wine_red', 'uci_abalone', 'uci_concrete']
    splits = list(range(args.start_split, args.start_split+args.num_splits))
    if not set(names) <= set(original['problems']) or not set(splits) <= set(original['splits']):
        raise ValueError('unexpected original manifest')
    files = {'uci_airfoil': 'airfoil.dat', 'uci_wine_red': 'winequality-red.csv',
             'uci_abalone': 'abalone.data', 'uci_concrete': 'concrete.csv'}
    for name in names:
        if digest(source / 'data/uci_independent' / files[name]) != original['data_sha256'][name]:
            raise ValueError('source data mismatch: ' + name)
    plan = dict(kind='local_decision_diagnostics', archive_sha256=digest(archive),
                source_hashes=original['code_sha256'], data_hashes={n: original['data_sha256'][n] for n in names},
                script_sha256=digest(__file__), problems=names, splits=splits, n_train=20,
                pool_size=64, seed_offset=1000, candidate_rng_offset=2000003, limit_units=args.limit_units)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != plan:
        raise ValueError('manifest mismatch; choose another output')
    if not manifest.exists():
        manifest.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    jobs = [(str(source), str(archive), str(output), p, split, 10000*split+1000)
            for p in names for split in splits]
    if args.limit_units:
        jobs = jobs[:args.limit_units]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(unit, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f'[{i}/{len(jobs)}] {future.result()}', flush=True)
    print('Decision diagnostics completed.', flush=True)


if __name__ == '__main__':
    main()

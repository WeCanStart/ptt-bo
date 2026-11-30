"""Frozen, resumable BBOB study with common Sobol starts across five methods."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IDS = (2, 3, 5, 6, 7, 10, 12, 14, 15, 17, 21, 23)
METHODS = ('random', 'tt_tr', 'tt_tr_beta3', 'bt_turbo', 'bt_logei')
FILES = ('experiments/run_bbob_study.py', 'pttbo/bbob.py', 'pttbo/bo.py', 'pttbo/bo_botorch.py',
         'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/gp.py')


def save_new(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False); f.write('\n')


def install_fit_event_monitor(events):
    import botorch.fit as botorch_fit
    import warnings
    original_fit = botorch_fit.fit_gpytorch_mll
    def tracked_fit(*pos, **kw):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            try:
                return original_fit(*pos, **kw)
            except Exception as exc:
                events.append(dict(kind='exception', category=type(exc).__name__, message=str(exc)[:500]))
                raise
            finally:
                for w in seen:
                    events.append(dict(kind='warning', category=w.category.__name__, message=str(w.message)[:500]))
    botorch_fit.fit_gpytorch_mll = tracked_fit


def worker(args):
    import numpy as np
    from pttbo.bbob import BBOBProblem
    data = json.loads(args.design.read_text(encoding='utf-8'))
    prob = BBOBProblem(data['fid'], data['instance'], data['dimension'])
    X = np.asarray(data['X'], dtype=float)
    np.testing.assert_allclose(prob(X), data['initial_y'], rtol=1e-12, atol=1e-10)
    gp_fit_events = []
    if args.method == 'random':
        rest = np.random.default_rng(data['seed'] + 123456).random((args.budget-len(X), prob.d))
        all_x = np.vstack((X, rest)); y = prob(all_x)
        result = dict(X=all_x, y=y, t=[0.] * len(y))
    elif args.method in ('tt_tr', 'tt_tr_beta3'):
        from pttbo.bo import run_bo
        result = run_bo(prob, 'tt_eilf', args.budget, len(X), data['seed'], tr=True,
                        rank=4 if prob.d <= 12 else 2, initial_X=X,
                        tt_kw={'beta_grid': (3., 30., 300.)} if args.method == 'tt_tr_beta3' else None)
    else:
        # The existing adapter suppresses fit errors and retains initial parameters.
        # Capture warnings and raised errors while preserving that behavior.
        install_fit_event_monitor(gp_fit_events)
        from pttbo.bo_botorch import run_botorch
        result = run_botorch(prob, args.method, args.budget, len(X), data['seed'], initial_X=X)
    x, y = np.asarray(result['X']), np.asarray(result['y'])
    if x.shape != (args.budget, prob.d) or y.shape != (args.budget,) or not np.all(np.isfinite(y)):
        raise ValueError('Invalid result')
    np.testing.assert_allclose(x[:len(X)], X, rtol=0, atol=0)
    np.testing.assert_allclose(y[:len(X)], data['initial_y'], rtol=1e-12, atol=1e-10)
    save_new(args.output, dict(fid=data['fid'], dimension=prob.d, instance=data['instance'], seed=data['seed'],
                               method=args.method, fopt=prob.fopt, X=x.tolist(), y=y.tolist(),
                               t=list(map(float, result['t'])), gp_fit_events=gp_fit_events))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--worker', action='store_true')
    p.add_argument('--design', type=Path)
    p.add_argument('--method', choices=METHODS)
    p.add_argument('--budget', type=int)
    args = p.parse_args()
    if args.worker:
        if not args.design or not args.method or not args.budget:
            p.error('worker needs design, method and budget')
        worker(args); return
    import numpy as np
    from scipy.stats import qmc
    from pttbo.bbob import BBOBProblem
    ids = (6,) if args.smoke else IDS
    dims, instances, seeds = ((10,), (1,), (120,)) if args.smoke else ((10, 20), (1, 2), (120, 121))
    budget, n_init = (22, 20) if args.smoke else (60, 20)
    units = [(f, d, i, s) for f in ids for d in dims for i in instances for s in seeds]
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}
    plan = dict(kind='bbob_generalization_exploratory', ids=ids, dimensions=dims, instances=instances,
                optimizer_seeds=seeds, n_init=n_init, budget=budget, methods=METHODS,
                package_versions={n: version(n) for n in ('ioh', 'numpy', 'scipy', 'torch', 'botorch')},
                source_sha256=hashes, groups=[[2,10],[3,15],[5],[6],[7],[12],[14],[17],[21],[23]])
    manifest = out / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != json.loads(json.dumps(plan)):
            raise ValueError('Manifest differs; use another output directory')
    else:
        save_new(manifest, plan)
    for fid, dim, instance, seed in units:
        folder = out / f'f{fid:02d}_d{dim}_i{instance}_s{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'design.json'
        prob = BBOBProblem(fid, instance, dim)
        X = qmc.Sobol(dim, scramble=True, seed=seed).random_base2(5)[:n_init]
        design = dict(fid=fid, dimension=dim, instance=instance, seed=seed, X=X.tolist(),
                      initial_y=prob(X).tolist(), fopt=prob.fopt, problem_name=prob.name)
        if path.exists():
            existing = json.loads(path.read_text(encoding='utf-8'))
            if existing != design:
                raise ValueError(f'Design differs: {path}')
        else:
            save_new(path, design)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    def run(unit):
        fid, dim, instance, seed = unit
        folder = out / f'f{fid:02d}_d{dim}_i{instance}_s{seed}'
        for method in METHODS:
            result = folder / (method + '.json')
            if not result.exists():
                with (folder / (method + '.log')).open('a', encoding='utf-8') as log:
                    subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker',
                                    '--design', str(folder/'design.json'), '--method', method,
                                    '--budget', str(budget), '--output', str(result)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            r = json.loads(result.read_text(encoding='utf-8'))
            if (r['fid'], r['dimension'], r['instance'], r['seed'], r['method'], len(r['y'])) != (*unit, method, budget):
                raise ValueError(f'Incorrect result: {result}')
        return unit
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, unit) for unit in units]
        for i, f in enumerate(as_completed(futures), 1):
            print(f'[{i}/{len(units)}] {f.result()} {time.time()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()

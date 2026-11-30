"""Isolated paired primal/dual Laplace fit and prediction benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(a):
    import gc
    import numpy as np
    from experiments.run_cost_study import memory
    from pttbo.functions import get_problem
    from pttbo.infer import PTTRegressor
    from pttbo.tt import FourierBasis

    x = np.random.default_rng(a.seed).random((a.n, a.d))
    xt = np.random.default_rng(a.seed + 100000).random((64, a.d))
    y = get_problem('rosenbrock', a.d)(x)
    rank = 4 if a.d <= 10 else 2
    def fit(xx, yy, it):
        return PTTRegressor([FourierBasis(5, .25) for _ in range(a.d)], rank=rank,
                            method='lafull', beta=100., seed=a.seed, maxiter=it,
                            lafull_solver=a.solver).fit(xx, yy)
    warm = fit(x[:8], y[:8], 20)
    warm.predict(xt); del warm; gc.collect()
    before = memory()
    t = time.perf_counter(); model = fit(x, y, 250); t1 = time.perf_counter()
    mu, sd = model.predict(xt); t2 = time.perf_counter()
    mu2, sd2 = model.predict(xt); t3 = time.perf_counter()
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sd)) or np.any(sd < 0):
        raise ValueError('Invalid predictions')
    np.testing.assert_allclose(mu, mu2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sd, sd2, rtol=1e-12, atol=1e-12)
    record = dict(solver=a.solver, d=a.d, n=a.n, seed=a.seed, rank=rank,
                  p=sum(int(np.prod(s)) for s in model.shapes),
                  fit_seconds=t1-t, predict_seconds=t2-t1, repeat_seconds=t3-t2,
                  memory_before=before, memory_after=memory(), mean=mu.tolist(), sd=sd.tolist())
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--solver', choices=('primal', 'dual'))
    p.add_argument('--d', type=int)
    p.add_argument('--n', type=int)
    p.add_argument('--seed', type=int)
    a = p.parse_args()
    if a.worker:
        if None in (a.solver, a.d, a.n, a.seed):
            p.error('worker requires solver, d, n, seed')
        worker(a); return
    a.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    jobs = [(d, n, seed, solver) for d in (6, 10, 20) for n in (20, 150)
            for seed in (90, 91) for solver in ('primal', 'dual')]
    random.Random(9201).shuffle(jobs)
    names = ('experiments/run_dual_cost.py', 'experiments/run_cost_study.py',
             'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/functions.py')
    plan = dict(jobs=jobs, beta=100., queries=64, maxiter=250,
                sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names})
    (a.output / 'manifest.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    for d, n, seed, solver in jobs:
        print(d, n, seed, solver, flush=True)
        dest = a.output / f'd{d}_n{n}_s{seed}_{solver}.json'
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', '--output', str(dest),
                        '--d', str(d), '--n', str(n), '--seed', str(seed), '--solver', solver],
                       cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()

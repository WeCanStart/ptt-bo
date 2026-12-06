"""Sequential primal/dual scaling: fit and common small/large prediction batches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FILES = ('experiments/run_dual_scaling.py', 'experiments/run_cost_study.py',
         'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/functions.py')


def save_new(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False); f.write('\n')


def worker(a):
    import gc
    import numpy as np
    from experiments.run_cost_study import memory
    from pttbo.functions import get_problem
    from pttbo.infer import PTTRegressor
    from pttbo.tt import FourierBasis
    record = dict(d=a.d, n=a.n, seed=a.seed, solver=a.solver, status='failed')
    try:
        x = np.random.default_rng(a.seed).random((a.n, a.d))
        y = get_problem('rosenbrock', a.d)(x)
        query = np.random.default_rng(a.seed + 100000).random((2000, a.d))
        rank = 4 if a.d <= 10 else 2
        def fit(xx, yy, it):
            return PTTRegressor([FourierBasis(5, .25) for _ in range(a.d)], rank=rank,
                                method='lafull', beta=100., seed=a.seed, maxiter=it,
                                lafull_solver=a.solver).fit(xx, yy)
        warm = fit(x[:8], y[:8], 20); warm.predict(query[:64]); del warm; gc.collect()
        before = memory()
        t0=time.perf_counter(); model=fit(x, y, 250); t1=time.perf_counter()
        mu64, sd64=model.predict(query[:64]); t2=time.perf_counter()
        mu, sd=model.predict(query); t3=time.perf_counter()
        if not all(np.isfinite(z).all() for z in (mu64, sd64, mu, sd)) or np.any(sd<0):
            raise ValueError('Invalid predictions')
        np.testing.assert_allclose(mu64, mu[:64], rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(sd64, sd[:64], rtol=1e-10, atol=1e-8)
        record.update(status='ok', rank=rank, p=sum(int(np.prod(s)) for s in model.shapes),
                      fit_seconds=t1-t0, predict64_seconds=t2-t1, predict2000_seconds=t3-t2,
                      memory_before=before, memory_after=memory(), mean=mu.tolist(), sd=sd.tolist())
    except Exception:
        record['error'] = traceback.format_exc()
    save_new(a.output, record)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--worker', action='store_true')
    p.add_argument('--solver', choices=('primal','dual'))
    p.add_argument('--d', type=int); p.add_argument('--n', type=int); p.add_argument('--seed', type=int)
    a=p.parse_args()
    if a.worker:
        if None in (a.solver, a.d, a.n, a.seed): p.error('worker needs solver,d,n,seed')
        worker(a); return
    dims, ns, seeds = ((6,), (20,), (310,)) if a.smoke else ((6,10,20), (20,150,800,1600), (310,311,312))
    jobs=[(d,n,seed,solver) for d in dims for n in ns for seed in seeds for solver in ('primal','dual')]
    random.Random(94721).shuffle(jobs)
    plan=dict(kind='dual_scaling', jobs=jobs, queries=[64,2000], beta=100., maxiter=250, smoke=a.smoke,
              versions={x:version(x) for x in ('numpy','scipy')}, python=sys.executable,
              source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES})
    out=a.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    manifest=out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != json.loads(json.dumps(plan)):
            raise ValueError('Manifest differs; use another directory')
    else:
        save_new(manifest, plan)
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    for index,(d,n,seed,solver) in enumerate(jobs,1):
        target=out/f'd{d}_n{n}_s{seed}_{solver}.json'
        if not target.exists():
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',
                            '--d',str(d),'--n',str(n),'--seed',str(seed),
                            '--solver',solver,'--output',str(target)], cwd=ROOT, env=env, check=True)
        record=json.loads(target.read_text(encoding='utf-8'))
        if (record['d'],record['n'],record['seed'],record['solver']) != (d,n,seed,solver):
            raise ValueError('Record identity mismatch')
        print(f'[{index}/{len(jobs)}] {d} {n} {seed} {solver}: {record["status"]}', flush=True)


if __name__ == '__main__':
    main()

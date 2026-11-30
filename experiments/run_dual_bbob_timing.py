"""Sequential, paired full-BO timing with fixed new BBOB instances."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FILES = ('experiments/run_dual_bbob_timing.py', 'experiments/run_cost_study.py',
         'pttbo/bbob.py', 'pttbo/bo.py', 'pttbo/gp.py', 'pttbo/infer.py', 'pttbo/tt.py')
IDS = (2, 5, 6, 7, 14, 17, 21, 23)


def save_new(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False); f.write('\n')


def worker(args):
    import numpy as np
    from experiments.run_cost_study import memory
    from pttbo.bbob import BBOBProblem
    from pttbo.bo import run_bo
    design = json.loads(args.design.read_text(encoding='utf-8'))
    fid, dim, instance, seed = (design[k] for k in ('fid', 'dimension', 'instance', 'seed'))
    prob = BBOBProblem(fid, instance, dim)
    initial = np.asarray(design['X'], float)
    np.testing.assert_allclose(prob(initial), design['initial_y'], rtol=1e-12, atol=1e-10)
    start = time.perf_counter()
    result = run_bo(prob, 'tt_eilf', args.budget, len(initial), seed, tr=True,
                    rank=4 if dim <= 12 else 2, initial_X=initial,
                    tt_kw={'lafull_solver': args.solver})
    wall = time.perf_counter()-start
    X, y = np.asarray(result['X']), np.asarray(result['y'])
    if X.shape != (args.budget, dim) or y.shape != (args.budget,) or not np.isfinite(y).all():
        raise ValueError('Invalid trajectory')
    np.testing.assert_allclose(X[:len(initial)], initial, atol=0, rtol=0)
    np.testing.assert_allclose(prob(X), y, rtol=1e-11, atol=1e-8)
    save_new(args.output, dict(fid=fid, dimension=dim, instance=instance, seed=seed,
                              solver=args.solver, budget=args.budget, fopt=prob.fopt,
                              X=X.tolist(), y=y.tolist(), step_seconds=sum(result['t']),
                              wall_seconds=wall, times=list(map(float, result['t'])), memory=memory()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--worker', action='store_true')
    p.add_argument('--design', type=Path)
    p.add_argument('--solver', choices=('primal', 'dual'))
    p.add_argument('--budget', type=int)
    args = p.parse_args()
    if args.worker:
        if not args.design or not args.solver or not args.budget:
            p.error('worker needs design, solver and budget')
        worker(args); return
    import numpy as np
    from scipy.stats import qmc
    from pttbo.bbob import BBOBProblem
    ids, dims, instances, seeds, budget = ((6,), (10,), (3,), (220,), 22) if args.smoke else (
        IDS, (10, 20), (3, 4), (220, 221), 40)
    units = [(f,d,i,s) for f in ids for d in dims for i in instances for s in seeds]
    rng = random.Random(94720); rng.shuffle(units)
    orders = [('dual','primal') if rng.getrandbits(1) else ('primal','dual') for _ in units]
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL', NUMEXPR_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    plan = dict(kind='paired_dual_timing_bbob', units=units, orders=orders, n_init=20, budget=budget,
                smoke=args.smoke, versions={x:version(x) for x in ('ioh','numpy','scipy')},
                python=sys.executable, processor=os.environ.get('PROCESSOR_IDENTIFIER'),
                source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES})
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    manifest = out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != json.loads(json.dumps(plan)):
            raise ValueError('Manifest differs; use another directory')
    else:
        save_new(manifest, plan)
    for fid, dim, instance, seed in units:
        folder = out/f'f{fid:02d}_d{dim}_i{instance}_s{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        prob = BBOBProblem(fid, instance, dim)
        X = qmc.Sobol(dim, scramble=True, seed=seed).random_base2(5)[:20]
        design = dict(fid=fid, dimension=dim, instance=instance, seed=seed,
                      X=X.tolist(), initial_y=prob(X).tolist(), fopt=prob.fopt)
        if (folder/'design.json').exists():
            if json.loads((folder/'design.json').read_text(encoding='utf-8')) != design:
                raise ValueError('Existing design mismatch')
        else:
            save_new(folder/'design.json', design)
    first = out/f'f{units[0][0]:02d}_d{units[0][1]}_i{units[0][2]}_s{units[0][3]}'/'design.json'
    for solver in ('primal', 'dual'):
        target=out/f'warmup_{solver}.json'
        if not target.exists():
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker','--design',str(first),
                            '--solver',solver,'--budget','22','--output',str(target)], cwd=ROOT, env=env, check=True)
    started = time.time()
    for index, (unit, order) in enumerate(zip(units, orders), 1):
        fid, dim, instance, seed = unit
        folder = out/f'f{fid:02d}_d{dim}_i{instance}_s{seed}'
        for solver in order:
            target=folder/(solver+'.json')
            if not target.exists():
                with (folder/(solver+'.log')).open('a', encoding='utf-8') as log:
                    subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',
                                    '--design',str(folder/'design.json'),'--solver',solver,
                                    '--budget',str(budget),'--output',str(target)], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            record=json.loads(target.read_text(encoding='utf-8'))
            if (record['fid'],record['dimension'],record['instance'],record['seed'],record['solver'],record['budget']) != (*unit,solver,budget):
                raise ValueError('Existing result mismatch: '+str(target))
        print(f'[{index}/{len(units)}] {unit} {time.time()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()

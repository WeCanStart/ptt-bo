"""Run a resumable, recorded exploratory batch of applied benchmark jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONTINUOUS = ('lasso_diabetes', 'lasso_breast', 'hgb_breast', 'hgb_digits', 'lj6_soft', 'pendulum')
POOLS = ('agnp', 'photo_pce10')
METHODS = ('random', 'tt_tr', 'bt_turbo', 'bt_logei', 'hebo', 'saasbo')
POOL_METHODS = ('random', 'ptt_ei', 'gp_ei')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--hebo-python', required=True)
    ap.add_argument('--olympus', type=Path, required=True, help='Path to Olympus checkout')
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--n-init', type=int, default=8)
    ap.add_argument('--budget', type=int, default=20)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--problems', default=','.join(CONTINUOUS))
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--pools', default=','.join(POOLS))
    ap.add_argument('--pool-methods', default=','.join(POOL_METHODS))
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(','))
    def selection(text, available, label):
        selected = tuple(filter(None, text.split(',')))
        if len(set(selected)) != len(selected) or set(selected) - set(available):
            ap.error(f'invalid or duplicate {label}')
        return selected
    problems = selection(args.problems, CONTINUOUS, 'problems')
    methods = selection(args.methods, METHODS, 'methods')
    pool_names = selection(args.pools, POOLS, 'pools')
    pool_methods = selection(args.pool_methods, POOL_METHODS, 'pool methods')
    if not (problems and methods) and not (pool_names and pool_methods):
        ap.error('select at least one problem/method combination')
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        ap.error('seeds must be distinct nonnegative integers')
    if not 2 <= args.n_init <= args.budget or args.workers < 1:
        ap.error('require 2 <= n-init <= budget and workers >= 1')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pools = {p: (args.olympus / 'src' / 'olympus' / 'datasets' / ('dataset_' + p) / 'data.csv').resolve()
             for p in pool_names}
    for path in pools.values():
        if not path.is_file():
            ap.error(f'data not found: {path}')
    if not Path(args.hebo_python).is_file():
        ap.error(f'HEBO Python not found: {args.hebo_python}')
    files = ('experiments/run_applied_batch.py', 'experiments/run_baseline.py', 'experiments/run_measured_pool.py',
             'pttbo/applied.py', 'pttbo/functions.py', 'pttbo/bo.py', 'pttbo/bo_botorch.py',
             'pttbo/tt.py', 'pttbo/infer.py', 'pttbo/gp.py')
    version_script = ("import json,platform,importlib.metadata as m; "
                      "names=['numpy','scipy','scikit-learn','gymnasium','torch','gpytorch']; "
                      "print(json.dumps({'python':platform.python_version(),**{n:m.version(n) for n in names}}))")
    env_versions = {}
    for name, python in (('ttgp', sys.executable), ('hebo', args.hebo_python)):
        result = subprocess.run([python, '-c', version_script], capture_output=True, text=True, check=True)
        env_versions[name] = json.loads(result.stdout)
    plan = dict(kind='exploratory', problems=problems, pools=pool_names, methods=methods, pool_methods=pool_methods,
                seeds=seeds, n_init=args.n_init, budget=args.budget, evaluator=sys.executable,
                hebo_python=str(Path(args.hebo_python).resolve()), code_sha256={p: digest(ROOT / p) for p in files},
                data_sha256={p: digest(f) for p, f in pools.items()}, environments=env_versions,
                heldout_rule='score argmin(validation loss) once per run after all optimization jobs finish')
    plan = json.loads(json.dumps(plan))
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != plan:
            raise SystemExit('Manifest differs: use a new output directory (existing results remain untouched).')
    else:
        with manifest.open('x', encoding='utf-8') as f:
            json.dump(plan, f, indent=2)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env.update(MKL_THREADING_LAYER='SEQUENTIAL', PYTHONIOENCODING='utf-8', JAX_PLATFORMS='cpu')
    jobs = []
    for problem in problems:
        for seed in seeds:
            directory = output / problem / str(seed)
            directory.mkdir(parents=True, exist_ok=True)
            design = directory / 'design.json'
            if design.exists():
                d = json.loads(design.read_text(encoding='utf-8'))
                if (d['problem'], d['seed'], d['n_init']) != (problem, seed, args.n_init):
                    raise SystemExit(f'Design mismatch: {design}')
            else:
                cmd = [sys.executable, str(ROOT / 'experiments/run_baseline.py'), 'prepare', '--problem', problem,
                       '--seed', str(seed), '--n-init', str(args.n_init), '--output', str(design)]
                print(f'Preparing {problem} seed={seed}', flush=True)
                subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            for method in methods:
                target = directory / (method + '.json')
                python = args.hebo_python if method == 'hebo' else sys.executable
                cmd = [python, str(ROOT / 'experiments/run_baseline.py'), 'run', '--design', str(design),
                       '--method', method, '--budget', str(args.budget), '--output', str(target)]
                if method == 'hebo':
                    cmd.extend(['--evaluator-python', sys.executable])
                jobs.append((problem, seed, method, target, cmd))
    for problem in pool_names:
        for seed in seeds:
            directory = output / ('olympus_' + problem) / str(seed)
            directory.mkdir(parents=True, exist_ok=True)
            for method in pool_methods:
                target = directory / (method + '.json')
                cmd = [sys.executable, str(ROOT / 'experiments/run_measured_pool.py'), '--dataset', problem,
                       '--data', str(pools[problem]), '--method', method, '--seed', str(seed),
                       '--n-init', str(args.n_init), '--budget', str(args.budget), '--output', str(target)]
                jobs.append((problem, seed, method, target, cmd))

    def execute(job):
        problem, seed, method, target, cmd = job
        if target.exists():
            r = json.loads(target.read_text(encoding='utf-8'))
            expected_problem = 'olympus_' + problem if problem in pool_names else problem
            if ((r['problem'], r['seed'], r['method'], r['n_init'], r['budget']) !=
                    (expected_problem, seed, method, args.n_init, args.budget)
                    or len(r['y']) != args.budget or len(r['X']) != args.budget):
                return job, 'INVALID EXISTING RESULT', 0
            return job, 'SKIPPED', 0
        t = time.time()
        with target.with_suffix('.log').open('a', encoding='utf-8') as log:
            log.write('\n--- new attempt ---\n'); log.flush()
            p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        return job, 'OK' if p.returncode == 0 else f'FAILED exit={p.returncode}', time.time() - t

    print(f'Plan recorded: {len(jobs)} runs; {args.workers} workers; {output}', flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(execute, j) for j in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            job, status, seconds = future.result()
            problem, seed, method, target, _ = job
            print(f'[{i}/{len(jobs)}] {problem} seed={seed} {method}: {status} ({seconds:.1f}s)', flush=True)
            if status not in ('OK', 'SKIPPED'):
                failures.append(str(target.with_suffix('.log')))
    if failures:
        print('Incomplete; inspect logs:\n' + '\n'.join(failures), flush=True)
        raise SystemExit(1)
    score_jobs = [j for j in jobs if j[0] in ('lasso_diabetes', 'lasso_breast', 'hgb_breast', 'hgb_digits', 'pendulum')]
    def score(job):
        problem, seed, method, target, _ = job
        test_out = target.with_name(method + '_test.json')
        if test_out.exists():
            r = json.loads(test_out.read_text(encoding='utf-8'))
            return job, 'SKIPPED' if (r['problem'], r['method'], r['seed']) == (problem, method, seed) else 'INVALID'
        cmd = [sys.executable, str(ROOT / 'experiments/run_baseline.py'), 'score-test',
               '--result', str(target), '--output', str(test_out)]
        with test_out.with_suffix('.log').open('a', encoding='utf-8') as log:
            p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        return job, 'OK' if p.returncode == 0 else f'FAILED exit={p.returncode}'
    if score_jobs:
        print(f'Optimization complete; evaluating {len(score_jobs)} fixed held-out configurations.', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(score, j) for j in score_jobs]
            for i, future in enumerate(as_completed(futures), 1):
                job, status = future.result()
                problem, seed, method, target, _ = job
                print(f'[held-out {i}/{len(score_jobs)}] {problem} seed={seed} {method}: {status}', flush=True)
                if status not in ('OK', 'SKIPPED'):
                    failures.append(str(target.with_name(method + '_test.log')))
    if failures:
        print('Incomplete held-out evaluations; inspect logs:\n' + '\n'.join(failures), flush=True)
        raise SystemExit(1)
    print('All jobs completed.', flush=True)


if __name__ == '__main__':
    main()

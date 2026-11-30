"""Re-run E14 with shared Sobol designs and resumable, recorded trajectories."""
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
RUNNER = ROOT / 'experiments/run_baseline.py'
FILES = ('experiments/run_e14_paired.py', 'experiments/analyze_e14_paired.py',
         'experiments/run_baseline.py', 'pttbo/functions.py', 'pttbo/applied.py',
         'pttbo/bo.py', 'pttbo/bo_botorch.py', 'pttbo/tt.py', 'pttbo/infer.py', 'pttbo/gp.py')
PROBLEMS = ('rosenbrock20', 'dixonprice20', 'levy20', 'levy10', 'levy10_rot',
            'ackley10', 'griewank10', 'michalewicz10', 'rastrigin10')
METHODS = ('random', 'tt_tr', 'bt_turbo', 'bt_logei')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', default='20,21,22,23,24')
    parser.add_argument('--problems', default=','.join(PROBLEMS))
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--n-init', type=int, default=20)
    parser.add_argument('--budget-10', type=int, default=150)
    parser.add_argument('--budget-20', type=int, default=200)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    problems, methods = args.problems.split(','), args.methods.split(',')
    if (not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds)
            or not problems or not set(problems) <= set(PROBLEMS) or len(set(problems)) != len(problems)
            or not methods or not set(methods) <= set(METHODS) or len(set(methods)) != len(methods)
            or not 2 <= args.n_init <= min(args.budget_10, args.budget_20) or args.workers < 1):
        parser.error('invalid parameters')
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL', JAX_PLATFORMS='cpu',
               PYTHONIOENCODING='utf-8')
    version_cmd = ("import json,platform,importlib.metadata as m; "
                   "print(json.dumps(dict(python=platform.python_version(),"
                   "**{p:m.version(p) for p in ('numpy','scipy','torch','botorch','jax')})))")
    versions = json.loads(subprocess.run([sys.executable, '-c', version_cmd], check=True,
                                         capture_output=True, text=True, env=env).stdout)
    plan = dict(kind='exploratory_paired_e14', problems=problems, seeds=seeds, methods=methods,
                n_init=args.n_init, budgets={p: args.budget_20 if p.endswith('20') else args.budget_10
                                            for p in problems}, versions=versions,
                code_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FILES})
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != plan:
            raise SystemExit('Manifest differs; choose a new output directory')
    else:
        manifest.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')

    def call(cmd, log):
        with log.open('a', encoding='utf-8') as stream:
            stream.write('\n--- attempt ---\n'); stream.flush()
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'exit={proc.returncode}, see {log}')

    def unit(job):
        problem, seed = job
        directory = output / problem / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        design = directory / 'design.json'
        if not design.exists():
            call([sys.executable, str(RUNNER), 'prepare', '--problem', problem, '--seed', str(seed),
                  '--n-init', str(args.n_init), '--output', str(design)], directory / 'design.log')
        d = json.loads(design.read_text(encoding='utf-8'))
        if (d['problem'], d['seed'], d['n_init']) != (problem, seed, args.n_init):
            raise ValueError(f'design mismatch: {design}')
        for method in methods:
            path = directory / (method + '.json')
            if not path.exists():
                call([sys.executable, str(RUNNER), 'run', '--design', str(design), '--method', method,
                      '--budget', str(plan['budgets'][problem]), '--output', str(path)], directory / (method + '.log'))
            r = json.loads(path.read_text(encoding='utf-8'))
            if ((r['problem'], r['seed'], r['method'], r['budget']) !=
                    (problem, seed, method, plan['budgets'][problem]) or
                    len(r['y']) != plan['budgets'][problem] or r['X'][:args.n_init] != d['X']):
                raise ValueError(f'result mismatch: {path}')
        return problem, seed

    jobs = [(problem, seed) for problem in problems for seed in seeds]
    print(f'Planned {len(jobs)} paired units and {len(jobs)*len(methods)} runs', flush=True)
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(unit, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f'[{i}/{len(jobs)}] {future.result()} complete; {time.time()-started:.0f}s', flush=True)
    print('All optimization runs completed.', flush=True)


if __name__ == '__main__':
    main()

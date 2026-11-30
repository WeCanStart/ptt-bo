"""Run a frozen, resumable paired split study; score held-out data only afterwards."""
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
sys.path.insert(0, str(ROOT))
RUNNER = ROOT / 'experiments' / 'run_baseline.py'
FILES = ('experiments/run_split_study.py', 'experiments/analyze_split_study.py',
         'experiments/run_baseline.py', 'pttbo/applied.py',
         'pttbo/functions.py', 'pttbo/bo.py', 'pttbo/bo_botorch.py', 'pttbo/tt.py',
         'pttbo/infer.py', 'pttbo/gp.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--splits', default=','.join(map(str, range(100, 130))))
    parser.add_argument('--seeds', default='1000,1001')
    parser.add_argument('--problems', default='hgb_digits,hgb_breast')
    parser.add_argument('--methods', default='random,tt_tr,bt_turbo')
    parser.add_argument('--n-init', type=int, default=8)
    parser.add_argument('--budget', type=int, default=40)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    splits = [int(x) for x in args.splits.split(',')]
    seeds = [int(x) for x in args.seeds.split(',')]
    problems, methods = args.problems.split(','), args.methods.split(',')
    if (not splits or not seeds or min(splits + seeds) < 0 or len(set(splits)) != len(splits)
            or len(set(seeds)) != len(seeds) or len(set(problems)) != len(problems)
            or len(set(methods)) != len(methods) or not set(problems) <= {'hgb_digits', 'hgb_breast', 'pendulum',
                'uci_airfoil', 'uci_wine_red', 'uci_abalone', 'uci_concrete', 'uci_auto_mpg', 'uci_real_estate', 'uci_yacht',
                'uci_forest_fires', 'uci_energy', 'uci_power_plant'}
            or not set(methods) <= {'random', 'tt_tr', 'tt_tr_sd05', 'tt_tr_cold', 'tt_tr_beta12', 'tt_tr_cold_beta12', 'tt_tr_mixed', 'tt_tr_multiscale', 'tt_tr_transport', 'tt_tr_beta30', 'tt_tr_beta3', 'bt_turbo', 'bt_logei'}
            or not 2 <= args.n_init <= args.budget or args.workers < 1):
        parser.error('invalid study parameters')
    seeds_by_split = {str(split): [seed + 10000 * split for seed in seeds] for split in splits}
    actual_seeds = [seed for values in seeds_by_split.values() for seed in values]
    if len(set(actual_seeds)) != len(actual_seeds) or max(actual_seeds) >= 2**32:
        parser.error('derived optimizer seeds must be distinct and below 2**32')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL', JAX_PLATFORMS='cpu',
               PYTHONIOENCODING='utf-8')
    versions = subprocess.run([sys.executable, '-c',
        "import json,platform,importlib.metadata as m; print(json.dumps(dict(python=platform.python_version(),"
        "**{p:m.version(p) for p in ('numpy','scipy','scikit-learn','torch','botorch','jax','gymnasium')})))"],
        check=True, capture_output=True, text=True, env=env)
    from sklearn.datasets import load_breast_cancer, load_digits
    datasets = {'hgb_digits': load_digits, 'hgb_breast': load_breast_cancer}
    data_hash = {}
    for name in problems:
        if name.startswith('uci_'):
            from pttbo.applied import UCIRegressionProblem
            dataset = name.removeprefix('uci_')
            folder = ('uci_fresh' if dataset in ('forest_fires', 'energy', 'power_plant') else
                      'uci_ablation' if dataset in ('auto_mpg', 'real_estate', 'yacht') else 'uci_independent')
            data_file = ROOT / 'data' / folder / UCIRegressionProblem.FILES[dataset]
            data_hash[name] = digest(data_file)
        elif name != 'pendulum':
            dataset = datasets[name]()
            data_hash[name] = hashlib.sha256(dataset.data.tobytes() + dataset.target.tobytes()).hexdigest()
    plan = dict(kind='exploratory_paired_split_study', problems=problems, methods=methods,
                splits=splits, seeds=seeds, optimizer_seeds_by_split=seeds_by_split,
                n_init=args.n_init, budget=args.budget,
                test_fraction=0.2, versions=json.loads(versions.stdout),
                split_model={name: ('independent_synthetic_episodes' if name == 'pendulum'
                                    else 'grouped_resampled_data' if name.startswith('uci_')
                                    else 'resampled_data') for name in problems},
                code_sha256={name: digest(ROOT / name) for name in FILES}, data_sha256=data_hash,
                heldout_rule='argmin validation after all optimization jobs')
    manifest = output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != plan:
            raise SystemExit('Manifest differs; use a new output directory')
    else:
        manifest.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    units = [(p, split, seed) for p in problems for split in splits for seed in seeds_by_split[str(split)]]

    def call(cmd, log):
        with log.open('a', encoding='utf-8') as f:
            f.write('\n--- attempt ---\n'); f.flush()
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'exit {result.returncode}; inspect {log}')

    def optimize(unit):
        problem, split, seed = unit
        folder = output / problem / str(split) / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        design = folder / 'design.json'
        if not design.exists():
            call([sys.executable, str(RUNNER), 'prepare', '--problem', problem, '--split-seed', str(split),
                  '--seed', str(seed), '--n-init', str(args.n_init), '--output', str(design)], folder / 'design.log')
        d = json.loads(design.read_text(encoding='utf-8'))
        if (d['problem'], d['split_seed'], d['seed'], d['n_init']) != (problem, split, seed, args.n_init):
            raise ValueError(f'design mismatch: {design}')
        for method in methods:
            result = folder / (method + '.json')
            if not result.exists():
                call([sys.executable, str(RUNNER), 'run', '--design', str(design), '--method', method,
                      '--budget', str(args.budget), '--output', str(result)], folder / (method + '.log'))
            record = json.loads(result.read_text(encoding='utf-8'))
            if ((record['problem'], record['split_seed'], record['seed'], record['method'],
                 record['n_init'], record['budget']) != (problem, split, seed, method, args.n_init, args.budget)
                    or len(record['y']) != args.budget or record['X'][:args.n_init] != d['X']):
                raise ValueError(f'result mismatch: {result}')
            if record.get('split_info') != d.get('split_info'):
                raise ValueError(f'partition metadata mismatch: {result}')
        return unit

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(optimize, unit) for unit in units]
        for i, future in enumerate(as_completed(futures), 1):
            print(f'[{i}/{len(units)}] {future.result()} complete; {time.time()-started:.0f}s elapsed', flush=True)
    print('All optimization complete; scoring selected configurations.', flush=True)
    jobs = [(p, split, seed, method) for p, split, seed in units for method in methods]

    def score(job):
        problem, split, seed, method = job
        folder = output / problem / str(split) / str(seed)
        result, target = folder / (method + '.json'), folder / (method + '_test.json')
        if not target.exists():
            call([sys.executable, str(RUNNER), 'score-test', '--result', str(result), '--output', str(target)],
                 folder / (method + '_test.log'))
        data = json.loads(target.read_text(encoding='utf-8'))
        record = json.loads(result.read_text(encoding='utf-8'))
        index = data['selected_index']
        if ((data['problem'], data['split_seed'], data['seed'], data['method']) != job
                or data['validation_loss'] != min(record['y']) or record['y'][index] != min(record['y'])
                or data.get('split_info') != record.get('split_info')):
            raise ValueError(f'held-out mismatch: {target}')
        return job

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(score, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            job = future.result()
            if i % 10 == 0 or i == len(jobs):
                print(f'[held-out {i}/{len(jobs)}] {job}', flush=True)
    print('All jobs and held-out evaluations completed.', flush=True)


if __name__ == '__main__':
    main()

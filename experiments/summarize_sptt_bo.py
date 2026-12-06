"""Verify and summarize SPTT+EI on the original BO starts and fresh paired starts."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.stats import binomtest

from summarize_basis_penalty import BO_TT
from summarize_completion_followup import holm


SPTT = 'sptt:ei'
TASKS = ('qubo-0', 'nas101')
INITIAL_DIR = 'basis_penalty_bo'
COMPARABLE_SETTINGS = ('problems', 'start', 'budget', 'candidates', 'steps',
                       'update_steps', 'code_sha256', 'data_sha256')


def load_runs(files):
    results = {}
    for label, run in files:
        key = (run['problem'], run['method'], run['seed'])
        if key in results:
            raise ValueError(f'Duplicate BO run: {label}')
        results[key] = run
    return results


def load_directory(path):
    manifest = json.loads((path / 'manifest.json').read_bytes())
    runs = load_runs((file.name, json.loads(file.read_bytes()))
                     for file in path.glob('*.json') if file.name != 'manifest.json')
    return manifest, runs


def paired(reference, added, seeds, start, budget):
    results = []
    for task in TASKS:
        left, right = [], []
        for seed in seeds:
            tt, sptt = reference[task, BO_TT, seed], added[task, SPTT, seed]
            for run in (tt, sptt):
                if (len(run['history']) != budget or len(set(run['history'])) != budget
                        or len(run['y']) != budget or run['n_init'] != start
                        or not np.isfinite(run['y']).all()):
                    raise ValueError(f'Incomplete BO run: {task}, {seed}, {run["method"]}')
            if (tt['history'][:start] != sptt['history'][:start]
                    or tt['y'][:start] != sptt['y'][:start] or tt['minimum'] != sptt['minimum']):
                raise ValueError(f'Mismatched BO starts or objective: {task}, {seed}')
            left.append(min(tt['y']) - tt['minimum'])
            right.append(min(sptt['y']) - sptt['minimum'])
        difference = np.asarray(left) - np.asarray(right)
        wins, losses = int((difference < 0).sum()), int((difference > 0).sum())
        rng = np.random.default_rng(74128)
        boot = np.median(rng.choice(difference, size=(10000, len(difference))), axis=1)
        results.append(dict(
            problem=task, n=len(seeds), tt=float(np.median(left)), sptt=float(np.median(right)),
            paired_median_difference=float(np.median(difference)),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(), wins=wins, losses=losses,
            ties=len(seeds) - wins - losses,
            p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.))
    return holm(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.original) as archive:
        original = json.loads(archive.read(f'{INITIAL_DIR}/manifest.json'))
        reference = load_runs((name, json.loads(archive.read(name))) for name in archive.namelist()
                              if name.startswith(f'{INITIAL_DIR}/') and name.endswith('.json')
                              and not name.endswith('/manifest.json'))
    summary = {}
    for name in ('same_starts', 'new_starts'):
        manifest, new = load_directory(args.runs_root / name)
        if any(manifest[k] != original[k] for k in COMPARABLE_SETTINGS):
            raise ValueError(f'{name}: BO settings differ from the original protocol')
        seeds = list(map(int, manifest['seeds'].split(',')))
        old_seeds = list(map(int, original['seeds'].split(',')))
        same = name == 'same_starts'
        if (same and seeds != old_seeds) or (not same and (
                len(set(seeds)) != 24 or len(seeds) != 24 or set(seeds) & set(old_seeds))):
            raise ValueError(f'{name}: inconsistent seed set')
        methods = (SPTT,) if same else (BO_TT, SPTT)
        if new.keys() != {(task, method, seed) for task in TASKS for method in methods for seed in seeds}:
            raise ValueError(f'{name}: incomplete or unexpected trajectories')
        summary[name] = paired(reference if same else new, new, seeds,
                               original['start'], original['budget'])
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output / 'runs.tmp'
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for phase in ('same_starts', 'new_starts'):
            for path in sorted((args.runs_root / phase).glob('*.json')):
                archive.write(path, path.relative_to(args.runs_root))
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('Invalid BO archive')
    temporary.replace(args.output / 'runs.zip')
    payload = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / 'summary.json').write_text(payload + '\n', encoding='utf-8')
    print(payload)


if __name__ == '__main__':
    main()

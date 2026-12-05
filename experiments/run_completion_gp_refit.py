"""Replay selected transfer masks with GP kernel optimization at all budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from run_completion_transfer import (BUDGETS, REAL_SEEDS, ROOT, coordinates, prepare_model,
                                     read_dataset, read_json, write_json)


def full_refit(job):
    observed, truth, ordered = read_dataset(job['dataset'], job['sources'], job['seed'])
    shape = observed.shape
    replay = read_json(job['replay'])
    history, test = replay['history'], replay['test']
    if replay['shape'] != list(shape) or list(map(int, replay['checkpoints'])) != list(BUDGETS):
        raise ValueError(f'Unexpected shape or checkpoint set in {job["replay"]}')
    x, x_test = coordinates(history, shape), coordinates(test, shape)
    location, scale = replay['location'], replay['scale']
    y = (observed.ravel()[history].astype(float) - location) / scale
    gt = truth.ravel()[test].astype(float)
    model = prepare_model(replay['method'], replay['rank'], shape, ordered, replay['seed'])
    elapsed = 0.
    records = {}
    for budget in BUDGETS:
        start = perf_counter()
        model.fit(x[:budget], y[:budget], refit_kernel=True)
        elapsed += perf_counter() - start
        mean, _ = model.predict(x_test)
        records[str(budget)] = dict(relative=float(np.linalg.norm(location + scale * mean - gt)
                                                   / np.linalg.norm(gt)), fit_wall=elapsed)
    output = dict(replay, checkpoints=records, kernel_refit='all_budgets')
    write_json(job['output'], output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path)
    parser.add_argument('--source-dir', type=Path, default=ROOT.parent)
    parser.add_argument('--datasets', choices=('flow', 'indian-pines'), nargs='+', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=REAL_SEEDS[:4])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    folder = args.runs_root / 'gp_full_refit'
    jobs = []
    for name in args.datasets:
        for seed in args.seeds:
            path = folder / f'{name}_{seed}_gp_0.json'
            if not path.exists():
                jobs.append(dict(dataset=name, seed=seed, sources=args.source_dir,
                                 replay=args.runs_root / 'real' / path.name, output=path))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for _ in executor.map(full_refit, jobs):
            pass


if __name__ == '__main__':
    main()

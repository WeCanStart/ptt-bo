"""Common-budget trajectory replay, history controls and fixed-model UCB lookup."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import prod
from pathlib import Path
from time import process_time

import numpy as np
import torch

from benchmark_tt_acquisition import sample_available
from run_common_completion import BUDGET, EVAL, REAL, dataset, mask, run_jobs
from run_completion_transfer import coordinates, prepare_model, write_json
from run_tt_acquisition_scaling import (LEVELS, FAMILIES, best_at, random_prefix_choice, scan_prefixes,
                                        synthetic, tensor_choice)


SOURCE = Path(__file__).resolve().parents[2]


def snapshot(path, family, level, seed, arm):
    torch.set_num_threads(1)
    if family == 'swnir-spectra':
        observed, _, ordered = dataset(family, SOURCE, 0)
        shape = observed.shape
        indices = mask(family, 'fixed', seed, observed, ordered)[0][:BUDGET]
        y = observed.ravel()[indices]
    else:
        shape, ordered, f = synthetic(family, level, seed)
        indices = np.random.default_rng(seed).choice(prod(shape), BUDGET, replace=False)
        y = f(indices)
    model = prepare_model(*arm, shape, ordered, seed)
    model.fit(coordinates(indices, shape), (y-y.mean()) / max(y.std(), 1e-8))
    exacts = []
    for _ in range(3):
        begin = process_time()
        row = scan_prefixes(model, shape, indices, range(prod(shape[:-1])), clock=process_time)
        exacts.append(dict(row, cpu=process_time()-begin))
    oracle = sorted(exacts, key=lambda x:x['cpu'])[1]
    begin = process_time()
    pool = sample_available(shape, indices, 128, np.random.default_rng(seed + 500))
    idx, score = best_at(model, shape, pool)
    results = {'exact': oracle, 'pool-ucb': dict(index=idx, score=score, cpu=process_time()-begin, calls=len(pool))}
    for policy in ('tt-ucb', 'tt-threshold', 'tt-mean'):
        estimates = []
        for _ in range(3):
            begin = process_time()
            candidate = tensor_choice(model, shape, indices, seed, policy)
            spent = process_time() - begin
            _, ucb = best_at(model, shape, [candidate['index']])
            estimates.append(dict(candidate, score=ucb, cpu=spent))
        variant = sorted(estimates, key=lambda x:x['cpu'])[1]
        results[policy] = variant
        if policy != 'tt-mean':
            matched = [random_prefix_choice(model, shape, indices, seed+100+i, variant['cpu'],
                                            clock=process_time) for i in range(3)]
            reference = sorted(matched, key=lambda x:x['score'])[1]
            results[f'prefix-at-{policy}'] = dict(reference, cpu=reference['seconds'])
    for method, row in results.items():
        if row['index'] in indices or row['score'] > oracle['score'] + 1e-10:
            raise ValueError(f'Invalid selector output: {family}/{level}/{seed}/{method}')
        row['gap'] = max(0., oracle['score'] - row['score'])
    write_json(path, dict(dataset=family, level=level, entries=prod(shape), seed=seed, observations=BUDGET,
                          arm=arm, status='ok', results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('snapshots', 'replay', 'window'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--refresh-snapshots', action='store_true')
    args = parser.parse_args()
    root = args.output
    lock = json.loads((root/'completion-frozen.json').read_bytes())['selected']
    if args.stage == 'window':
        jobs = []
        for batch in (1, 8, 32):
            for seed in EVAL:
                mode = f'stream-{batch}'
                path = root/'completion'/f'{mode}_swnir-spectra_{seed}_tt-window64.json'
                if not path.exists():
                    jobs.append((path, SOURCE, 'swnir-spectra', seed, mode, 'tt-window64', lock['tt'], 'fixed'))
        run_jobs(jobs, args.workers)
    if args.stage == 'replay':
        jobs = []
        for name in REAL:
            for seed in EVAL:
                source = root/'completion'/f'active_{name}_{seed}_tt.json'
                if not source.exists():
                    continue
                trajectory = json.loads(source.read_bytes())
                for method in ('tt', 'sptt', 'gp'):
                    path = root/'completion'/f'replay_{name}_{seed}_{method}.json'
                    if path.exists():
                        continue
                    if trajectory['status'] != 'ok':
                        write_json(path, dict(mode='replay', dataset=name, seed=seed, method=method,
                                              status='upstream_incomplete', history=[]))
                        continue
                    jobs.append((path, SOURCE, name, seed, 'replay', method, lock[method], 'fixed',
                                 BUDGET, trajectory['history']))
        run_jobs(jobs, args.workers)
    if args.stage == 'snapshots':
        cases = [(name, level) for name in FAMILIES for level in LEVELS] + [('swnir-spectra', 0)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = {}
            for family, level in cases:
                for seed in EVAL:
                    path = root/'snapshots'/f'{family}_{level}_{seed}.json'
                    if args.refresh_snapshots or not path.exists():
                        future = pool.submit(snapshot, path, family, level, seed, lock['tt'])
                        pending[future] = (path, family, level, seed)
            for i, future in enumerate(as_completed(pending), 1):
                try:
                    future.result()
                except Exception as error:
                    path, family, level, seed = pending[future]
                    write_json(path, dict(dataset=family, level=level, seed=seed, status='error',
                                          message=f'{type(error).__name__}: {error}'))
                    print(path.name, error, flush=True)
                if i % 20 == 0 or i == len(pending):
                    print(f'{i}/{len(pending)} snapshots', flush=True)


if __name__ == '__main__':
    main()

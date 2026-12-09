"""Paired sequential optimization and completion with TT acquisition search."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from math import prod
from pathlib import Path
from time import process_time

import numpy as np
import torch

from benchmark_tt_acquisition import (MODEL, approximate_ucb, propose, sample_available,
                                      score_at, variance_cores)
from pttbo.tensor_completion import FitConfig, acquisition_score
from run_completion_transfer import coordinates, read_dataset, write_json
from run_current_discrete_bo import problem
from run_tensor_completion import build_model


BO_POLICIES = ('pool-ucb', 'tt-ucb', 'full-ucb', 'tt-mean')
COMPLETION_POLICIES = ('random', 'space-var', 'pool-variance', 'tt-variance', 'integrated')
SETTINGS = {
    'bo': {'datasets': ('lowrank-0', 'qubo-0', 'nas101'), 'policies': BO_POLICIES,
           'start': 12, 'budget': 32, 'steps': 80, 'update_steps': 8},
    'completion': {'datasets': ('flow', 'amino', 'swnir-spectra'), 'policies': COMPLETION_POLICIES,
                   'start': 64, 'budget': 128, 'steps': 100, 'update_steps': 7},
}
LABELS = {'lowrank-0': 'Low-rank synthetic', 'qubo-0': 'QUBO-0', 'nas101': 'NAS-Bench-101',
          'flow': 'Flow Injection', 'amino': 'Amino Acid', 'swnir-spectra': 'SW-NIR',
          'pool-ucb': 'UCB / 128 points', 'tt-ucb': 'UCB / TT search',
          'full-ucb': 'UCB / exhaustive', 'tt-mean': 'Mean / TT search',
          'random': 'Random queries', 'space-var': 'Variance × distance',
          'pool-variance': 'Variance / 128 points', 'tt-variance': 'Variance / TT search',
          'integrated': 'Integrated variance / 128 points'}


def choose(model, shape, ordered, history, test, policy, seed):
    rng = np.random.default_rng(seed)
    blocked = np.r_[history, test]
    fallback = False
    evaluated = 0
    if policy == 'random':
        return int(sample_available(shape, blocked, 1, rng)[0]), evaluated, fallback
    if policy.startswith('tt-'):
        if policy == 'tt-ucb':
            cores, evaluated = approximate_ucb(model, shape, seed, rank=4, sweeps=4)
        elif policy == 'tt-mean':
            cores = [core.detach().numpy().transpose(1, 0, 2) for core in model.model.means]
        else:
            cores = variance_cores(model.model)
        candidates, _, fallback = propose(
            cores, shape, blocked, 32, rng, signed=policy != 'tt-variance',
        )
    elif policy == 'full-ucb':
        candidates = np.setdiff1d(np.arange(prod(shape)), blocked)
    else:
        candidates = sample_available(shape, blocked, 128, rng)

    points = coordinates(candidates, shape)
    if policy.endswith('ucb') or policy.endswith('variance'):
        values = score_at(model, points, 'ucb' if policy.endswith('ucb') else 'variance')
    elif policy == 'tt-mean':
        values, _ = model.predict(points)
    else:
        references = (coordinates(sample_available(shape, np.r_[blocked, candidates], 64, rng), shape)
                      if policy == 'integrated' else None)
        values = acquisition_score(policy, model, points, coordinates(history, shape),
                                   shape, references, ordered)
    return int(candidates[values.argmax()]), evaluated + len(candidates), fallback


def load_case(mode, dataset, seed, source_dir):
    if mode == 'bo':
        x, y, _, shape = problem(dataset, str(source_dir/'references/nasbench_data/nasbench101_chain.csv'))
        # NAS-Bench rows need not be stored in tensor order.
        index = np.ravel_multi_index(x.T, shape)
        if len(np.unique(index)) != prod(shape):
            raise ValueError(f'{dataset} is not a complete grid')
        target = np.empty(prod(shape))
        target[index] = -y
        return shape, (), target, target
    observations, signal, ordered = read_dataset(dataset, source_dir, seed)
    order = tuple(d for d in range(observations.ndim) if d not in ordered) + tuple(ordered)
    observations = observations.transpose(order)
    signal = signal.transpose(order)
    ordered = tuple(order.index(d) for d in ordered)
    return observations.shape, ordered, observations.ravel(), signal.ravel()


def paired_run(mode, dataset, seed, source_dir, budget=None):
    torch.set_num_threads(1)
    settings = SETTINGS[mode]
    start = settings['start']
    if budget is None:
        budget = settings['budget']
    shape, ordered, observations, signal = load_case(mode, dataset, seed, source_dir)
    count = prod(shape)
    if budget + (1024 if mode == 'completion' else 0) > count:
        raise ValueError(f'not enough eligible points for {dataset}')
    rng = np.random.default_rng(seed)
    first = rng.choice(count, start + (1024 if mode == 'completion' else 0), replace=False)
    initial, test = first[:start], first[start:]
    location = float(observations[initial].mean())
    scale = max(float(observations[initial].std()), 1e-10)
    config = FitConfig(rank=3, steps=settings['steps'], update_steps=settings['update_steps'])
    optimum = float(signal.max())
    reference = coordinates(test, shape)
    normalizer = max(float(np.linalg.norm(signal[test])), 1e-12)
    result = {'dataset': dataset, 'seed': seed, 'shape': shape, 'initial': initial.tolist(),
              'test': test.tolist(), 'policies': {}}
    for policy in settings['policies']:
        model = build_model(MODEL + ('+sm1' if ordered else ''), shape, ordered, seed, config)
        history = np.empty(budget, dtype=int)
        history[:start] = initial
        fit_seconds, select_seconds, calls, fallbacks = 0., 0., 0, 0
        trajectory = []
        for n in range(start, budget + 1):
            selected = history[:n]
            fit_before_query = fit_seconds
            if mode == 'completion' or n < budget:
                before = process_time()
                model.fit(coordinates(selected, shape), (observations[selected] - location) / scale)
                fit_seconds += process_time() - before

            if mode == 'bo':
                error = optimum - float(signal[selected].max())
            elif (n - start) % 8 == 0 or n == budget:
                prediction, _ = model.predict(reference)
                error = float(np.linalg.norm(location + scale * prediction - signal[test]) / normalizer)
            else:
                error = None
            if error is not None:
                trajectory.append({'budget': n, 'error': error, 'fit_seconds':
                                   fit_before_query if mode == 'bo' else fit_seconds,
                                   'select_seconds': select_seconds, 'model_score_calls': calls})
            if n == budget:
                break

            before = process_time()
            index, evaluated, fallback = choose(model, shape, ordered, selected, test, policy,
                                                 seed * 1000 + n)
            select_seconds += process_time() - before
            calls += evaluated
            fallbacks += fallback
            if index in selected or index in test:
                raise AssertionError('acquisition proposed an ineligible index')
            history[n] = index
        result['policies'][policy] = {'history': history.tolist(), 'curve': trajectory,
                                      'fallbacks': fallbacks}
    initial_errors = [row['curve'][0]['error'] for row in result['policies'].values()]
    np.testing.assert_allclose(initial_errors, initial_errors[0], atol=1e-12)
    return result


def summarize(mode, records):
    summaries = {}
    baseline = 'pool-ucb' if mode == 'bo' else 'space-var'
    for dataset in SETTINGS[mode]['datasets']:
        rows = [r for r in records if r['dataset'] == dataset]
        if not rows:
            continue
        outcomes = {}
        comparisons = {}
        for policy in SETTINGS[mode]['policies']:
            final = [r['policies'][policy]['curve'][-1] for r in rows]
            errors = np.array([x['error'] for x in final])
            outcomes[policy] = {
                'median_error': float(np.median(errors)),
                'fit_cpu_seconds': float(np.median([x['fit_seconds'] for x in final])),
                'select_cpu_seconds': float(np.median([x['select_seconds'] for x in final])),
                'total_cpu_seconds': float(np.median([x['fit_seconds'] + x['select_seconds'] for x in final])),
                'model_score_calls': float(np.median([x['model_score_calls'] for x in final])),
                'fallbacks': sum(r['policies'][policy]['fallbacks'] for r in rows),
            }
        pairs = (('tt-ucb', baseline), ('tt-ucb', 'tt-mean'), ('tt-ucb', 'full-ucb')) if mode == 'bo' else (
            ('tt-variance', 'pool-variance'), ('tt-variance', baseline), ('tt-variance', 'random'),
            ('integrated', baseline), ('integrated', 'random'),
        )
        for left, right in pairs:
            delta = np.array([r['policies'][left]['curve'][-1]['error'] -
                              r['policies'][right]['curve'][-1]['error'] for r in rows])
            bootstrap = np.random.default_rng(42).choice(delta, size=(10000, len(delta)))
            comparisons[f'{left} vs {right}'] = {
                'wins': int(np.sum(delta < -1e-12)), 'losses': int(np.sum(delta > 1e-12)),
                'ties': int(np.sum(np.abs(delta) <= 1e-12)), 'median_paired_difference': float(np.median(delta)),
                'bootstrap_median_95': np.quantile(np.median(bootstrap, axis=1), [.025, .975]).tolist(),
            }
        summaries[dataset] = {'pairs': len(rows), 'policies': outcomes, 'comparisons': comparisons}
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=SETTINGS)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(900, 908)))
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--budget', type=int)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--source-dir', type=Path, default=Path('..'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    settings = SETTINGS[args.mode]
    datasets = args.datasets or settings['datasets']
    budget = settings['budget'] if args.budget is None else args.budget
    if not set(datasets) <= set(settings['datasets']) or budget <= settings['start'] or args.workers < 1:
        parser.error('select datasets for the mode, a budget above the start, and positive workers')
    jobs = [(args.mode, dataset, seed, args.source_dir, budget)
            for dataset, seed in product(datasets, args.seeds)]
    records = []
    if args.workers == 1:
        for job in jobs:
            records.append(paired_run(*job))
            print(f'{job[1]} seed {job[2]} complete', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(paired_run, *job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                records.append(future.result())
                print(f'{job[1]} seed {job[2]} complete', flush=True)
    records.sort(key=lambda r: (r['dataset'], r['seed']))
    settings = {**settings, 'budget': budget, 'seeds': args.seeds, 'datasets': datasets}
    write_json(args.output, {'mode': args.mode, 'settings': settings,
                             'summary': summarize(args.mode, records), 'runs': records})


if __name__ == '__main__':
    main()

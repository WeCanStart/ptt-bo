"""Scale acquisition maximization on common fitted TT models and new BO instances."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import teneva
import torch

from benchmark_tt_acquisition import (MODEL, approximate_ucb, propose, sample_available,
                                      score_at, variance_cores)
from pttbo.tensor_completion import FitConfig
from run_completion_transfer import coordinates, write_json
from run_tensor_completion import build_model
from run_tt_acquisition_study import load_case


FAMILIES = ('additive', 'interactions')
LEVELS = (3, 5, 8, 12, 16)
SCALING_SEEDS = tuple(range(1210, 1222))
BO_SEEDS = tuple(range(1310, 1330))
POLICIES = ('tt-ucb', 'tt-threshold', 'random-prefix-ucb', 'pool-ucb', 'tt-mean')
BATCH_ENTRIES = 16384
CONFIG = FitConfig(rank=3, steps=100, update_steps=8)


def synthetic(family, level, seed):
    """Return a family on the six-dimensional grid with a known maximum of one."""
    shape = (level,) * 6
    rng = np.random.default_rng(seed)
    centers = rng.integers(level, size=len(shape))
    widths = rng.uniform(.14, .32, size=len(shape))
    weights = rng.uniform(.5, 1.5, size=len(shape))
    weights /= weights.sum()

    def values(indices):
        x = coordinates(indices, shape)
        bumps = np.exp(-.5 * ((x - centers) / ((level - 1) * widths)) ** 2)
        marginal = bumps @ weights
        if family == 'additive':
            return marginal
        neighbors = np.mean(bumps[:, :-1] * bumps[:, 1:], axis=1)
        return .15 * marginal + .25 * neighbors + .60 * bumps.prod(axis=1)

    return shape, tuple(range(len(shape))), values


def new_model(shape, ordered, seed, observed, target):
    values = target(observed)
    location = float(values.mean())
    scale = max(float(values.std()), 1e-10)
    model = build_model(MODEL + '+sm1', shape, ordered, seed, CONFIG)
    model.fit(coordinates(observed, shape), (values - location) / scale)
    return model, location, scale


def best_at(model, shape, candidates, mean_only=False):
    points = coordinates(candidates, shape)
    scores = model.predict(points)[0] if mean_only else score_at(model, points, 'ucb')
    best = int(scores.argmax())
    return int(candidates[best]), float(scores[best])


def tensor_choice(model, shape, observed, seed, policy):
    started = perf_counter()
    rng = np.random.default_rng(seed)
    count = 0
    if policy == 'tt-ucb':
        core, count = approximate_ucb(model, shape, seed, rank=4, sweeps=4)
        built = perf_counter()
        candidates, _, _ = propose(core, shape, observed, 32, rng, signed=True)
    else:
        mean = [core.detach().numpy().transpose(1, 0, 2) for core in model.model.means]
        built = perf_counter()
        candidates, _, _ = propose(mean, shape, observed, 32, rng, signed=True)
        if policy == 'tt-threshold':
            # Use an incumbent threshold. All resulting candidates are rescored by exact UCB.
            _, threshold = best_at(model, shape, candidates)
            count += len(candidates)
            variance = variance_cores(model.model)
            difference = teneva.sub(mean, threshold)
            polynomial = teneva.sub(variance, teneva.mul(difference, difference))
            extra, _, _ = propose(polynomial, shape, observed, 32, rng, signed=True)
            candidates = np.union1d(candidates, extra)
    index, score = best_at(model, shape, candidates, mean_only=policy == 'tt-mean')
    return {'index': index, 'score': score, 'calls': count + len(candidates),
            'seconds': perf_counter() - started, 'build_seconds': built - started}


def scan_prefixes(model, shape, observed, prefixes, *, limit=None, clock=perf_counter):
    """Evaluate exact UCB, reusing moments shared by every last-axis slice."""
    started = clock()
    last_mean = model.model.means[-1].detach().numpy()[:, :, 0]
    last_variance = model.model.scales[-1].detach().numpy()[:, :, 0] ** 2
    outer = np.einsum('ni,nj->nij', last_mean, last_mean).reshape(shape[-1], -1)
    blocked_prefix, blocked_last = np.divmod(observed, shape[-1])
    block_size = max(1, BATCH_ENTRIES // shape[-1])
    best_index, best_score, calls = None, -np.inf, 0
    with torch.no_grad():
        for offset in range(0, len(prefixes), block_size):
            batch = np.sort(prefixes[offset:offset + block_size])
            index = torch.from_numpy(coordinates(batch, shape[:-1]))
            mean, covariance = model.model.prefix_moments(index, len(shape) - 1)
            mean, covariance = mean.numpy(), covariance.numpy()
            variance = (covariance.reshape(len(batch), -1) @ outer.T +
                        (covariance.diagonal(axis1=-2, axis2=-1) + mean**2) @ last_variance.T)
            scores = mean @ last_mean.T + np.sqrt(np.maximum(variance, 0))
            pos = np.searchsorted(batch, blocked_prefix)
            relevant = (pos < len(batch)) & (batch[np.minimum(pos, len(batch) - 1)] == blocked_prefix)
            scores[pos[relevant], blocked_last[relevant]] = -np.inf
            calls += scores.size - int(relevant.sum())
            prefix_i, last_i = np.unravel_index(scores.argmax(), scores.shape)
            if scores[prefix_i, last_i] > best_score:
                best_index = int(batch[prefix_i] * shape[-1] + last_i)
                best_score = float(scores[prefix_i, last_i])
            if limit is not None and best_index is not None and clock() - started >= limit:
                break
    if best_index is None:
        raise ValueError('there are no available indices')
    return {'index': best_index, 'score': best_score, 'seconds': clock() - started, 'calls': calls}


def random_prefix_choice(model, shape, observed, seed, seconds, clock=perf_counter):
    started = clock()
    prefixes = np.random.default_rng(seed).permutation(prod(shape[:-1]))
    result = scan_prefixes(model, shape, observed, prefixes,
                           limit=max(0., seconds - (clock() - started)), clock=clock)
    result['seconds'] = clock() - started
    return result


def scaling_job(family, level, seed, source_dir):
    torch.set_num_threads(1)
    if family == 'swnir-spectra':
        shape, ordered, observations, _ = load_case('completion', family, seed, source_dir)
        target = lambda indices: observations[indices]
    else:
        shape, ordered, target = synthetic(family, level, seed)
    observed = np.random.default_rng(seed).choice(prod(shape), 128, replace=False)
    model, _, _ = new_model(shape, ordered, seed, observed, target)
    # Warm up both paths on the same fit before timing.
    score_at(model, coordinates(observed, shape), 'ucb')
    first_prefixes = np.arange(min(prod(shape[:-1]), max(1, BATCH_ENTRIES // shape[-1])))
    scan_prefixes(model, shape, observed, first_prefixes)
    fits = {}
    for policy in ('tt-ucb', 'tt-threshold'):
        # Same deterministic result, three timings. The time-matched control gets the median.
        trials = [tensor_choice(model, shape, observed, seed, policy) for _ in range(3)]
        fit = sorted(trials, key=lambda x: x['seconds'])[1]
        fits[policy] = {'tt': fit, 'random_prefix': [
            random_prefix_choice(model, shape, observed, seed + 100 + i, fit['seconds'])
            for i in range(3)
        ]}
    prefixes = range(prod(shape[:-1]))
    exacts = [scan_prefixes(model, shape, observed, prefixes) for _ in range(3)]
    exact = sorted(exacts, key=lambda x: x['seconds'])[1]
    rng = np.random.default_rng(seed + 500)
    pool = sample_available(shape, observed, 128, rng)
    index, score = best_at(model, shape, pool)
    pool_result = {'index': index, 'score': score}
    for row in [exact, pool_result, *(branch['tt'] for branch in fits.values()),
                *(row for branch in fits.values() for row in branch['random_prefix'])]:
        if row['index'] in observed:
            raise AssertionError('observed point proposed')
        point = coordinates(np.asarray([row['index']]), shape)
        np.testing.assert_allclose(row['score'], score_at(model, point, 'ucb')[0], atol=1e-12)
        row['gap'] = exact['score'] - row['score']
        if row['gap'] < -1e-10:
            raise AssertionError('selected score exceeds exact scan')
    return {'family': family, 'level': level, 'seed': seed, 'shape': shape,
            'observed': observed.tolist(), 'exact': exact, 'pool128': pool_result, 'methods': fits}


def bo_job(family, level, seed, time_per_choice, budget):
    torch.set_num_threads(1)
    shape, ordered, target = synthetic(family, level, seed)
    if not 24 < budget <= prod(shape):
        raise ValueError('BO budget must be larger than the start and fit in the grid')
    initial = np.random.default_rng(seed).choice(prod(shape), 24, replace=False)
    record = {'family': family, 'level': level, 'seed': seed, 'initial': initial.tolist(), 'policies': {}}
    for policy in POLICIES:
        started = process_time()
        model, location, scale = new_model(shape, ordered, seed, initial, target)
        fit_cpu = process_time() - started
        select_cpu = 0.
        observed = initial.copy()
        curve = [[len(initial), 1. - float(target(initial).max()), fit_cpu, select_cpu]]
        for n in range(len(initial), budget):
            started = process_time()
            query_seed = seed * 1000 + n
            if policy == 'pool-ucb':
                pool = sample_available(shape, observed, 128, np.random.default_rng(query_seed))
                index, _ = best_at(model, shape, pool)
            elif policy == 'random-prefix-ucb':
                index = random_prefix_choice(model, shape, observed, query_seed, time_per_choice,
                                             clock=process_time)['index']
            else:
                index = tensor_choice(model, shape, observed, query_seed, policy)['index']
            select_cpu += process_time() - started
            if index in observed:
                raise AssertionError('duplicate index')
            observed = np.append(observed, index)
            curve.append([n + 1, 1. - float(target(observed).max()), fit_cpu, select_cpu])
            if n + 1 < budget:
                started = process_time()
                model.fit(coordinates(observed, shape), (target(observed) - location) / scale)
                fit_cpu += process_time() - started
        record['policies'][policy] = {'history': observed.tolist(), 'curve': curve}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('scaling', 'bo'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, default=Path('..'))
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--levels', type=int, nargs='+')
    parser.add_argument('--families', nargs='+')
    parser.add_argument('--budget', type=int, default=48)
    parser.add_argument('--seconds', type=float, default=.10)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    scaling = args.stage == 'scaling'
    allowed = (*FAMILIES, 'swnir-spectra') if scaling else FAMILIES
    families = args.families or allowed
    levels = args.levels or (LEVELS if scaling else (12,))
    seeds = args.seeds or (SCALING_SEEDS if scaling else BO_SEEDS)
    if (not set(families) <= set(allowed) or min(levels) < 3 or min(seeds) < 0
            or any(len(set(group)) != len(group) for group in (families, levels, seeds))
            or args.budget < 25
            or args.seconds <= 0 or args.workers < 1 or (scaling and args.workers != 1)):
        parser.error('invalid settings; latency runs require exactly one worker')
    jobs = [(family, level, seed) for family, level, seed in product(families, levels, seeds)
            if family != 'swnir-spectra' or level == levels[0]]
    trailing = (args.source_dir,) if scaling else (args.seconds, args.budget)
    worker = scaling_job if scaling else bo_job
    records = []
    if args.workers == 1:
        for job in jobs:
            records.append(worker(*job, *trailing))
            if job[2] == seeds[-1]:
                print(f'{job[0]} level {job[1]} complete', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(worker, *job, *trailing): job for job in jobs}
            for future in as_completed(futures):
                records.append(future.result())
                if len(records) % len(seeds) == 0:
                    print(f'{len(records)}/{len(jobs)} instances complete', flush=True)
        records.sort(key=lambda r: (r['family'], r['level'], r['seed']))
    settings = {'families': families, 'levels': levels, 'seeds': seeds, 'workers': args.workers,
                'numpy': np.__version__, 'torch': torch.__version__, 'teneva': teneva.__version__}
    if scaling:
        settings.update(observations=128, latency_repeats=3)
    else:
        settings.update(start=24, budget=args.budget, random_choice_cpu_seconds=args.seconds)
    write_json(args.output, {'stage': args.stage, 'settings': settings, 'runs': records})


if __name__ == '__main__':
    main()

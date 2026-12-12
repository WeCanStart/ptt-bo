"""Common B=128 completion jobs, with reproducible masks and synthetic-only tuning."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
from time import process_time

import numpy as np
from scipy.stats import rankdata
import torch

from run_completion_transfer import (FAMILIES, SOURCES, GRID, TT, coordinates, prepare_model,
                                     read_dataset, write_json)
from run_tensor_completion import load_tensor, working_set_bytes
from pttbo.tensor_completion import acquisition_score


START = 32
BUDGET = 128
POINTS = (32, 64, 96, 128)
TUNE = tuple(range(1900, 1906))
EVAL = tuple(range(2000, 2020))
CPU_LIMIT = 1800.
REAL = (*SOURCES, 'alog')
SPECTRA = ('flow', 'amino', 'swnir-spectra')
ACTIVE = {
    'tt': ('tt', 'space-var'), 'tt-random': ('tt', 'random'), 'tt-distance': ('tt', 'maximin'),
    'gp': ('gp', 'space-var'), 'sptt': ('sptt', 'space-var'),
    'gp-integrated': ('gp', 'integrated'), 'sptt-variance': ('sptt', 'variance'),
}


@lru_cache(maxsize=7)
def dataset(name, source, seed):
    if name == 'alog':
        return load_tensor(name, source / 'active_alog_known.npy', 0)
    return read_dataset(name, source, seed if name in FAMILIES else 0)


def mask(name, mode, seed, observed, ordered):
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(np.isfinite(observed.ravel()))
    if mode in ('block', 'series'):
        axes = ordered[:2] if mode == 'block' else tuple(i for i in range(observed.ndim) if i not in ordered)
        region = np.ones(len(valid), dtype=bool)
        for axis in axes:
            size = observed.shape[axis]
            stride = int(np.prod(observed.shape[axis + 1:], dtype=np.int64))
            coordinate = (valid // stride) % size
            width = max(1, size // 4) if mode == 'block' else 1
            anchor = rng.integers(size - width + 1)
            region &= (anchor <= coordinate) & (coordinate < anchor + width)
        test = rng.choice(valid[region], 1024, replace=False)
        available = valid[~region]
    else:
        test = rng.choice(valid, 1024, replace=False)
        available = np.setdiff1d(valid, test, assume_unique=True)
    return rng.choice(available, min(6000, len(available)), replace=False), test


def configuration_id(label, arm):
    return f'{label}-{arm[0]}-{arm[1]}'.replace(':', '-')


def seal(path, content):
    """Never reuse a work directory with different tuning inputs or selected settings."""
    expected = json.loads(json.dumps(content, allow_nan=False))
    if path.exists():
        if json.loads(path.read_bytes()) != expected:
            raise ValueError(f'Existing manifest differs: {path}')
    else:
        write_json(path, content)


def completion_job(path, source, name, seed, mode, label, arm, policy, budget=BUDGET, replay=None):
    torch.set_num_threads(1)
    row = dict(dataset=name, seed=seed, mode=mode, method=label, arm=arm, policy=policy,
               checkpoints={}, history=[], requested=budget)
    cpu_start = process_time()
    try:
        observed, truth, ordered = dataset(name, source, seed if name in FAMILIES else 0)
        shape = observed.shape
        pool, test = mask(name, mode, seed, observed, ordered)
        active = pool[:START].tolist()
        row.update(initial=active.copy(), test_sha256=hashlib.sha256(test.astype('<i8').tobytes()).hexdigest(),
                   shape=shape)
        values = observed.ravel()
        truth_test = truth.ravel()[test].astype(float)
        test_x = coordinates(test, shape)
        if name == 'swnir-spectra':
            order = (2, 0, 1)
            test_x = test_x[:, order]
            model_shape = tuple(shape[i] for i in order)
            model_ordered = (1, 2)
        else:
            order = tuple(range(len(shape)))
            model_shape, model_ordered = shape, ordered
        center = float(values[active].mean())
        scale = max(float(values[active].std()), 1e-8)
        model = prepare_model(*arm, model_shape, model_ordered, seed)
        if replay is not None:
            replay = np.asarray(replay)
            if (len(replay) != budget or replay[:START].tolist() != active
                    or not np.isin(replay, pool).all() or len(set(replay)) != budget):
                raise ValueError('Replay uses different eligible indices or start')
        remaining = pool[START:].copy() if replay is None else replay[START:]
        rng = np.random.default_rng(seed + 50601)
        fit_cpu = select_cpu = test_cpu = 0.
        n = START
        last_fit = 0
        stream_batch = int(mode.split('-')[1]) if mode.startswith('stream-') else 0
        cpu_start = process_time()
        status = 'ok'
        while True:
            x = coordinates(active, shape)[:, order]
            y = (values[active].astype(float) - center) / scale
            started = process_time()
            if label == 'tt-window64':
                model.fit(x[-64:], y[-64:])
            elif stream_batch and arm[0] in ('sptt', 'post', 'bass'):
                model.fit_batch(x[last_fit:], y[last_fit:])
            else:
                model.fit(x, y)
            last_fit = n
            fit_cpu += process_time() - started
            if fit_cpu + select_cpu >= CPU_LIMIT:
                status = 'timeout'
                break
            if n in POINTS or n == budget:
                started = process_time()
                scoring_x = test_x
                calibration = mode == 'calibration' and n == budget
                if calibration:
                    cal = pool[budget:BUDGET]
                    scoring_x = np.vstack((test_x, coordinates(cal, shape)[:, order]))
                mean, var = model.predict(scoring_x)
                error = np.linalg.norm(center + scale * mean[:len(test)] - truth_test) / np.linalg.norm(truth_test)
                if not np.isfinite(error):
                    raise FloatingPointError('Nonfinite test error')
                record = dict(error=float(error), fit_cpu=fit_cpu, select_cpu=select_cpu)
                if calibration:
                    n_test = len(test)
                    sd = np.sqrt(np.maximum(1e-12, var + model.noise_variance))
                    errors = np.abs((values[cal] - center) / scale - mean[n_test:]) / sd[n_test:]
                    k = min(len(errors), int(np.ceil((len(errors) + 1) * .9)))
                    radii = np.partition(errors, k - 1)[k - 1] * sd[:n_test] * scale
                    delta = np.abs(center + scale * mean[:n_test] - truth_test)
                    record['calibration'] = dict(n=len(cal), coverage=float(np.mean(delta <= radii)),
                                                 width=float(np.mean(2 * radii)),
                                                 interval_score=float(np.mean(2 * radii + 20 * np.maximum(delta - radii, 0))))
                test_cpu += process_time() - started
                row['checkpoints'][str(BUDGET if calibration else n)] = dict(record, test_cpu=test_cpu)
            if n == budget:
                break
            if policy == 'fixed' or stream_batch:
                width = stream_batch or min(k - n for k in POINTS if k > n)
                width = min(width, budget - n)
                active.extend(remaining[:width].tolist())
                remaining = remaining[width:]
            elif policy == 'random':
                active.append(int(remaining[0]))
                remaining = remaining[1:]
            else:
                started = process_time()
                indices = rng.choice(len(remaining), min(128, len(remaining)), replace=False)
                candidates = coordinates(remaining[indices], shape)[:, order]
                references = None
                if policy == 'integrated':
                    ref = rng.choice(remaining, min(64, len(remaining)), replace=False)
                    references = coordinates(ref, shape)[:, order]
                score = acquisition_score(policy, model, candidates, x, model_shape, references, model_ordered)
                if not np.all(np.isfinite(score)):
                    raise FloatingPointError('Nonfinite acquisition')
                selected = indices[np.argmax(score)]
                select_cpu += process_time() - started
                if fit_cpu + select_cpu >= CPU_LIMIT:
                    status = 'timeout'
                    break
                active.append(int(remaining[selected]))
                remaining[selected] = remaining[-1]
                remaining = remaining[:-1]
            n = len(active)
        row.update(status=status, fit_cpu=fit_cpu, select_cpu=select_cpu, test_cpu=test_cpu,
                   rss=working_set_bytes()[1], history=active)
        if mode == 'calibration':
            row['calibration_count'] = BUDGET - budget
    except Exception as error:
        row.update(status='error', message=f'{type(error).__name__}: {error}', cpu=process_time() - cpu_start)
    write_json(path, row)
    return row['status']


def rank_choices(arms, cases, outcomes):
    scores = [[] for _ in arms]
    times = [[] for _ in arms]
    for case in cases:
        values, costs = zip(*(outcomes(case, arm) for arm in arms))
        ranks = rankdata(values)
        for i, rank in enumerate(ranks):
            scores[i].append(rank)
            times[i].append(costs[i])
    ranking = [(float(np.mean(s)), float(np.mean(t)), i) for i, (s, t) in enumerate(zip(scores, times))]
    return sorted(ranking, key=lambda x: (not np.isfinite(x[1]), *x))


def fixed_tuning(paths):
    selection = {}
    cases = [(name, seed) for name in FAMILIES for seed in TUNE]
    for label, arms in GRID.items():
        def outcomes(case, arm):
            name, seed = case
            row = json.loads((paths / f'{name}_{seed}_{configuration_id(label, arm)}.json').read_bytes())
            final = row['checkpoints'].get('128')
            return (final['error'], final['fit_cpu']) if row['status'] == 'ok' and final else (np.inf, np.inf)
        ranked = rank_choices(arms, cases, outcomes)
        index = ranked[0][2]
        if not np.isfinite(ranked[0][1]):
            raise RuntimeError(f'No completely tuned arm for {label}')
        selection[label] = arms[index]
    name, rank = selection['tt']
    selection.update({'tt-no-penalty': (TT, rank), 'tt-mean': (name.replace('vi+', 'mean+', 1), rank),
                      'constant': ('constant', 3)})
    return selection


def run_jobs(jobs, workers):
    count = len(jobs)
    if not count:
        return
    print(f'{count} pending trajectories on {workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(completion_job, *job): job[0] for job in jobs}
        for i, future in enumerate(as_completed(pending), 1):
            status = future.result()
            if i % 25 == 0 or i == count or status != 'ok':
                print(f'{i}/{count} {status} {pending[future].name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('tune', 'evaluate', 'all'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    root = args.output
    tune = root / 'tune-completion'
    source = Path(__file__).resolve().parents[2]
    if args.phase in ('tune', 'all'):
        manifest = dict(grid=GRID, seeds=TUNE, families=FAMILIES, checkpoints=POINTS, cpu_limit=CPU_LIMIT,
                        environment=platform.platform(), python=platform.python_version(), torch=torch.__version__)
        seal(tune / 'manifest.json', manifest)
        jobs = []
        for name in FAMILIES:
            for seed in TUNE:
                for label, arms in GRID.items():
                    for arm in arms:
                        path = tune / f'{name}_{seed}_{configuration_id(label, arm)}.json'
                        if not path.exists():
                            jobs.append((path, source, name, seed, 'fixed', label, arm, 'fixed'))
        run_jobs(jobs, args.workers)
        chosen = fixed_tuning(tune)
        seal(root / 'completion-frozen.json', dict(selected=chosen, tune_seeds=TUNE, eval_seeds=EVAL,
                                                   manifest_sha256=hashlib.sha256((tune/'manifest.json').read_bytes()).hexdigest()))
        print(f'Frozen: {chosen}', flush=True)
    if args.phase in ('evaluate', 'all'):
        chosen = json.loads((root / 'completion-frozen.json').read_bytes())['selected']
        jobs = []
        for name in (*FAMILIES, *REAL):
            modes = ['fixed', 'active']
            if name in SPECTRA or name in ('carphone', 'indian-pines'):
                modes.append('block')
            if name in SPECTRA:
                modes.extend(('series', 'calibration'))
            if name == 'swnir-spectra':
                modes.extend(f'stream-{batch}' for batch in (1, 8, 32))
            for mode in modes:
                arms = {label: (arm, 'fixed') for label, arm in chosen.items()}
                if mode == 'active':
                    arms = {label: (chosen[model], policy) for label, (model, policy) in ACTIVE.items()}
                elif mode.startswith('stream-'):
                    arms = {label: (chosen[label], 'fixed') for label in ('tt', 'sptt')}
                    arms.update({name: ((name, 3), 'fixed') for name in ('post', 'bass')})
                elif mode == 'calibration':
                    arms = {label: (chosen[label], 'fixed') for label in ('tt', 'gp', 'sptt')}
                for label, (arm, policy) in arms.items():
                    for seed in EVAL:
                        path = root / 'completion' / f'{mode}_{name}_{seed}_{label}.json'
                        if not path.exists():
                            jobs.append((path, source, name, seed, mode, label, arm, policy,
                                         96 if mode == 'calibration' else BUDGET))
        run_jobs(jobs, args.workers)


if __name__ == '__main__':
    main()

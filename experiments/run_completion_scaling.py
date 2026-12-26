"""Nested continuation of the archived completion study. No real-data tuning."""
import os
for key in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np
from run_completion_transfer import (ROOT, EXPECTED_HASHES, SOURCES, REAL_SEEDS, checksum,
    coordinates, prepare_model, read_dataset, working_set_bytes, write_json, read_json)

ARCHIVE = ROOT / 'results/completion_transfer/runs.zip'
OUT = ROOT.parent / 'tmp/completion_scaling'
BUDGETS = tuple(2**i for i in range(5, 15))
NAMES = ('swnir-spectra', 'flow', 'amino', 'carphone', 'indian-pines')
BASE = ('tt', 'basis', 'tt-no-penalty', 'effects')
GPS = ('gp-update', 'gp-320', 'gp-fitc')
LIMIT = 1800


@lru_cache(None)
def archive():
    return ZipFile(ARCHIVE)


def old(name, seed, method):
    group = 'gp' if method in GPS else method
    return json.loads(archive().read(f'real/{name}_{seed}_{group}_0.json'))


def extend(row):
    used = row['history'] + row['test']
    total = int(np.prod(row['shape']))
    assert len(set(used)) == len(used) == 2024 and len(row['test']) == 1024
    rng = np.random.default_rng([row['seed'], BUDGETS[-1]])
    # Uniform ranks in the complement, translated to flat indices without a full grid.
    occupied = np.sort(used) - np.arange(len(used))
    ranks = rng.choice(total-len(used), BUDGETS[-1]-1000, replace=False)
    return np.r_[row['history'], ranks + np.searchsorted(occupied, ranks, side='right')]


def signature(history, test):
    return hashlib.sha256(np.r_[history, test].astype('<i8').tobytes()).hexdigest()


def validate():
    manifest = json.loads(archive().read('real/manifest.json'))
    chosen = json.loads(archive().read('frozen.json'))['selected']
    for path, digest in manifest['code'].items():
        if checksum(ROOT / path) != digest:
            raise ValueError(f'Legacy implementation changed: {path}')
    for name in NAMES:
        if checksum(ROOT.parent / SOURCES[name]) != EXPECTED_HASHES[name] or (
                manifest['inputs'][name] != EXPECTED_HASHES[name]):
            raise ValueError(f'Input checksum mismatch: {name}')
        for seed in REAL_SEEDS:
            ref = old(name, seed, 'tt')
            hist = extend(ref)
            assert len(np.unique(np.r_[hist, ref['test']])) == BUDGETS[-1]+1024
            assert hist.min() >= 0 and hist.max() < np.prod(ref['shape'])
            for group in (*BASE, 'gp'):
                a = old(name, seed, group)
                assert [a['method'], a['rank']] == chosen[group]
                assert a['dataset'] == name and a['seed'] == seed
                assert all(a[k] == ref[k] for k in ('history','test','shape','ordered','location','scale'))
    print('Validated all 80 nested masks, source files, archive configurations and code.', flush=True)


def path_for(name, seed, method):
    return OUT / f'{name}_{seed}_{method}.json'


def data(name, seed, a):
    obs, truth, axes = read_dataset(name, ROOT.parent, seed)
    assert list(obs.shape) == a['shape'] and list(axes) == a['ordered']
    hist = extend(a)
    y = obs.ravel()[hist].astype(float)
    assert np.allclose([y[:32].mean(), y[:32].std()], [a['location'], a['scale']])
    return (coordinates(hist, obs.shape), (y-a['location']) / a['scale'],
            coordinates(a['test'], obs.shape), truth.ravel()[a['test']].astype(float))


def start(a, method):
    path = path_for(a['dataset'], a['seed'], method)
    mask = signature(extend(a), a['test'])
    if path.exists():
        result = read_json(path)
        assert result['mask'] == mask and result['method'] == method
        return result
    initial = {str(b): dict(a['checkpoints'][str(b)], source='archive') for b in BUDGETS[:3]}
    return dict(name=a['dataset'], seed=a['seed'], mask=mask, method=method, checkpoints=initial)


def complete(row, stop):
    return 'stopped' in row or str(stop) in row['checkpoints']


def save(row):
    write_json(path_for(row['name'], row['seed'], row['method']), row)


def evaluate(a, prev, n, target, fit, predict, *, source='new'):
    t, c = perf_counter(), process_time()
    state = fit()
    wall, cpu = perf_counter()-t, process_time()-c
    t = perf_counter()
    mean = predict(state)
    pred = perf_counter()-t
    assert target.shape == mean.shape
    err = np.linalg.norm(a['location']+a['scale']*mean-target)/np.linalg.norm(target)
    if not np.isfinite(err):
        raise ValueError((a['dataset'], a['seed'], n, err))
    rss, peak = working_set_bytes()
    return dict(relative=float(err), fit_cpu=prev['fit_cpu']+cpu, fit_wall=prev['fit_wall']+wall,
                predict_wall=prev['predict_wall']+pred, rss=rss, peak=peak, source=source)


def run_base(name, seed, group, stop):
    a = old(name, seed, group)
    row = start(a, group)
    if complete(row, stop):
        return
    x, y, test, target = data(name, seed, a)
    model = prepare_model(a['method'], a['rank'], tuple(a['shape']), tuple(a['ordered']), seed)
    ck = row['checkpoints']
    for n in BUDGETS:
        if n > stop:
            break
        if str(n) in ck:
            if group != 'effects':  # recover Adam state, no stored weights in runs.zip
                model.fit(x[:n], y[:n])
            continue
        prev = ck[str(n//2)]
        if prev['fit_cpu'] >= LIMIT:
            row['stopped'] = n
            save(row)
            break
        ck[str(n)] = evaluate(a, prev, n, target, lambda: model.fit(x[:n], y[:n]),
                              lambda _: model.predict(test)[0])
        save(row)


def job(name, seed, group, stop):
    if group == 'gp':
        from scaling_gp import run_gp
        run_gp(name, seed, stop)
    else:
        run_base(name, seed, group, stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['validate', 'base', 'gp', 'all'])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--seeds', type=int, nargs='+', choices=REAL_SEEDS, default=REAL_SEEDS)
    parser.add_argument('--datasets', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--stop', type=int, choices=BUDGETS[3:], default=BUDGETS[-1])
    args = parser.parse_args()
    validate()
    if args.stage == 'validate':
        return
    groups = {'base': BASE, 'gp': ('gp',), 'all': (*BASE, 'gp')}[args.stage]
    jobs = [(name, seed, group, args.stop) for seed in dict.fromkeys(args.seeds)
            for name in dict.fromkeys(args.datasets) for group in groups
            if any(not complete(start(old(name, seed, m), m), args.stop)
                   for m in (GPS if group == 'gp' else [group]))]
    print('Pending:', len(jobs), flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, *args): args for args in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            print(i, '/', len(jobs), *futures[future], flush=True)


if __name__ == '__main__':
    import sys
    sys.modules['run_completion_scaling'] = sys.modules[__name__]
    main()

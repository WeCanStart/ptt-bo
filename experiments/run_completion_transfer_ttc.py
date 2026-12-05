"""Use the published TTC-TV solver on the synthetic and real transfer masks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.io import loadmat, savemat

from run_completion_transfer import (CHECK_SEEDS, FAMILIES, REAL_SEEDS, ROOT, SOURCES,
                                     TUNE_SEEDS, TUNING_BUDGETS, checksum, coordinates,
                                     indices_for, read_dataset, read_json, write_json)
from run_ttc_tv import DRIVER, bond_ranks, initial_tensor, layout, padded_index, solve


RANKS = (2, 3, 4)
PENALTIES = (0.01, 0.1, 1.)
REAL_BUDGETS = (320, 1000)
REAL_TTC_SEEDS = REAL_SEEDS[:8]
HALF_SWEEPS = 10
TIMEOUT = 75


def ttc_job(output, source, phase, dataset, seed, budget, ranks, penalties, octave, upstream):
    observed, truth, ordered = read_dataset(dataset, source, seed)
    shape = observed.shape
    final_budget = 1000 if phase == 'real' else TUNING_BUDGETS[-1]
    history, test, _ = indices_for(shape, seed, final_budget)
    history = history[:budget]
    target = truth.ravel()[test].astype(float)
    values = observed.ravel()[history].astype(float)
    location, scale = float(values[:32].mean()), float(max(values[:32].std(), 1e-8))
    values = (values - location) / scale
    # The published TV driver regularizes two axes. Keep other modes direct.
    smooth = ordered[:2]
    order = (*smooth, *(axis for axis in range(len(shape)) if axis not in smooth))
    dims, factors = layout(shape, smooth, order)
    x = coordinates(history, shape)[:, order]
    record = dict(dataset=dataset, seed=seed, budget=budget, history=history.tolist(),
                  test=test.tolist(), location=location, scale=scale, runs=[])
    started = perf_counter()
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / 'input.mat'
        savemat(path, dict(
            n=np.asarray(dims, float), kn=padded_index(history, shape, order, dims, factors).astype(float),
            test=padded_index(test, shape, order, dims, factors).astype(float), y=values,
            init=initial_tensor(x, values, shape, ordered, order, dims, factors),
            idf=np.asarray([1, 3, len(dims)], float), lambdas=np.asarray(penalties),
            rank_profiles=np.vstack([bond_ranks(dims, r) for r in ranks]).astype(float),
            maxitr=float(HALF_SWEEPS), seed=float(seed),
            real=np.asarray([shape[order[0]], shape[order[1]]], float)), oned_as='row')
        try:
            _, code, message, _ = solve((path, octave, upstream), timeout=TIMEOUT)
        except TimeoutExpired:
            if phase == 'tune':
                raise
            record.update(status='timeout', wall=perf_counter() - started)
            write_json(output, record)
            return
        if code:
            raise RuntimeError(f'{dataset}/{seed}/{budget}: Octave {code}: {message[-1500:]}')
        fitted = loadmat(path.with_suffix('.out.mat'))
    for i, penalty in enumerate(penalties):
        for j, rank in enumerate(ranks):
            estimate = location + scale * fitted['pred'][i, j, :].ravel()
            error = np.linalg.norm(estimate - target) / np.linalg.norm(target)
            record['runs'].append(dict(rank=rank, penalty=penalty, relative=float(error),
                                       solver_wall=float(fitted['seconds'][i, j])))
    record.update(status='ok', wall=perf_counter() - started)
    write_json(output, record)


def freeze(output):
    scores = {(rank, penalty): [] for rank in RANKS for penalty in PENALTIES}
    for dataset in FAMILIES:
        for seed in TUNE_SEEDS:
            for budget in TUNING_BUDGETS[1:]:
                row = read_json(output / 'ttc-tune' / f'{dataset}_{seed}_{budget}.json')
                if row['status'] != 'ok' or len(row['runs']) != len(scores):
                    raise ValueError(f'Incomplete TTC-TV tuning panel: {dataset}/{seed}/{budget}')
                for run in row['runs']:
                    scores[(run['rank'], run['penalty'])].append(np.log(run['relative']))
    scores = [dict(rank=r, penalty=p, score=float(np.exp(np.mean(values))))
              for (r, p), values in scores.items()]
    path = output / 'frozen_ttc.json'
    if path.exists():
        raise ValueError(f'TTC-TV already frozen in {path}')
    winner = min(scores, key=lambda x: x['score'])
    write_json(path, dict(selected=winner, ranking=scores,
                          manifest_sha256=checksum(output / 'ttc-tune' / 'manifest.json')))
    print(winner, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('tune', 'freeze', 'check', 'real'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, default=ROOT.parent)
    parser.add_argument('--octave')
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.phase == 'freeze':
        freeze(args.output)
        return
    if not args.octave or not args.upstream:
        parser.error('TTC-TV needs --octave and --upstream')
    phase = args.phase
    budgets = REAL_BUDGETS if phase == 'real' else TUNING_BUDGETS[1:]
    names = tuple(SOURCES) if phase == 'real' else FAMILIES
    seeds = {'tune': TUNE_SEEDS, 'check': CHECK_SEEDS, 'real': REAL_TTC_SEEDS}[phase]
    ranks, penalties = RANKS, PENALTIES
    lock = args.output / 'frozen_ttc.json'
    if phase != 'tune':
        selected = read_json(lock)['selected']
        ranks, penalties = (selected['rank'],), (selected['penalty'],)
    folder = args.output / f'ttc-{phase}'
    path = folder / 'manifest.json'
    manifest = dict(phase=phase, names=names, seeds=seeds, budgets=budgets, ranks=ranks,
                    penalties=penalties, half_sweeps=HALF_SWEEPS, timeout_seconds=TIMEOUT,
                    lock=None if phase == 'tune' else checksum(lock),
                    inputs={name: checksum(args.source_dir / SOURCES[name]) for name in names if name in SOURCES},
                    driver=checksum(DRIVER), runner=checksum(Path(__file__)),
                    upstream={f.name: checksum(f) for f in sorted(args.upstream.glob('*.m'))})
    if path.exists() and read_json(path) != json.loads(json.dumps(manifest)):
        raise ValueError(f'The existing {path} belongs to a different experiment')
    write_json(path, manifest)
    jobs = []
    for name in names:
        for seed in seeds:
            for budget in budgets:
                file = folder / f'{name}_{seed}_{budget}.json'
                if not file.exists():
                    jobs.append((file, args.source_dir, phase, name, seed, budget, ranks, penalties,
                                 args.octave, args.upstream))
    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i, future in enumerate(as_completed([executor.submit(ttc_job, *job) for job in jobs]), 1):
                future.result()
                if i % 10 == 0 or i == len(jobs):
                    print(f'ttc-{phase}: {i}/{len(jobs)} new trajectories', flush=True)


if __name__ == '__main__':
    main()

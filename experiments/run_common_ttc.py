"""Published TTC-TV solver on the common completion masks, with child CPU accounting."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import process_time, sleep

import numpy as np
from scipy.io import savemat, loadmat

from run_common_completion import (START, BUDGET, CPU_LIMIT, POINTS, REAL, SPECTRA, TUNE, EVAL,
                                   dataset, mask, rank_choices, seal)
from run_completion_transfer import FAMILIES, coordinates, write_json
from run_ttc_tv import DRIVER, bond_ranks, initial_tensor, layout, padded_index


ARMS = ((2, .01), (3, .01), (4, .01), (3, .1))
SOURCE = Path(__file__).resolve().parents[2]


def octave_cpu(process):
    if os.name == 'nt':
        from ctypes.wintypes import FILETIME, HANDLE

        elapsed = [FILETIME() for _ in range(4)]
        if not ctypes.windll.kernel32.GetProcessTimes(HANDLE(int(process._handle)), *map(ctypes.byref, elapsed)):
            raise OSError('GetProcessTimes failed for Octave')
        return sum((t.dwHighDateTime << 32) + t.dwLowDateTime for t in elapsed[2:]) * 1e-7
    try:
        fields = Path(f'/proc/{process.pid}/stat').read_text().rsplit(')', 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf('SC_CLK_TCK')
    except FileNotFoundError:
        times = os.times()
        return times.children_user + times.children_system


def solve(path, octave, upstream, remaining):
    def quote(target):
        return Path(target).resolve().as_posix().replace("'", "''")
    output = path.with_suffix('.out.mat')
    command = [octave, '--no-gui', '--quiet', '--eval',
               f"addpath('{quote(DRIVER.parent)}'); ttc_tv_octave('{quote(path)}', "
               f"'{quote(upstream)}', '{quote(output)}')"]
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with path.with_suffix('.log').open('w', encoding='utf-8') as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags) as process:
            while process.poll() is None:
                used = octave_cpu(process)
                if used >= remaining:
                    process.kill()
                    process.wait()
                    return None, used
                sleep(.1)
            used = octave_cpu(process)
    if process.returncode:
        raise RuntimeError(f'Octave exited with {process.returncode}: {path.with_suffix(".log").read_text(errors="replace")[-450:]}')
    return loadmat(output)['pred'].ravel(), used


def job(path, name, seed, mode, arm, budgets, octave, upstream):
    row = dict(dataset=name, seed=seed, mode=mode, method='ttc-tv', arm=arm,
               checkpoints={}, requested=BUDGET, history=[])
    try:
        observed, truth, ordered = dataset(name, SOURCE, seed if name in FAMILIES else 0)
        if len(ordered) < 2:
            row.update(status='not_applicable', message='The released TV solver needs two ordered physical axes')
            write_json(path, row)
            return row['status']
        shape = observed.shape
        pool, test = mask(name, mode, seed, observed, ordered)
        rank, penalty = arm
        smooth = ordered[:2]
        order = (*smooth, *(axis for axis in range(len(shape)) if axis not in smooth))
        dims, factors = layout(shape, smooth, order)
        center = float(observed.ravel()[pool[:START]].mean())
        scale = max(float(observed.ravel()[pool[:START]].std()), 1e-8)
        target = truth.ravel()[test].astype(float)
        row.update(initial=pool[:START].tolist(), test_sha256=hashlib.sha256(test.astype('<i8').tobytes()).hexdigest(),
                   shape=shape)
        cpu = 0.
        status = 'ok'
        path.parent.mkdir(parents=True, exist_ok=True)
        for n in budgets:
            init_cpu = process_time()
            history = pool[:n]
            row['history'] = history.tolist()
            y = (observed.ravel()[history].astype(float) - center) / scale
            x = coordinates(history, shape)[:, order]
            with TemporaryDirectory(dir=path.parent) as temp:
                mat = Path(temp) / 'data.mat'
                savemat(mat, dict(
                    n=np.asarray(dims, float), kn=padded_index(history, shape, order, dims, factors).astype(float),
                    test=padded_index(test, shape, order, dims, factors).astype(float), y=y,
                    init=initial_tensor(x, y, shape, ordered, order, dims, factors), idf=np.asarray([1, 3, len(dims)], float),
                    lambdas=np.asarray([penalty]), rank_profiles=bond_ranks(dims, rank).reshape(1,-1).astype(float),
                    maxitr=10., seed=float(seed), real=np.asarray([shape[a] for a in smooth], float)), oned_as='row')
                cpu += process_time() - init_cpu
                if cpu >= CPU_LIMIT:
                    status = 'timeout'
                    break
                mu, spent = solve(mat, octave, upstream, CPU_LIMIT - cpu)
                cpu += spent
                if mu is None or cpu >= CPU_LIMIT:
                    status = 'timeout'
                    break
                error = float(np.linalg.norm(center + scale * mu - target) / np.linalg.norm(target))
                row['checkpoints'][str(n)] = dict(error=error, fit_cpu=cpu, select_cpu=0.)
        row.update(status=status, fit_cpu=cpu, select_cpu=0.)
    except Exception as error:
        row.update(status='error', message=f'{type(error).__name__}: {error}')
    write_json(path, row)
    return row['status']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--octave', required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    root = args.output
    tuning = root / 'tune-ttc'
    jobs = []
    for name in FAMILIES:
        for seed in TUNE:
            for arm in ARMS:
                jobs.append((tuning/f'{name}_{seed}_{arm[0]}_{arm[1]}.json', name, seed, 'fixed', arm, POINTS))

    def run(jobs):
        jobs = [spec for spec in jobs if not spec[0].exists()
                or json.loads(spec[0].read_bytes())['status'] == 'error']
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(job, *spec, args.octave, args.upstream): spec[0] for spec in jobs}
            for i, future in enumerate(as_completed(pending), 1):
                status = future.result()
                if status != 'ok' or i % 10 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)} {status} {pending[future].name}', flush=True)

    run(jobs)

    def score(case, arm):
        name, seed = case
        row = json.loads((tuning/f'{name}_{seed}_{arm[0]}_{arm[1]}.json').read_bytes())
        final = row['checkpoints'].get('128')
        return (final['error'], final['fit_cpu']) if row['status'] == 'ok' and final else (np.inf, np.inf)

    ranking = rank_choices(ARMS, [(name, seed) for name in FAMILIES for seed in TUNE], score)
    _, cpu, index = ranking[0]
    chosen = ARMS[index]
    seal(root/'ttc-frozen.json', dict(selected=chosen, valid=bool(np.isfinite(cpu)), arms=ARMS,
                                      tune_seeds=TUNE, eval_seeds=EVAL))
    if not np.isfinite(cpu):
        raise RuntimeError('No TTC-TV arm completed the synthetic tuning panel')
    jobs = []
    for name in (*FAMILIES, *REAL):
        modes = ['fixed']
        if name in (*SPECTRA, 'carphone', 'indian-pines'):
            modes.append('block')
        if name in SPECTRA:
            modes.append('series')
        for mode in modes:
            for seed in EVAL:
                jobs.append((root/'completion'/f'{mode}_{name}_{seed}_ttc-tv.json', name, seed, mode, chosen, POINTS))
    run(jobs)


if __name__ == '__main__':
    main()

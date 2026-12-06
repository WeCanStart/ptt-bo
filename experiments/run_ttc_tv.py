"""TTC-TV control (Ko et al., 2020): the authors' Octave solver on our masks.

The script exports one MAT file per seed with the observed and test indices of
the smoothed TT run, a smooth initial tensor built from the revealed values and
the solver grid; runs ``ttc_tv_octave.m``; and stores relative errors.

Adaptation to spectra: each ordered physical axis becomes two adjacent TT
indices. A length without such a factorization is padded to the nearest
composite length; the added coordinates are never observed or evaluated. The
categorical axis is last, as the released solver places the first smoothed
axis at the first TT index.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat, savemat
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tensor_completion import load_tensor  # noqa: E402

TT = 'vi+additive+post0.15+sm1+decouple'
DRIVER = Path(__file__).with_name('ttc_tv_octave.m')


def split_size(size):
    """Nearest composite length at least ``size`` with its most balanced factors."""
    for length in range(max(4, size), size + 60):
        for first in range(int(length ** 0.5), 1, -1):
            if length % first == 0:
                return first, length // first
    raise ValueError(f'no composite length near {size}')


def layout(shape, ordered, order):
    dims, factors = [], {}
    for axis in order:
        if axis in ordered:
            factors[axis] = split_size(shape[axis])
            dims.extend(factors[axis])
        else:
            dims.append(shape[axis])
    return dims, factors


def padded_index(ids, shape, order, dims, factors):
    """One-based column-major indices of original flat entries on the padded TT grid."""
    coordinates = np.unravel_index(ids, shape)
    padded = []
    for axis in order:
        values = coordinates[axis]
        if axis in factors:
            padded.extend((values % factors[axis][0], values // factors[axis][0]))
        else:
            padded.append(values)
    strides = np.concatenate(([1], np.cumprod(dims)[:-1]))
    return sum(c * s for c, s in zip(padded, strides)) + 1


def bond_ranks(dims, rank):
    left = np.cumprod(dims)[:-1]
    right = np.cumprod(dims[::-1])[:-1][::-1]
    return np.minimum(rank, np.minimum(left, right)).astype(int)


def initial_tensor(x, y, shape, ordered, order, dims, factors):
    """Smooth interpolation of the revealed values on the padded TT grid."""
    sizes = [shape[axis] for axis in order]
    knots = [np.linspace(0, n - 1, min(n, 16)) if axis in ordered else np.arange(n)
             for axis, n in zip(order, sizes)]
    grid = np.stack(np.meshgrid(*knots, indexing='ij'), -1).reshape(-1, len(order)).astype(float)
    scale = np.maximum(1, np.asarray(sizes) - 1)
    is_ordered = np.array([axis in ordered for axis in order])
    categorical = [k for k, axis in enumerate(order) if axis not in ordered]

    def encode(points):
        return np.column_stack([points[:, is_ordered] / scale[is_ordered]]
                               + [np.eye(sizes[k])[points[:, k].astype(int)] / 2 for k in categorical])

    distance, nearest = cKDTree(encode(x)).query(encode(grid), k=min(len(x), 6))
    weights = 1 / np.maximum(distance, 0.025) ** 2
    image = ((weights * y[nearest]).sum(1) / weights.sum(1)).reshape([len(k) for k in knots])
    for k in np.flatnonzero(is_ordered):
        image = PchipInterpolator(knots[k], image, axis=k)(np.arange(sizes[k]))
    # Padding repeats the edge value of its physical axis.
    coordinates = [np.clip(np.arange(factors[axis][0] * factors[axis][1]), 0, shape[axis] - 1)
                   if axis in factors else np.arange(shape[axis]) for axis in order]
    padded = image[tuple(np.meshgrid(*coordinates, indexing='ij'))]
    # The first factor of each physical coordinate is the fast index in Octave.
    return padded.reshape(dims, order='F')


def export(args, seed, observed, ordered):
    # The mean-only TT sees the same indices and gives the same predictions as TT.
    file = Path(args.masks) / f'{seed}_{TT}_random.json'
    if not file.exists():
        file = Path(args.masks) / f'{seed}_mean{TT[2:]}_random.json'
    run = json.loads(file.read_text())
    shape = observed.shape
    if run['seed'] != seed or run['dataset'] != args.dataset or run['shape'] != list(shape):
        raise ValueError(f'{file}: different tensor or random split')
    # Ordered axes keep their relative order and precede the categorical axis.
    order = ([axis for axis in run['axis_order'] if axis in ordered]
             + [axis for axis in run['axis_order'] if axis not in ordered])
    dims, factors = layout(shape, ordered, order)
    history, test = np.asarray(run['history']), np.asarray(run['test'])
    if len(history) != 320 or len(test) != 1024 or len(set(np.r_[history, test])) != 1344:
        raise ValueError(f'{file}: different budget or nondisjoint masks')
    coordinates = np.column_stack([c for c in np.unravel_index(history, shape)])[:, order]
    y = (observed.ravel()[history] - run['location']) / run['scale']
    savemat(args.output / f'{seed}.mat', dict(
        n=np.asarray(dims, dtype=float), kn=padded_index(history, shape, order, dims, factors).astype(float),
        test=padded_index(test, shape, order, dims, factors).astype(float), y=y,
        init=initial_tensor(coordinates, y, shape, ordered, order, dims, factors),
        idf=np.asarray([1, 3, len(dims)], dtype=float), lambdas=np.asarray(args.lambdas),
        rank_profiles=np.vstack([bond_ranks(dims, rank) for rank in args.ranks]).astype(float),
        maxitr=float(args.maxitr), seed=float(seed),
        real=np.asarray([shape[order[0]], shape[order[1]]], dtype=float)), oned_as='row')
    return run, dims


def solve(job, timeout=360):
    path, octave, upstream = job
    output = path.with_suffix('.out.mat')
    pending = path.with_suffix('.partial.mat')

    def quote(target):
        return Path(target).resolve().as_posix().replace("'", "''")

    command = [octave, '--no-gui', '--quiet', '--eval',
               f"addpath('{quote(DRIVER.parent)}'); ttc_tv_octave('{quote(path)}', "
               f"'{quote(upstream)}', '{quote(pending)}')"]
    start = perf_counter()
    done = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=timeout)
    if done.returncode == 0:
        pending.replace(output)
    return path, done.returncode, done.stdout + done.stderr, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['flow', 'swnir-spectra', 'amino'], required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--masks', required=True, help='directory with the smoothed TT random runs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=lambda x: list(map(int, x.split(','))), required=True)
    parser.add_argument('--lambdas', default='0,0.001,0.01,0.1,1,10,100')
    parser.add_argument('--ranks', default='3')
    parser.add_argument('--maxitr', type=int, default=10)
    parser.add_argument('--octave', required=True)
    parser.add_argument('--upstream', required=True, help='directory with the released TTC *.m files')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.lambdas = [float(v) for v in args.lambdas.split(',')]
    args.ranks = [int(v) for v in args.ranks.split(',')]
    args.output.mkdir(parents=True, exist_ok=True)
    observed, _, ordered = load_tensor(args.dataset, args.source, 0)
    runs = {}
    for seed in args.seeds:
        runs[seed], dims = export(args, seed, observed, ordered)
    manifest = dict(dataset=args.dataset, seeds=args.seeds, lambdas=args.lambdas, ranks=args.ranks,
                    maxitr=args.maxitr, masks=str(args.masks), tt_dims=list(map(int, dims)),
                    rank_profiles=[bond_ranks(dims, rank).tolist() for rank in args.ranks],
                    error_scale='original units', initializer='coordinate-aligned PCHIP from observed values',
                    code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), DRIVER)},
                    upstream_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(Path(args.upstream).glob('*.m'))},
                    data_sha256=hashlib.sha256(Path(args.source).read_bytes()).hexdigest())
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('existing manifest describes a different experiment')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    jobs = [(args.output / f'{seed}.mat', args.octave, args.upstream) for seed in args.seeds
            if not (args.output / f'{seed}.out.mat').exists()]
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(solve, job) for job in jobs]):
            path, code, message, seconds = future.result()
            print(f'{path.stem}: exit={code} seconds={seconds:.1f}', flush=True)
            if code:
                failed += 1
                print(message[-2000:], flush=True)
    results = {}
    for seed, run in runs.items():
        file = args.output / f'{seed}.out.mat'
        if not file.exists():
            continue
        out = loadmat(file)
        truth = observed.ravel()[np.asarray(run['test'])]
        rows = {}
        for i, lam in enumerate(args.lambdas):
            for j, rank in enumerate(args.ranks):
                normalized = np.asarray(out['pred'][i, j], dtype=float).ravel()
                prediction = run['location'] + run['scale'] * normalized
                rows[f'lambda={lam},rank={rank}'] = dict(
                    relative=float(np.linalg.norm(prediction - truth) / np.linalg.norm(truth)),
                    train_residual=float(out['residual'][i, j]), tv1=float(out['tv'][i, j, 0]),
                    tv2=float(out['tv'][i, j, 1]), seconds=float(out['seconds'][i, j]))
        results[seed] = dict(tt_relative=run['checkpoints']['320']['relative'], ttc=rows,
                             history=run['history'], test=run['test'], location=run['location'], scale=run['scale'])
    if failed or len(results) != len(args.seeds):
        raise SystemExit(f'{failed} failed solves, {len(results)} of {len(args.seeds)} run outputs')
    payload = json.dumps(dict(manifest=manifest, results=results), indent=2, allow_nan=False)
    temporary = args.output / 'summary.tmp'
    temporary.write_text(payload + '\n')
    temporary.replace(args.output / 'summary.json')
    for key in next(iter(results.values()))['ttc']:
        errors = [row['ttc'][key]['relative'] for row in results.values()]
        ratio = [row['ttc'][key]['relative'] / row['tt_relative'] for row in results.values()]
        print(f"{key:22s} median={np.median(errors):.4f} geometric={np.exp(np.mean(np.log(errors))):.4f} "
              f"ttc/tt={np.exp(np.mean(np.log(ratio))):.3f} seconds={np.median([r['ttc'][key]['seconds'] for r in results.values()]):.1f}")


if __name__ == '__main__':
    main()

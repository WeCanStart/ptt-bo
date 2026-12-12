"""Two real signal selection tasks on 16^6 grids. No model selection on these data."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import process_time
import hashlib
import json

import numpy as np
from run_common_search import SOURCE, START, BUDGET, search_trajectory
from run_completion_transfer import read_dataset, write_json, SOURCES, EXPECTED_HASHES

OUT = Path(__file__).resolve().parents[1] / 'results/real_selection'
SHAPE = (16,) * 6
SEEDS = range(2100, 2120)
METHODS = {'tt-ucb': 3, 'pool-ucb': 3, 'random-prefix-ucb': 3, 'tt-mean': 3,
           'bt-logei': 128, 'random': 0, 'coordinate': 0}
TASKS = ('carphone', 'indian-pines')


def candidates(size):
    return np.array([np.rint(np.linspace(g[0], g[-1], 16)).astype(int)
                     for g in np.array_split(np.arange(size), 6)])


def keyframes(data, grid):
    # Hold the first/last keyframe outside their range and interpolate within it.
    x = data.reshape(-1, data.shape[-1]).astype(float)
    gram = x.T @ x / x.size

    def cost(a, b):
        start, stop = max(a, 0), min(b, len(gram))
        if start == stop:
            return 0.
        f = np.arange(start, stop)
        if a < 0 or b >= len(gram):
            j = b if a < 0 else a
            return float(np.sum(gram[f, f] + gram[j, j] - 2*gram[f, j]))
        t = (f - a) / (b - a)
        return float(np.sum(gram[f, f] + (1-t)**2*gram[a, a] + t**2*gram[b, b]
                            + 2*t*(1-t)*gram[a, b] - 2*((1-t)*gram[f, a] + t*gram[f, b])))

    first = np.array([cost(-1, j) for j in grid[0]])
    last = np.array([cost(j, len(gram)) for j in grid[-1]])
    links = [np.array([[cost(i, j) for j in right] for i in left])
             for left, right in zip(grid, grid[1:])]
    best = first
    for edge in links:
        best = (best[:, None] + edge).min(axis=0)
    optimum = float((best + last).min())

    def objective(ids):
        axes = np.unravel_index(ids, SHAPE)
        return first[axes[0]] + last[axes[-1]] + sum(
            edge[a, b] for edge, a, b in zip(links, axes, axes[1:]))
    return objective, None, optimum


def bands(data, grid):
    # 87 / 29 / 29 contiguous image rows, disjoint locations.
    x = data.reshape(-1, data.shape[-1]).astype(float)
    split = data.shape[1] * 29

    def predictor(train, target):
        mean = train.mean(0)
        a, b = train - mean, target - mean
        g, h = a.T @ a, b.T @ b
        ridge = 1e-4 * np.trace(g) / len(g)
        norm = np.trace(h)

        def score(idx):
            channels = grid[np.arange(6), np.unravel_index(idx, SHAPE)]
            coef = np.linalg.solve(g[np.ix_(channels, channels)] + ridge*np.eye(6), g[channels])
            residual = norm - 2*np.sum(coef*h[channels]) + np.sum(coef*(h[np.ix_(channels, channels)] @ coef))
            return float(np.sqrt(max(0., residual) / norm))
        return score

    valid = predictor(x[:3*split], x[3*split:4*split])
    test = predictor(x[:4*split], x[4*split:])
    return lambda ids: np.array([valid(i) for i in ids]), test, None


@lru_cache(maxsize=2)
def task(name):
    assert hashlib.sha256((SOURCE/SOURCES[name]).read_bytes()).hexdigest() == EXPECTED_HASHES[name]
    data = read_dataset(name, SOURCE, 0)[0]
    grid = candidates(data.shape[-1])
    objective, test, optimum = (keyframes if name == 'carphone' else bands)(data, grid)
    return SHAPE, tuple(range(6)), objective, test, optimum, {'grid': grid.tolist()}


def factory(name, seed, root):
    return task(name)


def coordinate(path, name, seed, *, task_fn=task):
    shape, _, objective, test, optimum, extra = task_fn(name)
    rng = np.random.default_rng(seed)
    history = rng.choice(np.prod(shape), START, replace=False).tolist()
    values, curve, cpu = [], {}, 0.
    started = process_time()

    def evaluate(i):
        nonlocal cpu
        t = process_time()
        values.append(float(objective([i])[0]))
        cpu += process_time() - t
        if len(values) >= START:
            curve[str(len(values))] = dict(error=max(0., min(values)-(optimum or 0.)),
                                           search_cpu=process_time()-started-cpu, oracle_cpu=cpu)
    for i in history:
        evaluate(i)
    while len(history) < BUDGET:
        before = len(history)
        for k in rng.permutation(6):
            point = list(np.unravel_index(history[int(np.argmin(values))], shape))
            for j in rng.permutation(16):
                point[k] = j
                i = int(np.ravel_multi_index(tuple(point), shape))
                if i not in history and len(history) < BUDGET:
                    history.append(i)
                    evaluate(i)
        if len(history) == before:
            i = int(rng.integers(np.prod(shape)))
            if i not in history:
                history.append(i)
                evaluate(i)
    row = dict(dataset=name, method='coordinate', seed=seed, status='ok', history=history,
               initial=history[:START], values=values, shape=shape, optimum=optimum, split=extra,
               curve=curve, search_cpu=curve['128']['search_cpu'], oracle_cpu=cpu)
    if test:
        row['test_error'] = test(history[int(np.argmin(values))])
    write_json(path, row)


def run(job):
    name, seed, method = job
    path = OUT/'runs'/f'{name}_{seed}_{method}.json'
    if not path.exists() or json.loads(path.read_bytes())['status'] != 'ok':
        if method == 'coordinate':
            coordinate(path, name, seed)
        else:
            status = search_trajectory(path, name, seed, method, METHODS[method], None, case_factory=factory)
            if status != 'ok':
                print(job, json.loads(path.read_bytes()).get('message', status), flush=True)


if __name__ == '__main__':
    jobs = [(name, seed, m) for seed in SEEDS for name in TASKS for m in METHODS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(run, jobs), 1):
            if i % 28 == 0:
                print(i, '/', len(jobs), flush=True)

"""Audit the real oracles and compare TT-cross with exact acquisition maximization."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
from math import prod
import numpy as np
import torch

from run_real_selection import task, SEEDS, TASKS, OUT, SHAPE, BUDGET, SOURCE
from run_completion_transfer import read_dataset, coordinates, write_json
from run_common_search import TT, FitConfig, build_model
from run_tt_acquisition_scaling import best_at, scan_prefixes, tensor_choice, random_prefix_choice


def verify_oracle(name):
    _, _, score, test, optimal, info = task(name)
    grid = np.array(info['grid'])
    data = read_dataset(name, SOURCE, 0)[0].astype(float)
    x = data.reshape(-1, data.shape[-1])
    ids = [0, prod(SHAPE)-1, *np.random.default_rng(42).choice(prod(SHAPE), 4).tolist()]
    for idx, value in zip(ids, score(ids)):
        pick = grid[np.arange(6), np.unravel_index(idx, SHAPE)]
        if name == 'carphone':
            # Reconstruct pixels directly, independently of the pair cost implementation.
            right = np.searchsorted(pick, np.arange(180)).clip(1, 5)
            a, b = pick[right-1], pick[right]
            w = ((np.arange(180)-a) / (b-a)).clip(0, 1)
            y = x[:, a]*(1-w) + x[:, b]*w
            np.testing.assert_allclose(value, ((x-y)**2).mean(), rtol=1e-10)
            assert optimal <= value
        else:
            for n, got in [(87, value), (116, test(idx))]:
                a, b = x[:145*n], x[145*n:145*(n+29)]
                center = a.mean(axis=0)
                a, b = a-center, b-center
                design = a[:, pick]
                reg = 1e-4*(a*a).sum()/200
                weights = np.linalg.solve(design.T@design + reg*np.eye(6), design.T@a)
                expected = np.linalg.norm(b-b[:, pick]@weights)/np.linalg.norm(b)
                np.testing.assert_allclose(got, expected, rtol=1e-9)
    print('Verified', name, flush=True)


def snapshot(job, *, task_fn=task, out=OUT):
    name, seed = job
    path = out/'snapshots'/f'{name}_{seed}.json'
    if path.exists():
        return
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    shape, ordered, obj, _, _, _ = task_fn(name)
    sampled = np.random.default_rng(seed).choice(prod(shape), BUDGET+128, replace=False)
    obs, pool = sampled[:BUDGET], sampled[BUDGET:]
    y = -obj(obs)
    model = build_model(TT+'+sm1', shape, ordered, seed, FitConfig(rank=3, steps=80, update_steps=8))
    model.fit(coordinates(obs, shape), (y-y.mean()) / max(y.std(), 1e-10))
    best_at(model, shape, pool)
    scan_prefixes(model, shape, obs, range(256), clock=process_time)
    start = process_time()
    oracle = scan_prefixes(model, shape, obs, range(prod(shape[:-1])), clock=process_time)
    duration = process_time() - start
    np.testing.assert_allclose(oracle['score'], best_at(model, shape, [oracle['index']])[1], atol=1e-10, rtol=0.)
    start = process_time()
    approx = tensor_choice(model, shape, obs, seed, 'tt-ucb')
    elapsed = process_time() - start
    prefix = random_prefix_choice(model, shape, obs, seed+100, elapsed, clock=process_time)
    _, pool_value = best_at(model, shape, pool)
    gaps = {m: oracle['score']-v for m, v in [('tt-ucb', approx['score']), ('pool-ucb', pool_value),
                                            ('random-prefix-ucb', prefix['score'])]}
    assert min(gaps.values()) >= -1e-10 and approx['index'] not in obs
    write_json(path, dict(name=name, seed=seed, exact_cpu=duration, cross_cpu=elapsed, gaps=gaps,
                          exact=oracle, cross=approx, prefix=prefix, observations=obs.tolist()))


if __name__ == '__main__':
    for name in TASKS:
        verify_oracle(name)
    with ProcessPoolExecutor(max_workers=2) as workers:
        list(workers.map(snapshot, [(name, seed) for seed in SEEDS for name in TASKS]))

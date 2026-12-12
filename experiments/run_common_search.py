"""Shared-start search on finite BO and HPO grids, with synthetic-only selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import prod
from pathlib import Path
import hashlib
import json
import sqlite3
import subprocess
from time import process_time

import numpy as np
from scipy.stats import qmc
import torch

from benchmark_tt_acquisition import sample_available
from pttbo.bo import ei_min, run_protes
from pttbo.bo_botorch import _TurboState
from pttbo.tensor_completion import FitConfig
from run_common_completion import START, BUDGET, CPU_LIMIT, TUNE, EVAL, rank_choices, seal
from run_completion_transfer import coordinates, write_json
from run_current_discrete_bo import _botorch_scores, problem
from run_tensor_completion import build_model
from run_tt_acquisition_scaling import best_at, random_prefix_choice, synthetic, tensor_choice
from run_tt_real_quality import HPO_DATASETS, HPO_GRID


SOURCE = Path(__file__).resolve().parents[2]
TT = 'vi+additive+post0.15+decouple'
TUNING_CASES = ('qubo', 'lowrank', 'additive', 'interactions')
BO_CASES = ('qubo-0', 'qubo-1', 'qubo-perm-0', 'qubo-perm-1', 'lowrank-0', 'lowrank-1',
            'nas101', 'pendulum', 'additive', 'interactions')
METHODS = {
    'tt-ei': (2, 3), 'sptt-ei': (2, 3), 'gp-ard-ei': (128,), 'gp-additive-ei': (128,),
    'gp-hamming-ei': (128,), 'gp-hamming-ts': (128,), 'gp-matern-ts': (128,),
    'bt-logei': (128,), 'bt-lognei': (128,), 'turbo': (128,),
    'saasbo': (16, 32), 'hebo-adam': (40, 60), 'hebo-grid': (16, 32),
    'protes': (3, 5), 'cmaes': (.2, .27), 'anneal': (.2, .35),
    'random': (0,), 'sobol': (0,), 'tt-ucb': (2, 3), 'pool-ucb': (2, 3),
    'random-prefix-ucb': (2, 3), 'tt-mean': (2, 3),
}
COMMON_METHODS = tuple(method for method in METHODS if method != 'hebo-adam')


def hpo_case(name, seed, cache_path):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import log_loss
    from sklearn.model_selection import train_test_split

    x, y = HPO_DATASETS[name](return_X_y=True)
    rest, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=seed)
    train, validation = train_test_split(rest, test_size=.25, stratify=y[rest], random_state=seed + 1)
    shape = tuple(map(len, HPO_GRID.values()))
    classes = np.unique(y)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(cache_path, timeout=60) as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS objective (idx INTEGER PRIMARY KEY, loss REAL, cpu REAL)')

    def classifier(index):
        axes = np.unravel_index(index, shape)
        params = {name: values[i].item() for i, (name, values) in zip(axes, HPO_GRID.items())}
        return HistGradientBoostingClassifier(**params, early_stopping=False, random_state=seed)

    def score(index, fit, evaluate):
        probabilities = classifier(index).fit(x[fit], y[fit]).predict_proba(x[evaluate])
        return float(log_loss(y[evaluate], probabilities, labels=classes))

    def truth(indices):
        losses, costs = [], []
        with sqlite3.connect(cache_path, timeout=60) as connection:
            for idx in map(int, indices):
                row = connection.execute('SELECT loss, cpu FROM objective WHERE idx=?', (idx,)).fetchone()
                if row is None:
                    first = process_time()
                    loss = score(idx, train, validation)
                    row = (loss, process_time() - first)
                    connection.execute('INSERT OR IGNORE INTO objective VALUES (?, ?, ?)', (idx, *row))
                    connection.commit()
                losses.append(row[0])
                costs.append(row[1])
        truth.charged = sum(costs)
        return losses

    truth.charged = 0.

    return shape, tuple(range(len(shape))), truth, lambda i: score(i, rest, test), None, dict(
        train=train.tolist(), validation=validation.tolist(), test=test.tolist())


def search_case(name, seed, root):
    if name in HPO_DATASETS:
        return hpo_case(name, seed, root/'oracle-cache'/f'{name}_{seed}.sqlite')
    if name in ('additive', 'interactions'):
        shape, ordered, value = synthetic(name, 16, seed)
        return shape, ordered, lambda i: -value(i), None, -1., {}
    source = {'nas101': SOURCE/'references/nasbench_data/nasbench101_chain.csv',
              'pendulum': SOURCE/'active_pendulum_grid.csv'}.get(name)
    _, y, heldout, shape = problem(f'{name}-{seed}' if name in ('qubo', 'lowrank') else name, source)
    ordered = tuple(range(len(shape))) if name == 'pendulum' else ()
    return shape, ordered, y.__getitem__, lambda i: float(heldout[i]), float(y.min()), {}


def unused_grid_point(shape, proposed, occupied, rng):
    point = np.clip(np.rint(proposed).astype(int), 0, np.asarray(shape) - 1)
    index = int(np.ravel_multi_index(point, shape))
    if index not in occupied:
        return index
    # Project ties to the nearest unused one-axis neighbour before using the shared candidate pool.
    neighbors = np.repeat(point[None, :], 2 * len(shape), axis=0)
    neighbors[np.arange(len(neighbors)), np.repeat(np.arange(len(shape)), 2)] += np.tile((-1, 1), len(shape))
    valid = np.all((neighbors >= 0) & (neighbors < np.asarray(shape)), axis=1)
    candidates = np.ravel_multi_index(neighbors[valid].T, shape)
    available = [i for i in candidates if i not in occupied]
    return int(rng.choice(available)) if available else int(sample_available(shape, list(occupied), 1, rng)[0])


def search_job(path, name, seed, method, parameter, hebo_python):
    if path.exists():
        return 'cached'
    path.parent.mkdir(parents=True, exist_ok=True)
    lease = path.with_suffix('.lease')
    try:
        lock = lease.open('x')
    except FileExistsError:
        return 'leased'
    lock.close()
    try:
        return search_trajectory(path, name, seed, method, parameter, hebo_python)
    finally:
        lease.unlink(missing_ok=True)


def search_trajectory(path, name, seed, method, parameter, hebo_python, *, case_factory=search_case):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    run = dict(dataset=name, seed=seed, method=method, parameter=parameter, history=[], curve={})
    hebo = None
    child_cpu = 0.
    try:
        shape, ordered, objective, test, optimum, extra = case_factory(name, seed, path.parent.parent)
        rng = np.random.default_rng(seed)
        history = rng.choice(prod(shape), START, replace=False).tolist()
        occupied = set(history)
        run.update(initial=history.copy(), shape=shape, optimum=optimum, split=extra)
        values = []
        scale_x = np.asarray(shape) - 1
        oracle_cpu = 0.
        oracle_physical = 0.
        started = process_time()

        def oracle(indices):
            nonlocal oracle_cpu, oracle_physical
            before = process_time()
            y = np.array(objective(np.asarray(indices)), dtype=float)
            physical = process_time() - before
            oracle_physical += physical
            oracle_cpu += getattr(objective, 'charged', physical)
            if not np.all(np.isfinite(y)):
                raise FloatingPointError('Nonfinite objective')
            return y

        def cost():
            return max(0., process_time() - started - oracle_physical) + child_cpu

        def record(n):
            best = min(values[:n])
            run['curve'][str(n)] = dict(error=float(best if optimum is None else max(0, best - optimum)),
                                        search_cpu=cost(), oracle_cpu=oracle_cpu)

        def relay(request):
            nonlocal child_cpu
            hebo.stdin.write(json.dumps(request) + '\n')
            hebo.stdin.flush()
            output = hebo.stdout.readline()
            if not output:
                raise RuntimeError(f'HEBO worker exited with code {hebo.poll()}')
            reply = json.loads(output)
            child_cpu += reply['cpu']
            if 'error' in reply:
                raise RuntimeError(reply['error'])
            return reply['value']

        values.extend(oracle(history).tolist())
        record(START)
        center = float(np.mean(values))
        scale = max(float(np.std(values)), 1e-10)
        step_config = FitConfig(rank=int(parameter) if method in ('tt-ei', 'sptt-ei', 'tt-ucb', 'pool-ucb',
                                                                  'random-prefix-ucb', 'tt-mean') else 3,
                                steps=80, update_steps=8)
        gp = method.startswith('gp-')
        tt_selector = method in ('tt-ucb', 'pool-ucb', 'random-prefix-ucb', 'tt-mean')
        if gp or method in ('tt-ei', 'sptt-ei', 'saasbo') or tt_selector:
            names = {'tt-ei': TT, 'sptt-ei': 'sptt', 'saasbo': 'saas'}
            model_name = names.get(method, method.rsplit('-', 1)[0] if gp else TT)
            if (method == 'tt-ei' or tt_selector) and ordered:
                model_name += '+sm1'
            model = build_model(model_name, shape, ordered, seed, step_config)
        if method == 'turbo':
            region = _TurboState(len(shape))
            region.best_value = -(min(values) - center) / scale
        elif method == 'sobol':
            sequence = qmc.Sobol(len(shape), scramble=True, seed=seed).random_base2(7)
        elif method == 'anneal':
            incumbent = int(np.argmin(values))
        elif method == 'cmaes':
            import cma
            x_best = coordinates([history[int(np.argmin(values))]], shape)[0] / scale_x
            es = cma.CMAEvolutionStrategy(x_best, float(parameter), {'bounds': [0, 1], 'seed': seed, 'verbose': -9})
            proposals, batch, pos = es.ask(), [], 0
        elif method.startswith('hebo-'):
            if not hebo_python:
                raise RuntimeError('No HEBO interpreter specified')
            flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
            hebo = subprocess.Popen([hebo_python, '-u', str(Path(__file__).with_name('common_hebo_worker.py'))],
                                    text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    creationflags=flags)
            relay(dict(op='init', seed=seed, shape=shape, epochs=parameter, x=coordinates(history, shape).tolist(),
                       y=((np.asarray(values) - center) / scale).tolist()))
        elif method == 'protes':
            def batch_objective(x):
                ids = np.ravel_multi_index(x.T, shape)
                if len(history) == START and np.array_equal(ids, history):
                    return (np.asarray(values) - center) / scale
                fixed = []
                for j, index in enumerate(ids):
                    if index in occupied:
                        index = unused_grid_point(shape, x[j], occupied, rng)
                        x[j] = np.unravel_index(index, shape)
                    occupied.add(index)
                    fixed.append(int(index))
                for index in fixed:
                    history.append(index)
                    values.extend(oracle([index]).tolist())
                    record(len(history))
                return (np.asarray(values[-len(ids):]) - center) / scale
            run_protes(batch_objective, len(shape), shape[0], BUDGET, seed, k=5, k_top=2,
                       r=parameter, X_init=coordinates(history, shape))
        status = 'ok'
        while len(history) < BUDGET:
            if cost() >= CPU_LIMIT:
                status = 'timeout'
                break
            n = len(history)
            query_seed = seed * 1000 + n
            points = coordinates(history, shape)
            y = (np.asarray(values) - center) / scale
            pool = sample_available(shape, history, min(128, prod(shape) - n), np.random.default_rng(query_seed))
            candidates = coordinates(pool, shape)
            if method == 'random':
                pick = pool[0]
            elif method == 'sobol':
                pick = unused_grid_point(shape, sequence[n-START] * scale_x, occupied, rng)
            elif method == 'anneal':
                distances = (candidates != points[incumbent]).sum(axis=1)
                pick = rng.choice(pool[distances == distances.min()])
            elif method == 'cmaes':
                pick = unused_grid_point(shape, np.asarray(proposals[pos]) * scale_x, occupied, rng)
            elif method.startswith('hebo-'):
                request = dict(op='suggest')
                if method == 'hebo-grid':
                    request['candidates'] = candidates.tolist()
                pick = unused_grid_point(shape, relay(request), occupied, rng)
            elif method.startswith('bt-') or method == 'turbo':
                if method == 'turbo':
                    inside = np.max(np.abs((candidates - points[y.argmin()]) / scale_x), axis=1) <= region.length / 2
                    if np.any(inside):
                        pool, candidates = pool[inside], candidates[inside]
                score = _botorch_scores(method, points / scale_x, y, candidates / scale_x, seed, n)
                pick = pool[np.argmax(score)]
            else:
                if method != 'saasbo' or (n - START) % parameter == 0:
                    model.fit(points, -y if tt_selector else y)
                if method == 'pool-ucb':
                    pick, _ = best_at(model, shape, pool)
                elif method == 'random-prefix-ucb':
                    pick = random_prefix_choice(model, shape, history, query_seed, .075, clock=process_time)['index']
                elif tt_selector:
                    pick = tensor_choice(model, shape, history, query_seed, method)['index']
                elif method.endswith('-ts'):
                    score = model.model.sample_on(model.encode(candidates), rng)[0]
                    pick = pool[np.argmin(score)]
                else:
                    mu, var = model.predict(candidates)
                    score = ei_min(mu, np.sqrt(np.maximum(1e-15, var)), y.min())
                    pick = pool[np.argmax(score)]
            if cost() >= CPU_LIMIT:
                status = 'timeout'
                break
            if pick in occupied:
                raise AssertionError('duplicate query')
            z = float(oracle([pick])[0])
            new = (z - center) / scale
            if method == 'anneal':
                change = new - y[incumbent]
                if change <= 0 or rng.random() < np.exp(-change / (parameter * .95 ** (n - START))):
                    incumbent = n
            elif method == 'cmaes':
                batch.append(new)
                pos += 1
                if pos == len(proposals):
                    es.tell(proposals, batch)
                    proposals, batch, pos = es.ask(), [], 0
            elif method == 'turbo':
                region.update(-new)
                if region.restart_triggered:
                    region = _TurboState(len(shape))
                    region.best_value = -min(y.min(), new)
            elif method.startswith('hebo-'):
                relay(dict(op='observe', x=list(map(int, np.unravel_index(pick, shape))), y=new))
            history.append(int(pick))
            occupied.add(pick)
            values.append(z)
            record(len(history))
        run.update(status=status, history=history, values=values, search_cpu=cost(), oracle_cpu=oracle_cpu)
        if test is not None and status == 'ok':
            before = process_time()
            run.update(test_error=test(history[int(np.argmin(values))]), test_cpu=process_time() - before)
    except Exception as error:
        run.update(status='error', message=f'{type(error).__name__}: {error}')
        if 'history' in locals():
            run['history'] = history
    finally:
        if hebo is not None:
            hebo.stdin.close()
            try:
                hebo.wait(timeout=5)
            except subprocess.TimeoutExpired:
                hebo.kill()
                hebo.wait()
    write_json(path, run)
    return run['status']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('tune', 'evaluate', 'all'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--methods', default=','.join(COMMON_METHODS))
    parser.add_argument('--cases', help='Optional subset of evaluation datasets. Tuning always uses all synthetic cases.')
    parser.add_argument('--hebo-python', default=str(SOURCE/'hebo_env/python.exe'))
    args = parser.parse_args()
    methods = tuple(args.methods.split(','))
    for stage in ('tune', 'evaluate'):
        if args.stage not in ('all', stage):
            continue
        folder = args.output / f'{stage}-search'
        jobs = []
        for method in methods:
            freeze = args.output / 'search-frozen' / f'{method}.json'
            if stage == 'tune':
                manifest = dict(method=method, parameters=METHODS[method], seeds=TUNE, cases=TUNING_CASES,
                                checkpoints=(32, 64, 96, 128), cpu_limit=CPU_LIMIT)
                seal(args.output / 'search-tuning-plans' / f'{method}.json', manifest)
                cases = TUNING_CASES
                seeds = TUNE
                params = METHODS[method]
            else:
                locked = json.loads(freeze.read_bytes())
                cases = tuple(args.cases.split(',')) if args.cases else (*BO_CASES, *HPO_DATASETS)
                if not set(cases) <= set((*BO_CASES, *HPO_DATASETS)):
                    parser.error('Unknown evaluation dataset')
                seeds = EVAL
                params = (locked['parameter'],)
                if not locked['valid']:
                    for case in cases:
                        for seed in seeds:
                            path = folder / f'{case}_{seed}_{method}_{params[0]}.json'
                            write_json(path, dict(dataset=case, seed=seed, method=method, status='tuning_failed',
                                                  history=[], curve={}, message='No completed candidate on the synthetic panel'))
                    continue
            for case in cases:
                for seed in seeds:
                    for parameter in params:
                        path = folder / f'{case}_{seed}_{method}_{parameter}.json'
                        if not path.exists():
                            jobs.append((path, case, seed, method, parameter, args.hebo_python))
        print(f'{stage}: {len(jobs)} search jobs', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(search_job, *job): job[0] for job in jobs}
            for i, future in enumerate(as_completed(pending), 1):
                status = future.result()
                if status not in ('ok', 'cached', 'leased') or i % 20 == 0 or i == len(jobs):
                    print(f'{stage} {i}/{len(jobs)} {status} {pending[future].name}', flush=True)
        if stage == 'tune':
            for method in methods:
                def outcomes(case, parameter):
                    name, seed = case
                    r = json.loads((folder / f'{name}_{seed}_{method}_{parameter}.json').read_bytes())
                    return (r['curve']['128']['error'], r['search_cpu']) if r['status'] == 'ok' else (np.inf, np.inf)
                cases = [(name, seed) for name in TUNING_CASES for seed in TUNE]
                ranked = rank_choices(METHODS[method], cases, outcomes)
                _, cost, index = ranked[0]
                path = args.output / 'search-tuning-plans' / f'{method}.json'
                seal(args.output / 'search-frozen' / f'{method}.json',
                     dict(parameter=METHODS[method][index], valid=bool(np.isfinite(cost)),
                          ranking=[[score, cpu if np.isfinite(cpu) else None, i] for score, cpu, i in ranked],
                          tuning_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()

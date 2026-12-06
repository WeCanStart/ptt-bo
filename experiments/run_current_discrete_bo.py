"""Finite-pool BO with the current independent-entry TT and earlier optimizers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pttbo.bo import ei_min, power_warp, run_protes
from pttbo.tensor_completion import FitConfig
from run_tensor_completion import build_model


@lru_cache(maxsize=8)
def problem(name, source):
    if name in ('nas101', 'pendulum'):
        table = np.loadtxt(source, delimiter=',')
        dims = 5 if name == 'nas101' else 6
        if table.shape != (3 ** dims, dims + 2):
            raise ValueError(f'unexpected finite grid dimensions for {name}')
        x = np.rint(table[:, :dims] * 2).astype(int)
        return x, table[:, dims], table[:, dims + 1], (3,) * dims
    name, instance = name.rsplit('-', 1)
    number = int(instance)
    rng = np.random.default_rng(700 + number)
    if name.startswith('qubo'):
        shape = (2,) * 12
        x = np.indices(shape).reshape(len(shape), -1).T.copy()
        positions = np.arange(len(shape))
        band = np.exp(-((positions[:, None] - positions[None, :]) / 2.) ** 2)
        weights = rng.normal(size=band.shape) * band
        axes = rng.permutation(len(shape)) if name == 'qubo-perm' else positions
        y = np.einsum('bi,ij,bj->b', x[:, axes], weights, x[:, axes])
    elif name == 'lowrank':
        shape = (3,) * 8
        x = np.indices(shape).reshape(len(shape), -1).T.copy()
        ranks = (1, 3, 3, 3, 3, 3, 3, 3, 1)
        mean = np.ones((len(x), 1))
        for axis, (left, right) in enumerate(zip(ranks, ranks[1:])):
            core = 0.3 * rng.normal(size=(shape[axis], left, right)) + np.eye(left, right)
            mean = np.einsum('bi,bij->bj', mean, core[x[:, axis]])
        y = mean[:, 0]
    else:
        raise ValueError(name)
    return x, y, y, shape


def _botorch_scores(method, x, y, pool, seed, iteration):
    from botorch.acquisition import qLogNoisyExpectedImprovement
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.generation import MaxPosteriorSampling
    from pttbo.bo_botorch import _fit_gp
    if method.endswith('-warp'):
        y = power_warp(y)
    x = torch.as_tensor(x, dtype=torch.float64)
    pool = torch.as_tensor(pool, dtype=torch.float64)
    target = torch.as_tensor(-y[:, None], dtype=torch.float64)
    torch.manual_seed(seed + iteration)
    model = _fit_gp(x, target)
    with torch.no_grad():
        if method == 'bt-lognei':
            acq = qLogNoisyExpectedImprovement(model=model, X_baseline=x, prune_baseline=True)
            return acq(pool[:, None]).numpy()
        if method.startswith('turbo'):
            best = MaxPosteriorSampling(model, replacement=False)(pool, num_samples=1)
            return -(pool - best[0]).square().sum(1).numpy()
        return LogExpectedImprovement(model, best_f=target.max())(pool[:, None]).numpy()


def run_one(args, name, method, seed):
    torch.set_num_threads(1)
    points, y, heldout, shape = problem(name, args.source)
    if not 0 < args.start < args.budget <= len(y):
        raise ValueError('require 0 < start < budget <= number of eligible points')
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(y))
    history = permutation[:args.start].tolist()
    size = np.asarray(shape) - 1
    normalized_x = points / size
    center, scale = y[history].mean(), max(1e-10, y[history].std())
    target = (y - center) / scale
    times = [0.] * args.start
    config = FitConfig(steps=args.steps, update_steps=args.update_steps)
    method_name, _, policy = method.partition(':')
    if method_name.startswith(('vi', 'sptt', 'gp-', 'saas')):
        ordered = tuple(range(len(shape))) if name == 'pendulum' else ()
        model = build_model(method_name, shape, ordered, seed, config)
    if method_name.startswith('turbo'):
        from pttbo.bo_botorch import _TurboState
        region = _TurboState(len(shape))
        region.best_value = -float(target[history].min())
    if method_name == 'anneal':
        anneal_incumbent = history[np.argmin(y[history])]
    if method_name == 'cmaes':
        import cma
        es = cma.CMAEvolutionStrategy(normalized_x[history[np.argmin(y[history])]], 0.27,
                                      {'bounds': [0, 1], 'seed': seed + 1, 'verbose': -9})
        proposals, results, index = es.ask(), [], 0
    if method_name.startswith('hebo'):
        import pandas as pd
        from hebo.design_space.design_space import DesignSpace
        from hebo.optimizers.hebo import HEBO
        columns = [f'x{i}' for i in range(len(shape))]
        space = DesignSpace().parse([dict(name=c, type='int', lb=0, ub=int(n - 1))
                                    for c, n in zip(columns, shape)])
        np.random.seed(seed)
        torch.manual_seed(seed)
        options = dict(optimizer='adam', lr=0.01, num_epochs=60,
                       noise_lb=8e-4, pred_likeli=False) if method_name == 'hebo-adam' else None
        opt = HEBO(space, rand_sample=args.start, scramble_seed=seed, model_config=options)
        opt.observe(pd.DataFrame(points[history], columns=columns), target[history, None])
    if method_name == 'sobol':
        from scipy.stats import qmc
        sequence = qmc.Sobol(len(shape), scramble=True, seed=seed).random_base2((args.budget - 1).bit_length())
    if method_name == 'protes':
        index_map = {tuple(x): i for i, x in enumerate(points)}
        seen = set()

        def oracle(x):
            indices = []
            for row in x:
                candidate = index_map[tuple(row)]
                if candidate in seen:
                    available = np.setdiff1d(permutation, list(seen))
                    candidate = int(available[rng.integers(len(available))])
                    row[:] = points[candidate]
                seen.add(candidate)
                indices.append(candidate)
            return target[indices]

        now = perf_counter()
        chosen, _ = run_protes(oracle, len(shape), shape[0], args.budget, seed,
                               k=5, k_top=2, X_init=points[history])
        history = [index_map[tuple(x)] for x in chosen]
        times.extend([(perf_counter() - now) / (args.budget - args.start)] * (args.budget - args.start))
    while len(history) < args.budget:
        now = perf_counter()
        step = len(history) - args.start
        available = permutation[~np.isin(permutation, history)]
        candidates = rng.choice(available, min(len(available), args.candidates), replace=False)
        if method_name == 'random':
            index = available[0]
        elif method_name == 'sobol':
            goal = sequence[step]
            index = available[np.argmin(np.sum((normalized_x[available] - goal) ** 2, axis=1))]
        elif method_name == 'anneal':
            distance = np.sum(points[candidates] != points[anneal_incumbent], axis=1)
            nearest = candidates[distance == distance.min()]
            index = nearest[rng.integers(len(nearest))]
            delta = target[index] - target[anneal_incumbent]
            if delta <= 0 or rng.random() < np.exp(-delta / (0.25 * 0.95 ** step)):
                anneal_incumbent = int(index)
        elif method_name == 'cmaes':
            proposal = proposals[index]
            pick = available[np.argmin(np.sum((normalized_x[available] - proposal) ** 2, axis=1))]
            results.append(float(target[pick]))
            index += 1
            if index == len(proposals):
                es.tell(proposals, results)
                proposals, results, index = es.ask(), [], 0
            chosen = int(pick)
        elif method_name.startswith('hebo'):
            log = StringIO()
            with redirect_stdout(log):
                proposal = opt.suggest(n_suggestions=1)
            if 'give up fitting' in log.getvalue() or 'output random predictions' in log.getvalue():
                raise FloatingPointError('HEBO GP failed and fell back to random predictions')
            p = proposal[columns].to_numpy(dtype=int)[0]
            index = available[np.argmin(np.sum((points[available] - p) ** 2, axis=1))]
            opt.observe(pd.DataFrame(points[[index]], columns=columns), target[[index], None])
        elif method_name.startswith(('bt-', 'turbo')):
            if method_name.startswith('turbo'):
                best_point = normalized_x[history[np.argmin(target[history])]]
                inside = np.max(np.abs(normalized_x[candidates] - best_point), axis=1) <= region.length / 2
                if np.any(inside):
                    candidates = candidates[inside]
            values = _botorch_scores(method_name, normalized_x[history], target[history],
                                     normalized_x[candidates], seed, step)
            index = candidates[np.argmax(values)]
            if method_name.startswith('turbo'):
                region.update(-float(target[index]))
                if region.restart_triggered:
                    region = type(region)(len(shape))
                    region.best_value = -float(target[history].min())
        else:
            fit_y = power_warp(target[history]) if policy == 'warp' else target[history]
            if method_name != 'saas' or step % args.saas_every == 0:
                model.fit(points[history], fit_y)
            mean, variance = model.predict(points[candidates])
            deviation = np.sqrt(np.maximum(variance, 1e-15))
            if policy == 'ts' and method_name.startswith('gp-'):
                encoded = normalized_x[candidates] if model.ordinal else points[candidates]
                sample = model.model.sample_on(encoded, rng)[0]
                index = candidates[np.argmin(sample)]
            elif policy == 'ts' and method_name.startswith('vi'):
                mean = np.ones((len(candidates), 1))
                for axis, (m, s) in enumerate(zip(model.model.means, model.model.scales)):
                    g = m.detach().numpy() + rng.normal(size=m.shape) * s.detach().numpy()
                    mean = np.einsum('bi,bij->bj', mean, g[points[candidates, axis]])
                index = candidates[np.argmin(mean[:, 0])]
            elif policy == 'mean':
                index = candidates[np.argmin(mean)]
            else:
                index = candidates[np.argmax(ei_min(mean, deviation, fit_y.min()))]
        if method_name != 'cmaes':
            chosen = int(index)
        history.append(chosen)
        times.append(perf_counter() - now)
    if len(set(history)) != args.budget:
        raise AssertionError('duplicate queries')
    return dict(problem=name, seed=seed, method=method, history=history,
                y=y[history].tolist(), minimum=float(y.min()),
                heldout=float(heldout[history[np.argmin(y[history])]]), time=times,
                n_init=args.start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--problems', default='qubo-0,nas101')
    parser.add_argument('--methods', default='random,vi:ei,gp-ard:ei,protes')
    parser.add_argument('--source', default='../references/nasbench_data/nasbench101_chain.csv')
    parser.add_argument('--seeds', default='60,61,62,63,64')
    parser.add_argument('--output', type=Path, required=True)
    for k, v in dict(start=12, budget=48, candidates=128, workers=4,
                     steps=80, update_steps=8, saas_every=4).items():
        parser.add_argument('--' + k.replace('_', '-'), type=int, default=v)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = vars(args).copy()
    manifest.pop('output')
    manifest['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if any(p in ('nas101', 'pendulum') for p in args.problems.split(',')):
        manifest['data_sha256'] = hashlib.sha256(Path(args.source).read_bytes()).hexdigest()
    metadata = args.output / 'manifest.json'
    if metadata.exists() and json.loads(metadata.read_text()) != manifest:
        raise ValueError('existing manifest describes a different experiment')
    metadata.write_text(json.dumps(manifest, indent=2) + '\n')
    jobs = [(p, m, int(s)) for p in args.problems.split(',') for m in args.methods.split(',')
            for s in args.seeds.split(',')]
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {}
        for p, m, s in jobs:
            path = args.output / f"{p}_{m.replace(':', '-')}_{s}.json"
            if not path.exists():
                pending[executor.submit(run_one, args, p, m, s)] = path
        for future in as_completed(pending):
            path = pending[future]
            try:
                out = future.result()
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(out, allow_nan=False) + '\n')
                temporary.replace(path)
                print(f"{path.stem}: regret={min(out['y']) - out['minimum']:.5g} "
                      f"seconds={sum(out['time']):.3f}", flush=True)
            except Exception as error:
                print(f'{path.stem}: {type(error).__name__}: {error}', flush=True)
                errors += 1
    if errors:
        raise SystemExit(f'{errors} runs failed')


if __name__ == '__main__':
    main()

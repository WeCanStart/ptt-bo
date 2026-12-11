"""Paired real-data comparisons of TT query policies in HPO and completion."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from math import prod
from pathlib import Path
from time import process_time

import numpy as np
import torch
from sklearn.datasets import load_digits, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from benchmark_tt_acquisition import MODEL, sample_available
from pttbo.grid_uncertainty import mean_squared_grid_covariance
from pttbo.tensor_completion import FitConfig, acquisition_score, squared_separation
from run_completion_transfer import coordinates, write_json
from run_tensor_completion import build_model
from run_tt_acquisition_scaling import best_at, new_model, random_prefix_choice, tensor_choice
from run_tt_acquisition_study import load_case


HPO_GRID = {
    'learning_rate': np.geomspace(.04, .45, 16),
    'max_iter': np.arange(24, 104, 5),
    'max_leaf_nodes': np.arange(4, 36, 2),
    'min_samples_leaf': np.arange(2, 34, 2),
    'l2_regularization': np.r_[0., np.geomspace(.001, 10., 15)],
    'max_features': np.linspace(.25, 1., 16),
}
HPO_DATASETS = {'digits': load_digits, 'wine': load_wine}
HPO_POLICIES = ('tt-ucb', 'random-prefix-ucb', 'pool-ucb', 'tt-mean')
COMPLETION_DATASETS = ('swnir-spectra', 'indian-pines')
COMPLETION_POLICIES = ('random', 'maximin', 'space-var', 'sampled-integrated', 'grid-integrated')
HYBRID_POLICIES = ('random', 'space-var', 'grid-space')
TIME_BUDGET = .075


def hpo_job(dataset, seed, budget, _source_dir, policies):
    torch.set_num_threads(1)
    x, y = HPO_DATASETS[dataset](return_X_y=True)
    indices = np.arange(len(y))
    rest, test = train_test_split(indices, test_size=.2, stratify=y, random_state=seed)
    train, validation = train_test_split(rest, test_size=.25, stratify=y[rest], random_state=seed + 1)
    shape = tuple(len(values) for values in HPO_GRID.values())
    if budget > prod(shape):
        raise ValueError('HPO budget exceeds the grid')
    ordered = tuple(range(len(shape)))
    classes = np.unique(y)
    cache = {}

    def classifier(index):
        axes = np.unravel_index(index, shape)
        params = {name: values[i].item() for i, (name, values) in zip(axes, HPO_GRID.items())}
        return HistGradientBoostingClassifier(**params, early_stopping=False, random_state=seed)

    def target(indices):
        for index in indices:
            if index not in cache:
                before = process_time()
                clf = classifier(index).fit(x[train], y[train])
                loss = log_loss(y[validation], clf.predict_proba(x[validation]), labels=classes)
                cache[index] = (float(loss), process_time() - before)
        return -np.array([cache[index][0] for index in indices])

    start = np.random.default_rng(seed).choice(prod(shape), 24, replace=False)
    target(start)
    result = {'dataset': dataset, 'seed': seed, 'shape': shape, 'initial': start.tolist(),
              'train': train.tolist(), 'validation': validation.tolist(), 'test': test.tolist(), 'runs': {}}
    for policy in policies:
        before = process_time()
        model, location, scale = new_model(shape, ordered, seed, start, target)
        fit_cpu = process_time() - before
        acquisition_cpu = 0.
        objective_cpu = sum(cache[i][1] for i in start)
        history = start.copy()
        curve = [[24, float(-target(history).max()), fit_cpu, acquisition_cpu, objective_cpu]]
        for step in range(24, budget):
            query_seed = seed * 1000 + step
            before = process_time()
            if policy == 'pool-ucb':
                pool = sample_available(shape, history, 128, np.random.default_rng(query_seed))
                index, _ = best_at(model, shape, pool)
            elif policy == 'random-prefix-ucb':
                index = random_prefix_choice(model, shape, history, query_seed, TIME_BUDGET,
                                             clock=process_time)['index']
            else:
                index = tensor_choice(model, shape, history, query_seed, policy)['index']
            acquisition_cpu += process_time() - before
            if index in history:
                raise AssertionError('duplicate configuration')
            history = np.append(history, index)
            values = target(history)
            objective_cpu += cache[index][1]
            curve.append([step + 1, float(-values.max()), fit_cpu, acquisition_cpu, objective_cpu])
            if step + 1 < budget:
                before = process_time()
                model.fit(coordinates(history, shape), (values - location) / scale)
                fit_cpu += process_time() - before
        winner = int(history[values.argmax()])
        clf = classifier(winner).fit(x[rest], y[rest])
        test_probability = clf.predict_proba(x[test])
        result['runs'][policy] = {
            'history': history.tolist(), 'curve': curve, 'winner': winner,
            'test_log_loss': float(log_loss(y[test], test_probability, labels=classes)),
            'test_accuracy': float(accuracy_score(y[test], classes[test_probability.argmax(axis=1)])),
        }
    return result


def completion_choice(model, shape, ordered, observed, test, policy, seed):
    rng = np.random.default_rng(seed)
    blocked = np.r_[observed, test]
    ids = sample_available(shape, blocked, 1 if policy == 'random' else 128, rng)
    if policy == 'random':
        return int(ids[0])
    candidates = coordinates(ids, shape)
    if policy in ('grid-integrated', 'grid-space'):
        _, variance = model.predict(candidates)
        scores = mean_squared_grid_covariance(model.model, candidates) / (
            variance + model.noise_variance
        ).clip(min=1e-15)
        if policy == 'grid-space':
            separation = squared_separation(candidates, coordinates(observed, shape), shape, ordered)
            scores = (0.25 + scores / max(scores.mean(), 1e-15)) * separation
    else:
        references = None
        if policy == 'sampled-integrated':
            references = coordinates(rng.choice(prod(shape), 64, replace=False), shape)
            policy = 'integrated'
        scores = acquisition_score(policy, model, candidates, coordinates(observed, shape),
                                   shape, references, ordered)
    return int(ids[scores.argmax()])


def completion_job(dataset, seed, budget, source_dir, policies):
    torch.set_num_threads(1)
    shape, ordered, observations, signal = load_case('completion', dataset, seed, source_dir)
    if budget + 1024 > prod(shape):
        raise ValueError('completion budget exceeds the available cells')
    split = np.random.default_rng(seed).choice(prod(shape), 1088, replace=False)
    start, test = split[:64], split[64:]
    test_coordinates = coordinates(test, shape)
    location = float(observations[start].mean())
    scale = max(float(observations[start].std()), 1e-10)
    denominator = max(float(np.linalg.norm(signal[test])), 1e-12)
    cfg = FitConfig(rank=3, steps=100, update_steps=7)
    result = {'dataset': dataset, 'seed': seed, 'shape': shape, 'initial': start.tolist(),
              'test': test.tolist(), 'runs': {}}
    for policy in policies:
        model = build_model(MODEL + '+sm1', shape, ordered, seed, cfg)
        history = np.empty(budget, dtype=int)
        history[:64] = start
        curve = []
        fit_cpu, acquisition_cpu = 0., 0.
        for n in range(64, budget + 1):
            observed = history[:n]
            before = process_time()
            model.fit(coordinates(observed, shape), (observations[observed] - location) / scale)
            fit_cpu += process_time() - before
            if (n - 64) % 8 == 0 or n == budget:
                prediction = location + scale * model.predict(test_coordinates)[0]
                error = np.linalg.norm(prediction - signal[test]) / denominator
                curve.append([n, float(error), fit_cpu, acquisition_cpu])
            if n == budget:
                break
            before = process_time()
            index = completion_choice(model, shape, ordered, observed, test, policy, seed * 1000 + n)
            acquisition_cpu += process_time() - before
            if index in observed or index in test:
                raise AssertionError('query overlapped previous observations or hidden test')
            history[n] = index
        result['runs'][policy] = {'history': history.tolist(), 'curve': curve}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('hpo', 'completion'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, default=Path('..'))
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(1410, 1422)))
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--budget', type=int)
    parser.add_argument('--confirm-hybrid', action='store_true')
    args = parser.parse_args()
    hpo = args.mode == 'hpo'
    allowed = tuple(HPO_DATASETS) if hpo else COMPLETION_DATASETS
    datasets = args.datasets or allowed
    budget = args.budget if args.budget is not None else (48 if hpo else 320)
    start = 24 if hpo else 64
    if (args.workers < 1 or budget <= start or min(args.seeds) < 0 or (hpo and args.confirm_hybrid)
            or not set(datasets) <= set(allowed)
            or any(len(set(group)) != len(group) for group in (datasets, args.seeds))):
        parser.error('invalid datasets, seeds, budget or worker count')
    worker = hpo_job if hpo else completion_job
    policies = HPO_POLICIES if hpo else HYBRID_POLICIES if args.confirm_hybrid else COMPLETION_POLICIES
    work = [(dataset, seed, budget, args.source_dir, policies)
            for dataset, seed in product(datasets, args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, *job): job for job in work}
        records = []
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            print(f"{record['dataset']} seed {record['seed']} complete", flush=True)
    records.sort(key=lambda t: (t['dataset'], t['seed']))
    settings = {'mode': args.mode, 'seeds': args.seeds, 'datasets': datasets, 'start': start,
                'budget': budget, 'policies': policies}
    if hpo:
        settings.update(grid={k: v.tolist() for k, v in HPO_GRID.items()},
                        random_prefix_cpu_per_query=TIME_BUDGET)
    write_json(args.output, {'settings': settings, 'runs': records})


if __name__ == '__main__':
    main()

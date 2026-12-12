"""Compare TT search with random candidates on fixed probabilistic TT models."""

import argparse
from math import prod
from pathlib import Path
from time import perf_counter

import numpy as np
import teneva
import torch

from run_completion_transfer import FAMILIES, SOURCES, coordinates, read_dataset, write_json
from run_current_discrete_bo import problem
from run_tensor_completion import build_model
from pttbo.tensor_completion import FitConfig


MODEL = 'vi+additive+post0.15+decouple'


def variance_cores(model):
    """Export exact latent variance as TT using the prefix covariance recurrence."""
    cores = []
    for axis, (mean, scale) in enumerate(zip(model.means, model.scales)):
        mean = mean.detach().numpy()
        variance = scale.detach().numpy() ** 2
        n, left, right = mean.shape
        mean_product = np.einsum('nab,ncd->nacbd', mean, mean).reshape(n, left**2, right**2)
        independent = np.zeros_like(mean_product)
        diagonal_left = np.arange(left) * (left + 1)
        diagonal_right = np.arange(right) * (right + 1)
        independent[:, diagonal_left[:, None], diagonal_right] = variance
        zero = np.zeros_like(mean_product)
        # Row state stores the outer product of the prefix mean and its covariance.
        upper = np.concatenate((mean_product, independent), axis=2)
        lower = np.concatenate((zero, mean_product + independent), axis=2)
        transfer = np.concatenate((upper, lower), axis=1)
        if axis == 0:
            transfer = transfer[:, :1, :]
        if axis == model.n_cores - 1:
            transfer = transfer[:, :, -1:]
        cores.append(transfer.transpose(1, 0, 2))
    return cores


def beam_candidates(cores, width):
    return np.concatenate([
        teneva.optima_tt_beam(cores, k=width, l2r=direction, ret_all=True)
        for direction in (True, False)
    ])


def sample_available(shape, observed, count, rng):
    """Uniformly sample eligible indices without listing the grid."""
    blocked = np.sort(observed)
    remaining = prod(shape) - len(blocked)
    compressed = rng.choice(remaining, size=min(count, remaining), replace=False)
    return compressed + np.searchsorted(blocked - np.arange(len(blocked)), compressed,
                                         side='right')


def has_nonzero_norm(cores):
    # A Kronecker product of two large TT cores can exceed available RAM.
    # With all other cores right-orthogonal, the first core has the full norm.
    if max(max(core.shape[0], core.shape[2]) for core in cores) > 16:
        return np.linalg.norm(teneva.orthogonalize(cores, 0)[0]) > 0
    return teneva.norm(cores) > 0


def propose(cores, shape, observed, width, rng, *, signed):
    """Use the authors' modulus search and filter the resulting shortlist."""
    if not has_nonzero_norm(cores):
        return sample_available(shape, observed, width, rng), 0, True
    points = beam_candidates(cores, width)
    if signed:
        # A second pass after shifting helps retrieve positive extrema of a signed TT.
        shift = float(np.min(teneva.get_many(cores, points)))
        shifted = teneva.sub(cores, shift)
        if has_nonzero_norm(shifted):
            points = np.concatenate((points, beam_candidates(shifted, width)))
    candidates = np.unique(np.ravel_multi_index(points.T, shape))
    eligible = candidates[~np.isin(candidates, observed)]
    excluded = len(candidates) - len(eligible)
    if not len(eligible):
        return sample_available(shape, observed, width, rng), excluded, True
    return eligible, excluded, False


def score_at(model, points, criterion):
    mean, variance = model.predict(points)
    if criterion == 'variance':
        return variance
    return mean + np.sqrt(np.maximum(variance, 0))


def approximate_ucb(model, shape, seed, rank, sweeps):
    info = {}
    cores = teneva.cross(lambda x: score_at(model, x, 'ucb'),
                         teneva.rand(shape, rank, seed=seed), info=info,
                         cache={}, dr_min=0, dr_max=0, nswp=sweeps)
    return cores, int(info['m'])


def select(model, shape, candidates, criterion, optimum):
    scores = score_at(model, coordinates(candidates, shape), criterion)
    position = int(scores.argmax())
    return {
        'index': int(candidates[position]),
        'score': float(scores[position]),
        'gap': max(0., optimum - float(scores[position])),
    }


def random_search(model, shape, observed, criterion, optimum, count, repeats, rng):
    draws = []
    for _ in range(repeats):
        start = perf_counter()
        candidates = sample_available(shape, observed, count, rng)
        chosen = select(model, shape, candidates, criterion, optimum)
        chosen['seconds'] = perf_counter() - start
        draws.append(chosen)
    return draws


def random_search_until(model, shape, observed, criterion, optimum, seconds, rng):
    """Spend approximately the stated wall time, stopping at a batch boundary."""
    start = perf_counter()
    pool = sample_available(shape, observed, prod(shape) - len(observed), rng)
    best = None
    evaluated = 0
    for i in range(0, len(pool), 4096):
        batch = pool[i:i + 4096]
        chosen = select(model, shape, batch, criterion, optimum)
        evaluated += len(batch)
        if best is None or chosen['score'] > best['score']:
            best = chosen
        if perf_counter() - start >= seconds:
            break
    best.update(seconds=perf_counter() - start, evaluations=evaluated)
    return best


def benchmark_snapshot(model, shape, observed, seed, args):
    before = perf_counter()
    available = np.setdiff1d(np.arange(prod(shape)), observed)
    exact_scores = {key: [] for key in ('variance', 'ucb')}
    for i in range(0, len(available), 4096):
        points = coordinates(available[i:i + 4096], shape)
        mean, var = model.predict(points)
        exact_scores['variance'].append(var)
        exact_scores['ucb'].append(mean + np.sqrt(np.maximum(var, 0)))
    exhaustive_seconds = perf_counter() - before
    exact_scores = {key: np.concatenate(parts) for key, parts in exact_scores.items()}
    snapshot = {'exhaustive_both_seconds': exhaustive_seconds, 'criteria': {}}
    for criterion, truth in exact_scores.items():
        optimum = float(truth.max())
        rng = np.random.default_rng(seed)
        before = perf_counter()
        if criterion == 'variance':
            cores = variance_cores(model.model)
            evaluations = 0
        else:
            cores, evaluations = approximate_ucb(
                model, shape, seed, args.cross_rank, args.cross_sweeps,
            )
        build_seconds = perf_counter() - before
        before = perf_counter()
        candidates, excluded, fallback = propose(
            cores, shape, observed, args.beam, rng, signed=criterion == 'ucb',
        )
        chosen = select(model, shape, candidates, criterion, optimum)
        search_seconds = perf_counter() - before

        # Evaluate the approximation after search. The reference plays no role in proposals.
        probe = rng.choice(available, size=min(512, len(available)), replace=False)
        probe = np.unique(np.r_[probe, available[truth.argmax()], candidates])
        represented = teneva.get_many(cores, coordinates(probe, shape))
        target = truth[np.searchsorted(available, probe)]
        error = represented - target
        if criterion == 'variance':
            np.testing.assert_allclose(represented, target, atol=1e-11, rtol=1e-9)
        chosen.update({
            'build_seconds': build_seconds, 'search_seconds': search_seconds,
            'seconds': build_seconds + search_seconds, 'rank': int(max(teneva.ranks(cores))),
            'build_evaluations': evaluations, 'rerank_evaluations': len(candidates),
            'excluded_candidates': excluded, 'fallback': fallback,
            'probe_rmse': float(np.sqrt(np.mean(error**2))),
            'error_at_optimum': float(error[np.searchsorted(probe, available[truth.argmax()])]),
        })
        snapshot['criteria'][criterion] = {
            'optimum': optimum, 'optimum_index': int(available[truth.argmax()]), 'tt': chosen,
            'random': random_search(model, shape, observed, criterion, optimum,
                                    args.random_candidates, args.repeats, rng),
        }
        if criterion == 'ucb':
            matched = evaluations + len(candidates)
            snapshot['criteria'][criterion]['random_matched_calls'] = random_search(
                model, shape, observed, criterion, optimum, matched, args.repeats, rng,
            )
            snapshot['criteria'][criterion]['random_matched_time'] = [
                random_search_until(model, shape, observed, criterion, optimum, chosen['seconds'], rng)
                for _ in range(3)
            ]
    return snapshot


def load_case(dataset, seed, source_dir):
    if dataset.startswith('qubo'):
        points, targets, _, shape = problem(dataset, None)
        assert np.array_equal(points, coordinates(np.arange(len(points)), shape))
        return -targets.reshape(shape), ()
    values, _, ordered = read_dataset(dataset, source_dir, seed)
    return values, ordered


def run_case(dataset, seed, args):
    values, ordered = load_case(dataset, seed, args.source_dir)
    shape = values.shape
    count = prod(shape)
    if args.budgets[-1] >= count:
        raise ValueError(f'budget exceeds available grid size for {dataset}')
    observed = np.random.default_rng(seed).choice(count, args.budgets[-1], replace=False)
    targets = values.reshape(-1)[observed]
    initial = targets[:args.budgets[0]]
    targets = (targets - initial.mean()) / max(initial.std(), 1e-10)
    config = FitConfig(rank=args.rank, steps=100, update_steps=35)
    method = MODEL + ('+sm1' if ordered else '')
    model = build_model(method, shape, ordered, seed, config)
    for budget in args.budgets:
        model.fit(coordinates(observed[:budget], shape), targets[:budget])
        record = benchmark_snapshot(model, shape, observed[:budget], seed + budget, args)
        record.update(dataset=dataset, seed=seed, budget=budget, shape=shape,
                      available=count - budget, observed=observed[:budget].tolist())
        yield record


def summarize(records, args):
    summary = {}
    for dataset in args.datasets:
        group = [record for record in records if record['dataset'] == dataset]
        summary[dataset] = {}
        for criterion in ('ucb', 'variance'):
            rows = [r['criteria'][criterion] for r in group]
            summary[dataset][criterion] = {
                'snapshots': len(rows),
                'tt_wins_vs_random_median': int(sum(
                    r['tt']['gap'] + 1e-12 < np.median([d['gap'] for d in r['random']]) for r in rows
                )),
                'tt_fallbacks': sum(r['tt']['fallback'] for r in rows),
                'tt_gap': float(np.median([r['tt']['gap'] for r in rows])),
                'tt_near_exact': sum(r['tt']['gap'] <= 1e-3 for r in rows),
                'tt_ms': 1000 * float(np.median([r['tt']['seconds'] for r in rows])),
                'tt_build_ms': 1000 * float(np.median([r['tt']['build_seconds'] for r in rows])),
                'tt_rank': float(np.median([r['tt']['rank'] for r in rows])),
                'tt_build_evaluations': float(np.median([r['tt']['build_evaluations'] for r in rows])),
            }
            for name in ('random', 'random_matched_calls', 'random_matched_time'):
                if name in rows[0]:
                    for field, label, conversion in (('gap', 'gap', 1), ('seconds', 'ms', 1000)):
                        summary[dataset][criterion][f'{name}_{label}'] = conversion * float(
                            np.median([np.median([d[field] for d in r[name]]) for r in rows])
                        )
                    summary[dataset][criterion][f'{name}_near_exact'] = int(sum(
                        np.median([d['gap'] for d in r[name]]) <= 1e-3 for r in rows
                    ))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=[*FAMILIES, *SOURCES, 'qubo-0'],
                        default=['smooth-tt', 'peaks', 'qubo-0', 'swnir-spectra'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[840, 841, 842, 843])
    parser.add_argument('--budgets', type=int, nargs='+', default=[32, 128])
    parser.add_argument('--source-dir', type=Path, default=Path('..'))
    parser.add_argument('--output', type=Path, required=True)
    for name, value in (('rank', 3), ('beam', 32), ('cross-rank', 4), ('cross-sweeps', 4),
                        ('random-candidates', 128), ('repeats', 8)):
        parser.add_argument(f'--{name}', type=int, default=value)
    args = parser.parse_args()
    if args.budgets != sorted(set(args.budgets)) or args.budgets[0] < 2:
        parser.error('budgets must be increasing from at least 2')
    if min(args.rank, args.cross_rank) < 2 or min(args.beam, args.cross_sweeps, args.repeats,
                                                  args.random_candidates) < 1:
        parser.error('ranks must be at least 2 and search settings must be positive')
    torch.set_num_threads(1)
    records = []
    for dataset in args.datasets:
        for seed in args.seeds:
            records.extend(run_case(dataset, seed, args))
        print(f'{dataset}: {len(records)} fitted snapshots evaluated', flush=True)
    settings = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    settings.update(numpy=np.__version__, torch=torch.__version__, teneva=teneva.__version__)
    write_json(args.output, {'settings': settings, 'summary': summarize(records, args), 'runs': records})


if __name__ == '__main__':
    main()

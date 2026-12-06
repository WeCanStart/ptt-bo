"""Paired Pendulum symmetry, decision, and beta experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import gymnasium as gym
import numpy as np
from scipy.stats import qmc, t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pttbo.bo import TrustRegion, ei_min, refine
from pttbo.functions import get_problem
from pttbo.gp import ARDGP
from pttbo.infer import PTTRegressor
from pttbo.tt import FourierBasis

N_INIT, BUDGET, N_CANDIDATES = 8, 40, 2000
REFLECT = np.array([True, False, False, False, True, True])
REORDER = np.array([5, 2, 0, 4, 1, 3])
STUDIES = {
    'symmetry': (6100, 30, ('tt', 'tt_fold', 'gp', 'gp_fold')),
    'decisions': (6100, 20, ('tt', 'tt_permuted', 'tt_zero', 'gp')),
    'beta_pendulum': (6200, 20, ('tt', 'tt_evidence')),
    'beta_levy': (6300, 8, ('tt', 'tt_evidence')),
}


def fold(X):
    """Map each reflection orbit into the unit cube with its first coordinate rescaled."""
    Y = X.copy()
    reflected = Y[:, 0] < .5
    boundary = Y[:, 0] == .5
    reflected |= boundary & ((Y[:, 4] < .5) | ((Y[:, 4] == .5) & (Y[:, 5] < .5)))
    Y[np.ix_(reflected, REFLECT)] = 1 - Y[np.ix_(reflected, REFLECT)]
    Y[:, 0] = 2 * Y[:, 0] - 1
    return Y


def unfold(X):
    Y = X.copy()
    Y[:, 0] = .5 + .5 * Y[:, 0]
    return Y


class BalancedPendulum:
    d = 6

    def __init__(self, split):
        rng = np.random.default_rng([655381, split])
        states = rng.uniform([-np.pi, -1.], [np.pi, 1.], size=(15, 2))
        self.train = np.vstack((states[:3], -states[:3]))
        self.test = np.vstack((states[3:], -states[3:]))

    def score(self, X, test=False):
        # Match Gymnasium's state update, clipping, float32 observations and actions.
        # Vectorizing across controllers and states changes no episode budget.
        states = self.test if test else self.train
        theta, velocity = np.broadcast_to(states.T[:, None, :], (2, len(X), len(states))).copy()
        w = 4 * (X - .5)
        total = np.zeros_like(theta)
        for _ in range(200):
            c, s, v = (a.astype(np.float32) for a in
                       (np.cos(theta), np.sin(theta), velocity))
            features = np.stack((c, s, v / 8, c * v / 8, s * v / 8, np.ones_like(v)), axis=-1)
            action = (2 * np.tanh(np.einsum('ij,ikj->ik', w, features))).astype(np.float32)
            angle = (theta + np.pi) % (2 * np.pi) - np.pi
            reward = -(angle ** 2 + .1 * velocity ** 2 + .001 * action ** 2)
            total += reward
            velocity = np.clip(velocity + (15 * np.sin(theta) + 3 * action) * .05, -8, 8)
            theta += velocity * .05
        return -total.mean(axis=1)


def check_simulator():
    problem = BalancedPendulum(6099)
    X = np.random.default_rng(411).uniform(size=(10, 6))
    mirrors = X.copy()
    mirrors[:, REFLECT] = 1 - X[:, REFLECT]
    np.testing.assert_allclose(fold(X), fold(mirrors), atol=1e-14)
    np.testing.assert_allclose(problem.score(X), problem.score(mirrors), atol=5e-8, rtol=0)
    np.testing.assert_allclose(problem.score(X, test=True), problem.score(mirrors, test=True),
                               atol=5e-8, rtol=0)
    # Check every training episode of these controllers against the installed simulator.
    expected = []
    with gym.make('Pendulum-v1') as env:
        for row in X:
            scores = []
            for state in problem.train:
                env.reset(seed=0)
                env.unwrapped.state = state.copy()
                obs = env.unwrapped._get_obs()
                total = 0.
                for _ in range(200):
                    c, s, v = obs
                    features = np.array([c, s, v / 8, c * v / 8, s * v / 8, 1.])
                    action = np.array([2 * np.tanh((4 * (row - .5)) @ features)], dtype=np.float32)
                    obs, reward, _, _, _ = env.step(action)
                    total -= reward
                scores.append(total)
            expected.append(np.mean(scores))
    np.testing.assert_allclose(problem.score(X), expected, atol=5e-7, rtol=0)


def local_box(history, y, length):
    center = history[np.argmin(y)]
    scale = length
    while True:
        lo, hi = np.clip(center - scale, 0, 1), np.clip(center + scale, 0, 1)
        inside = np.all((history >= lo) & (history <= hi), axis=1)
        if inside.sum() >= min(20, len(y)) or scale >= 1:
            break
        scale *= 1.25
    return center, lo, hi, inside


def beta_from_linearized_evidence(pilot):
    """Score beta on a common linearization, integrating the Gaussian weight prior."""
    weights = pilot.ptt.means
    blocks, mean = pilot._jacobians(weights, pilot._Phis)
    J = np.concatenate(blocks, axis=1)
    A = J * np.sqrt(np.concatenate(pilot.v0) / pilot.alpha)
    residual = pilot._z - mean + J @ (pilot._pack(weights) - pilot._pack(pilot.W0))
    eig, Q = np.linalg.eigh(A @ A.T)
    projections = (Q.T @ residual) ** 2
    grid = np.asarray(pilot.beta_grid)
    diagonal = np.maximum(eig, 0.)[:, None] + 1. / grid
    loss = np.sum(np.log(diagonal) + projections[:, None] / diagonal, axis=0)
    return float(grid[np.argmin(loss)])


def fit(method, X, y, seed, old, step):
    reselect = old is None or step % 15 == 0
    if method.startswith('gp'):
        model = ARDGP(seed=seed, n_restarts=1)
        if old is not None:
            model.p = old.p
        return model.fit(X, y)
    options = dict(rank=4, prior='zero' if method == 'tt_zero' else 'anova',
                   seed=seed, maxiter=1500 if old is None else 250)
    bases = [FourierBasis(5, .25) for _ in range(X.shape[1])]
    if method == 'tt_evidence':
        beta = 100. if old is None else old.beta
        if reselect and len(y) >= 12:
            pilot = PTTRegressor(bases, method='map', beta=beta, **options)
            pilot.fit(X, y, warm=old)
            beta = beta_from_linearized_evidence(pilot)
        options['beta'] = beta
    model = PTTRegressor(bases, method='lafull', lafull_solver='dual', **options)
    return model.fit(X, y, warm=old, reselect_beta=reselect)


def optimize(method, split, levy):
    problem = get_problem('levy', 10) if levy else BalancedPendulum(split)
    objective = problem if levy else problem.score
    seed = 411000 + split
    raw = qmc.Sobol(problem.d, scramble=True, seed=seed).random_base2(3)
    folding = method.endswith('_fold')
    X = fold(raw) if folding else raw
    mapped = unfold if folding else np.asarray
    t_initial = perf_counter()
    # Use the exact same initial physical measurements, valid for both representatives.
    y = objective(raw)
    initial_time = perf_counter() - t_initial
    region, model = TrustRegion(problem.d), None
    rng = np.random.default_rng(seed)
    timings, betas, regions = [], [], []
    for step in range(BUDGET - N_INIT):
        start = perf_counter()
        center, lo, hi, inside = local_box(X, y, region.L)
        local = lambda Z: (Z - lo) / (hi - lo)
        model = fit(method, local(X[inside]), y[inside], seed, model, step)
        acquired = perf_counter()
        a, b = np.clip(center - region.L / 2, 0, 1), np.clip(center + region.L / 2, 0, 1)
        candidates = rng.uniform(a, b, size=(N_CANDIDATES, problem.d))
        acquisition = lambda Z: -ei_min(*model.predict(local(Z)), y.min())
        x, _ = refine(acquisition, candidates, acquisition(candidates), rng,
                      n_each=60, lb=a, ub=b, scale=region.L)
        chosen = perf_counter()
        value = float(objective(mapped(x[None]))[0])
        evaluated = perf_counter()
        timings.append([acquired - start, chosen - acquired, evaluated - chosen])
        betas.append(getattr(model, 'beta', None))
        regions.append(region.L)
        region.update(value, y.min())
        X = np.vstack((X, x))
        y = np.append(y, value)
    original = mapped(X)
    test = float(y.min()) if levy else float(problem.score(original[np.argmin(y)][None], test=True)[0])
    return dict(X=original.tolist(), y=y.tolist(), test=test, beta=betas, L=regions,
                design=raw.tolist(), phase_seconds=timings, initial_seconds=initial_time)


def replay(split, original):
    problem = BalancedPendulum(split)
    X, y = np.array(original['X'])[:20], np.array(original['y'])[:20]
    center, lo, hi, inside = local_box(X, y, original['L'][20 - N_INIT])
    length = original['L'][20 - N_INIT]
    a, b = np.clip(center - length / 2, 0, 1), np.clip(center + length / 2, 0, 1)
    sample = qmc.Sobol(problem.d, scramble=True, seed=577000 + split).random_base2(7)
    candidates = a + (b - a) * sample
    truth = problem.score(candidates)
    predictions = {}
    for method in STUDIES['decisions'][2]:
        # Replay the same history for every fit, including the box rescaling and warm starts.
        old = None
        order = REORDER if method == 'tt_permuted' else np.arange(problem.d)
        for i in range(N_INIT, len(X) + 1):
            _, p, q, train = local_box(X[:i], y[:i], original['L'][i - N_INIT])
            old = fit(method, ((X[:i][train] - p) / (q - p))[:, order],
                      y[:i][train], 411000 + split, old, i - N_INIT)
        mu, sd = old.predict(((candidates - lo) / (hi - lo))[:, order])
        idx = int(np.argmax(ei_min(mu, sd, y.min())))
        predictions[method] = dict(mu=mu.tolist(), sd=sd.tolist(), picked=idx, actual=float(truth[idx]))
    return dict(X=candidates.tolist(), truth=truth.tolist(), incumbent=float(y.min()), methods=predictions)


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def run_unit(job):
    study, split, folder, upstream = job
    result = folder / f'{split}.json'
    if result.exists():
        return
    methods = STUDIES[study][2]
    if study == 'decisions':
        data = replay(split, json.loads((upstream / f'{split}.json').read_text())['tt'])
    else:
        order = np.random.default_rng(579000 + split).permutation(methods)
        data = {method: optimize(method, split, levy=study == 'beta_levy') for method in order}
        designs = [v['design'] for v in data.values()]
        initial = [v['y'][:N_INIT] for v in data.values()]
        assert all(x == designs[0] for x in designs) and all(y == initial[0] for y in initial)
    atomic_json(result, data)


def stats(deltas):
    D = np.asarray(deltas)
    mean, sem = D.mean(), D.std(ddof=1) / np.sqrt(len(D))
    radius = t.ppf(.975, len(D) - 1) * sem
    return dict(mean=float(mean), ci95=[float(mean - radius), float(mean + radius)],
                negative=int((D < 0).sum()), n=len(D))


def summarize(study, rows):
    methods = STUDIES[study][2]
    if study == 'decisions':
        return dict(oracle_improves=sum(min(r['truth']) < r['incumbent'] for r in rows),
                    results={m: dict(actual_mean=float(np.mean([r['methods'][m]['actual'] for r in rows])),
                              improvements=sum(r['methods'][m]['actual'] < r['incumbent'] for r in rows),
                              regret_to_pool_oracle=stats([r['methods'][m]['actual'] - min(r['truth']) for r in rows]),
                              versus_tt=stats([r['methods'][m]['actual'] - r['methods']['tt']['actual'] for r in rows]))
                             for m in methods})
    Y = {m: np.asarray([r[m]['test'] for r in rows]) for m in methods}
    phases = {m: np.asarray([np.sum(r[m]['phase_seconds'], axis=0) for r in rows]) for m in methods}
    summary = dict(test_mean={m: float(Y[m].mean()) for m in methods},
                   test_median={m: float(np.median(Y[m])) for m in methods},
                   median_phase_seconds={m: np.median(p, axis=0).tolist() for m, p in phases.items()})
    if study == 'symmetry':
        summary.update(fold_tt=stats(Y['tt_fold'] - Y['tt']), fold_gp=stats(Y['gp_fold'] - Y['gp']),
                       interaction=stats((Y['tt_fold'] - Y['tt']) - (Y['gp_fold'] - Y['gp'])),
                       tt_minus_gp=stats(Y['tt'] - Y['gp']), folded_tt_minus_gp=stats(Y['tt_fold'] - Y['gp_fold']))
    else:
        summary.update(evidence_minus_cv=stats(Y['tt_evidence'] - Y['tt']),
                       median_total_step_ratio=float(np.median(phases['tt_evidence'].sum(1) / phases['tt'].sum(1))),
                       matching_beta_choices=sum(np.array_equal(r['tt']['beta'], r['tt_evidence']['beta']) for r in rows))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=(*STUDIES, 'check'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    check_simulator()
    if args.study == 'check':
        print('Gymnasium and reflection checks passed')
        return
    if not args.output or args.workers < 1 or (args.study == 'decisions' and not args.upstream):
        parser.error('specify --output and, for decisions, --upstream')
    start, count, methods = STUDIES[args.study]
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    splits = list(range(start, start + count))
    files = ('experiments/run_pendulum_structure.py', 'pttbo/bo.py', 'pttbo/tt.py',
             'pttbo/infer.py', 'pttbo/gp.py', 'pttbo/functions.py')
    manifest = dict(study=args.study, splits=splits, methods=list(methods), workers=args.workers,
                    n_init=N_INIT, budget=BUDGET, n_candidates=N_CANDIDATES,
                    versions={p: importlib.metadata.version(p) for p in ('gymnasium', 'numpy', 'scipy', 'scikit-learn')},
                    hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    if args.upstream:
        manifest['upstream_hashes'] = {str(s): hashlib.sha256((args.upstream / f'{s}.json').read_bytes()).hexdigest()
                                       for s in splits}
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error('manifest changed, use a fresh output directory')
    atomic_json(manifest_path, manifest)
    jobs = [(args.study, split, folder, args.upstream) for split in splits]
    if args.workers == 1:
        for job in jobs:
            run_unit(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(run_unit, jobs))
    rows = [json.loads((folder / f'{split}.json').read_text()) for split in splits]
    summary = summarize(args.study, rows)
    atomic_json(folder / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

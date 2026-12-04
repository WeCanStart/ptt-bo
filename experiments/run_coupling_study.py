"""Vary coupling and TT variable order in a matched local BO loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path

from run_pendulum_structure import (
    ROOT, FourierBasis, PTTRegressor, TrustRegion, atomic_json, ei_min, local_box, np, qmc, refine, stats,
)
from pttbo.gp import ARDGP, AdditiveGP

METHODS = ('tt_ordered', 'tt_blocked', 'gp_ard', 'gp_additive', 'sobol')
CONDITIONS = {'additive': ('none', 0.), 'pairs_weak': ('pairs', .25), 'pairs_strong': ('pairs', 2.),
              'chain_weak': ('chain', .25), 'chain_strong': ('chain', 2.)}
N_INIT, BUDGET, N_CANDIDATES = 8, 40, 512
SPLITS = tuple(range(7100, 7116))


class CoupledLoss:
    d = 10

    def __init__(self, split, edges, strength):
        rng = np.random.default_rng([219193, split])
        self.optimum = rng.uniform(.15, .85, self.d)
        self.scale = rng.uniform(.7, 1.3, self.d)
        self.strength = strength
        if edges == 'pairs':
            self.a, self.b = np.arange(0, 10, 2), np.arange(1, 10, 2)
        elif edges == 'chain':
            self.a, self.b = np.arange(9), np.arange(1, 10)
        else:
            self.a = self.b = np.empty(0, dtype=int)

    def __call__(self, X):
        z = X - self.optimum
        u = self.scale * (z + .25 * np.sin(2 * np.pi * z) / (2 * np.pi))
        interaction = u[:, self.a] - u[:, self.b]
        return (np.sum(u ** 2, axis=1) + self.strength * np.sum(interaction ** 2, axis=1)) / self.d

    def ranks(self, order):
        adjacency = np.zeros((self.d, self.d))
        adjacency[self.a, self.b] = adjacency[self.b, self.a] = self.strength
        return [2 + int(np.linalg.matrix_rank(adjacency[np.ix_(order[:i], order[i:])]))
                for i in range(1, self.d)]


def search(objective, design, seed, method, order=None):
    """Same local data, candidate generator and EI for every surrogate family."""
    d = design.shape[1]
    if method == 'sobol':
        return dict(X=design.tolist(), y=objective(design).tolist())
    if order is None:
        order = np.arange(d)
    X, y = design[:N_INIT].copy(), objective(design[:N_INIT])
    region, model = TrustRegion(d), None
    rng = np.random.default_rng(seed)
    while len(y) < len(design):
        center, lo, hi, inside = local_box(X, y, region.L)
        loc = lambda Z: ((Z - lo) / (hi - lo))[:, order]
        if method.startswith('tt_'):
            model = PTTRegressor([FourierBasis(5, .25) for _ in range(d)], rank=4,
                                 method='lafull', lafull_solver='dual', prior='anova',
                                 beta=100., seed=seed, maxiter=500 if model is None else 150
                                 ).fit(loc(X[inside]), y[inside], warm=model)
        else:
            new = (AdditiveGP if method == 'gp_additive' else ARDGP)(seed=seed, n_restarts=1)
            if model is not None and method == 'gp_additive':
                new.p_warm = model.p_best
            elif model is not None:
                new.p = model.p
            model = new.fit(loc(X[inside]), y[inside])
        low = np.clip(center - region.L / 2, 0, 1)
        high = np.clip(center + region.L / 2, 0, 1)
        C = rng.uniform(low, high, size=(N_CANDIDATES, d))
        incumbent = y.min()
        acquisition = lambda Z: -ei_min(*model.predict(loc(Z)), incumbent)
        point, _ = refine(acquisition, C, acquisition(C), rng, n_each=24, lb=low, ub=high,
                          scale=region.L)
        if np.min(np.sum((X - point) ** 2, axis=1)) < 1e-14:
            point = np.clip(point + 1e-3 * rng.standard_normal(d), 0., 1.)
        loss = float(objective(point[None, :])[0])
        region.update(loss, incumbent)
        X = np.vstack((X, point))
        y = np.append(y, loss)
    return dict(X=X.tolist(), y=y.tolist())


def unit(job):
    name, split, folder = job
    path = folder / f'{name}_{split}.json'
    if path.exists():
        return
    f = CoupledLoss(split, *CONDITIONS[name])
    natural = np.arange(f.d)
    blocked = np.r_[natural[::2], natural[1::2]]
    seed = 355000 + split
    design = qmc.Sobol(f.d, scramble=True, seed=seed).random_base2(6)[:BUDGET]
    assert f(f.optimum[None, :])[0] == 0.
    results = {m: search(f, design, seed, m, blocked if m == 'tt_blocked' else natural) for m in METHODS}
    for r in results.values():
        np.testing.assert_array_equal(r['X'][:N_INIT], design[:N_INIT])
        np.testing.assert_allclose(f(np.array(r['X'])), r['y'], atol=1e-14, rtol=0.)
    atomic_json(path, dict(results=results, nominal_ranks={'ordered': f.ranks(natural), 'blocked': f.ranks(blocked)},
                           optimum=f.optimum.tolist(), scale=f.scale.tolist()))


def summarize(folder):
    summaries = {}
    effects = {}
    for name in CONDITIONS:
        rows = [json.loads((folder / f'{name}_{s}.json').read_text()) for s in SPLITS]
        Y = {m: np.asarray([min(r['results'][m]['y']) for r in rows]) for m in METHODS}
        L = {m: np.log10(np.maximum(y, 1e-14)) for m, y in Y.items()}
        effects[name] = L['tt_blocked'] - L['tt_ordered']
        summaries[name] = dict(
            ranks=rows[0]['nominal_ranks'],
            median_regret={m: float(np.median(y)) for m, y in Y.items()},
            blocked_minus_ordered=stats(effects[name]),
            ordered_vs_gp_ard=stats(L['tt_ordered'] - L['gp_ard']),
            ordered_vs_gp_additive=stats(L['tt_ordered'] - L['gp_additive']),
            ordered_vs_sobol=stats(L['tt_ordered'] - L['sobol']),
        )
    contrasts = {}
    for graph in ('pairs', 'chain'):
        e = effects[f'{graph}_strong']
        for comparison in (f'{graph}_weak', 'additive'):
            contrasts[f'{graph}_strong_minus_{comparison}'] = stats(e - effects[comparison])
    return dict(conditions=summaries, differences_of_order_effect=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    files = ('experiments/run_coupling_study.py', 'experiments/run_pendulum_structure.py',
             'pttbo/bo.py', 'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/gp.py')
    manifest = dict(splits=list(SPLITS), conditions={k: list(v) for k, v in CONDITIONS.items()},
                    methods=list(METHODS), n_init=N_INIT, budget=BUDGET, n_candidates=N_CANDIDATES,
                    versions={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'scikit-learn')},
                    hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    path = folder / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error('manifest changed, use a fresh output directory')
    atomic_json(path, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(unit, [(n, s, folder) for n in CONDITIONS for s in SPLITS]))
    summary = summarize(folder)
    atomic_json(folder / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

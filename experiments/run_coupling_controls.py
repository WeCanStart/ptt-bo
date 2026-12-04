"""Post-study controls with quadratic surrogates and greedy TT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

from run_coupling_study import (
    BUDGET, CONDITIONS, N_CANDIDATES, N_INIT, ROOT, SPLITS, CoupledLoss, FourierBasis,
    PTTRegressor, TrustRegion, atomic_json, local_box, np, refine, stats,
)

METHODS = ('tt_mean', 'quadratic_diagonal', 'quadratic_full', 'quadratic_graph')


class Quadratic:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def features(self, X):
        t = 2*X - 1
        return np.column_stack((np.ones(len(t)), t, t**2, t[:, self.a] * t[:, self.b]))

    def fit(self, X, y):
        Q = self.features(X)
        p = np.r_[0., np.full(2*X.shape[1], 1e-3), np.full(len(self.a), .03)]
        self.w = np.linalg.solve(Q.T @ Q + np.diag(p), Q.T @ y)
        return self

    def predict(self, X):
        return self.features(X) @ self.w


def optimize(method, objective, design, seed):
    d = objective.d
    X, y = design.copy(), objective(design)
    region, model = TrustRegion(d), None
    rng = np.random.default_rng(seed)
    for step in range(BUDGET - N_INIT):
        c, lo, hi, inside = local_box(X, y, region.L)
        loc = lambda Z: (Z - lo) / (hi - lo)
        if method == 'tt_mean':
            model = PTTRegressor([FourierBasis(5, .25) for _ in range(d)], rank=4,
                                 method='map', prior='anova', beta=100., seed=seed,
                                 maxiter=500 if model is None else 150).fit(loc(X[inside]), y[inside], warm=model)
            acquisition = lambda Z: model.predict(loc(Z))[0]
        else:
            if method == 'quadratic_diagonal':
                a = b = np.empty(0, dtype=int)
            elif method == 'quadratic_full':
                a, b = np.triu_indices(d, k=1)
            else:
                a, b = objective.a, objective.b
            model = Quadratic(a, b).fit(loc(X[inside]), y[inside])
            acquisition = lambda Z: model.predict(loc(Z))
        low = np.clip(c-region.L/2, 0., 1.)
        high = np.clip(c+region.L/2, 0., 1.)
        cand = rng.uniform(low, high, size=(N_CANDIDATES, d))
        x, _ = refine(acquisition, cand, acquisition(cand), rng, n_each=24, lb=low, ub=high, scale=region.L)
        if np.min(np.sum((X-x)**2, axis=1)) < 1e-14:
            x = np.clip(x + .001*rng.standard_normal(d), 0., 1.)
        value = float(objective(x[None, :])[0])
        region.update(value, y.min())
        X = np.vstack((X, x))
        y = np.append(y, value)
    np.testing.assert_allclose(y, objective(X), rtol=0., atol=1e-14)
    return dict(X=X.tolist(), y=y.tolist())


def unit(job):
    name, split, source, output = job
    path = output / f'{name}_{split}.json'
    if path.exists():
        return
    old = json.loads((source / path.name).read_text())
    design = np.array(old['results']['sobol']['X'])[:N_INIT]
    target = CoupledLoss(split, *CONDITIONS[name])
    results = {m: optimize(m, target, design, 355000+split) for m in METHODS}
    atomic_json(path, dict(results=results))


def summarize(source, output):
    result = {}
    for name in CONDITIONS:
        rows = [json.loads((output / f'{name}_{i}.json').read_text()) for i in SPLITS]
        old = [json.loads((source / f'{name}_{i}.json').read_text()) for i in SPLITS]
        reference = np.array([min(r['results']['tt_ordered']['y']) for r in old])
        result[name] = {}
        for m in METHODS:
            found = np.array([min(r['results'][m]['y']) for r in rows])
            delta = np.log10(np.maximum(found, 1e-14)) - np.log10(np.maximum(reference, 1e-14))
            result[name][m] = dict(median=float(np.median(found)), versus_ordered=stats(delta))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = ('experiments/run_coupling_controls.py', 'experiments/run_coupling_study.py', 'pttbo/infer.py')
    manifest = dict(splits=list(SPLITS), methods=list(METHODS),
                    hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                    source_hashes={f'{name}_{s}.json': hashlib.sha256((args.source / f'{name}_{s}.json').read_bytes()).hexdigest()
                                   for name in CONDITIONS for s in SPLITS})
    path = args.output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error('manifest changed, use a fresh output directory')
    atomic_json(path, manifest)
    with ProcessPoolExecutor(max_workers=8) as executor:
        list(executor.map(unit, [(n, s, args.source, args.output) for n in CONDITIONS for s in SPLITS]))
    summary = summarize(args.source, args.output)
    atomic_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))

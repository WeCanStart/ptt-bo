"""Compare TT tangent-space uncertainty with the existing parameter-space Laplace."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from run_pendulum_structure import (
    BUDGET, N_CANDIDATES, N_INIT, ROOT, BalancedPendulum, FourierBasis,
    PTTRegressor, TrustRegion, atomic_json, check_simulator, ei_min, fit, get_problem,
    local_box, np, qmc, refine, stats,
)
from pttbo.tangent import TangentPosterior, WeightedTangent

REPLAY_ARCHIVE = ROOT / 'results' / 'pendulum_episodes' / 'runs.zip'
HISTORY_ARCHIVE = ROOT / 'results' / 'pendulum_structure' / 'runs.zip'
STUDIES = {
    'replay': (range(6100, 6130), ('full', 'tangent', 'mean', 'gp')),
    'pendulum': (range(6400, 6424), ('full', 'tangent', 'mean')),
    'levy': (range(6500, 6512), ('full', 'tangent')),
}


def verify_projector():
    """Compare with a direct SVD in a small ambient tensor coefficient space."""
    rng = np.random.default_rng(74417)
    bases = [FourierBasis(1, .25) for _ in range(3)]
    model = PTTRegressor(bases, method='map', rank=2)
    weights = [rng.normal(size=s) for s in model.shapes]
    geom = WeightedTangent(weights, bases)
    ix = np.indices((3, 3, 3)).reshape(3, -1)
    e = [np.eye(3)[i] for i in ix]
    phi = [p / np.sqrt(b.lam) for p, b in zip(e, bases)]
    F = geom.features(phi)
    np.testing.assert_allclose(F.T @ F, np.eye(F.shape[1]), atol=1e-12)
    W = [v / np.sqrt(b.lam)[None, :, None] for v, b in zip(weights, bases)]
    blocks, _ = model._jacobians(W, e)
    U, s, _ = np.linalg.svd(np.concatenate(blocks, axis=1), full_matrices=False)
    U = U[:, s > s[0] * 1e-12]
    np.testing.assert_allclose(F @ F.T, U @ U.T, atol=1e-12)


def reparametrize(model, G):
    transformed = copy(model)
    transformed.ptt = model.ptt.copy()
    cores = transformed.ptt.means
    cores[2] = np.einsum('ajb,bc->ajc', cores[2], G)
    cores[3] = np.einsum('ab,bjc->ajc', np.linalg.inv(G), cores[3])
    return transformed


def replay(split):
    with ZipFile(HISTORY_ARCHIVE) as archive:
        history = json.loads(archive.read(f'symmetry/{split}.json'))['tt']
    with ZipFile(REPLAY_ARCHIVE) as archive:
        pool = json.loads(archive.read(f'{split}.json'))
    X, y = np.array(history['X'])[:20], np.array(history['y'])[:20]
    assert np.array_equal(X, pool['train_X'])
    old, gp = None, None
    for i in range(N_INIT, len(X) + 1):
        _, lo, hi, inside = local_box(X[:i], y[:i], history['L'][i - N_INIT])
        loc = lambda Z: (Z - lo) / (hi - lo)
        old = fit('tt', loc(X[:i][inside]), y[:i][inside], 411000 + split, old, i - N_INIT)
        gp = fit('gp', loc(X[:i][inside]), y[:i][inside], 411000 + split, gp, i - N_INIT)
    candidates = loc(np.array(pool['candidates']))
    mu, sd = old.predict(candidates)
    tangent = TangentPosterior(old)
    t_mu, t_sd = tangent.predict(candidates)
    np.testing.assert_allclose(t_mu, mu, rtol=0., atol=1e-10)
    best = y.min()
    idx = int(np.argmax(ei_min(t_mu, t_sd, best)))
    changes = []
    rng = np.random.default_rng(946217 + split)
    for G in (np.diag([.5, .8, 1.25, 2.]),
              np.linalg.qr(rng.normal(size=(4, 4)))[0] @ np.diag([.5, .8, 1.25, 2.])):
        transformed = reparametrize(old, G)
        su, ss = TangentPosterior(transformed).predict(candidates)
        np.testing.assert_allclose(su, t_mu, rtol=0., atol=1e-9)
        np.testing.assert_allclose(ss, t_sd, rtol=1e-9, atol=1e-9)
        assert np.argmax(ei_min(su, ss, best)) == idx
        # Compare with reapplying the original numerical core prior in the new coordinates.
        Js, _ = transformed._jacobians(transformed.ptt.means, transformed._Phis)
        Jt, _ = transformed._jacobians(transformed.ptt.means, transformed._phis(candidates))
        prior = transformed.alpha / np.concatenate(transformed.v0)
        J = np.concatenate(Js, axis=1)
        jitter = 1e-12 * (transformed.beta * np.sum(J ** 2) + prior.sum()) / J.shape[1]
        D = 1. / (prior + jitter)
        A = np.sqrt(transformed.beta * D) * J
        Q = np.sqrt(D)[:, None] * np.concatenate(Jt, axis=1).T
        U = np.linalg.solve(np.eye(len(A)) + A @ A.T, A @ Q)
        raw_sd = np.sqrt(np.sum((Q - A.T @ U) ** 2, axis=0) + np.sum(U ** 2, axis=0)) * old.ys
        changes.append(dict(tangent_max_sd_delta=float(np.max(np.abs(ss - t_sd))),
                            raw_median_relative_sd_delta=float(np.median(np.abs(raw_sd / sd - 1.))),
                            raw_choice_changed=bool(np.argmax(ei_min(mu, raw_sd, best))
                                                    != np.argmax(ei_min(mu, sd, best)))))
    preds = {'full': (mu, sd), 'tangent': (t_mu, t_sd), 'mean': (mu, np.zeros_like(mu)),
             'gp': gp.predict(candidates)}
    selections = {m: int(np.argmax(ei_min(u, s, best))) if m != 'mean' else int(u.argmin())
                  for m, (u, s) in preds.items()}
    truth = np.array(pool['test_loss']).mean(axis=1)
    return dict(picked=selections, truth=truth.tolist(), gauge=changes,
                tangent_ranks=[c.shape[-1] for c in tangent.geometry.left[:-1]],
                singular_ratios=[ratios.tolist() for ratios in tangent.geometry.singular_ratios],
                predictions={m: [u.tolist(), s.tolist()] for m, (u, s) in preds.items()})


def optimize(method, split, levy):
    problem = get_problem('levy', 10) if levy else BalancedPendulum(split)
    objective = problem if levy else problem.score
    seed = 411000 + split
    rng = np.random.default_rng(seed)
    X = qmc.Sobol(problem.d, scramble=True, seed=seed).random_base2(3)
    y = objective(X)
    region, model, phase_seconds = TrustRegion(problem.d), None, []
    for step in range(BUDGET - N_INIT):
        start = perf_counter()
        center, lo, hi, inside = local_box(X, y, region.L)
        loc = lambda Z: (Z - lo) / (hi - lo)
        model = PTTRegressor([FourierBasis(5, .25) for _ in range(problem.d)],
                             rank=4, prior='anova', seed=seed,
                             maxiter=1500 if model is None else 250,
                             method='lafull' if method == 'full' else 'map', lafull_solver='dual'
                             ).fit(loc(X[inside]), y[inside], warm=model, reselect_beta=step % 15 == 0)
        predictor = TangentPosterior(model) if method == 'tangent' else model
        fitted = perf_counter()
        a = np.clip(center - region.L / 2, 0, 1)
        b = np.clip(center + region.L / 2, 0, 1)
        C = rng.uniform(a, b, size=(N_CANDIDATES, problem.d))
        best = y.min()
        if method == 'mean':
            acquisition = lambda Z: predictor.predict(loc(Z))[0]
        else:
            acquisition = lambda Z: -ei_min(*predictor.predict(loc(Z)), best)
        x, _ = refine(acquisition, C, acquisition(C), rng, n_each=60, lb=a, ub=b, scale=region.L)
        selected = perf_counter()
        value = float(objective(x[None])[0])
        phase_seconds.append([fitted - start, selected - fitted, perf_counter() - selected])
        region.update(value, best)
        X = np.vstack((X, x))
        y = np.append(y, value)
    test = float(y.min()) if levy else float(problem.score(X[y.argmin()][None], test=True)[0])
    return dict(X=X.tolist(), y=y.tolist(), test=test, phase_seconds=phase_seconds)


def unit(job):
    stage, split, output = job
    path = output / f'{split}.json'
    if path.exists():
        return
    if stage == 'replay':
        row = replay(split)
    else:
        order = np.random.default_rng(731096 + split).permutation(STUDIES[stage][1])
        row = {m: optimize(m, split, stage == 'levy') for m in order}
        initial = [val['X'][:N_INIT] for val in row.values()]
        initial_y = [val['y'][:N_INIT] for val in row.values()]
        assert all(v == initial[0] for v in initial) and all(v == initial_y[0] for v in initial_y)
    atomic_json(path, row)


def summarize(stage, rows):
    _, methods = STUDIES[stage]
    if stage == 'replay':
        Y = {m: np.asarray([r['truth'][r['picked'][m]] - min(r['truth']) for r in rows]) for m in methods}
    else:
        Y = {m: np.asarray([r[m]['test'] for r in rows]) for m in methods}
    summary = dict(means={m: float(Y[m].mean()) for m in methods},
                   vs_full={m: stats(Y[m] - Y['full']) for m in methods if m != 'full'})
    if stage == 'replay':
        gauges = [g for r in rows for g in r['gauge']]
        summary.update(raw_changed=sum(g['raw_choice_changed'] for g in gauges),
                       raw_median_relative_sd_delta=float(np.median([g['raw_median_relative_sd_delta'] for g in gauges])),
                       tangent_max_sd_delta=max(g['tangent_max_sd_delta'] for g in gauges),
                       states_with_rank_drop=sum(min(r['tangent_ranks']) < 4 for r in rows),
                       tangent_vs_mean=stats(Y['tangent']-Y['mean']))
    elif 'mean' in Y:
        summary['tangent_vs_mean'] = stats(Y['tangent']-Y['mean'])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=(*STUDIES, 'check'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    verify_projector()
    check_simulator()
    if args.stage == 'check':
        print('Projector matches the dense tangent calculation; simulator checked.')
        return
    if not args.output or args.workers < 1:
        parser.error('specify --output and a positive worker count')
    args.output.mkdir(parents=True, exist_ok=True)
    splits, methods = STUDIES[args.stage]
    files = ['experiments/run_tt_tangent.py', 'experiments/run_pendulum_structure.py',
             'pttbo/tangent.py', 'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/bo.py', 'pttbo/gp.py', 'pttbo/functions.py']
    if args.stage == 'replay':
        files.extend(str(p.relative_to(ROOT)) for p in (REPLAY_ARCHIVE, HISTORY_ARCHIVE))
    manifest = dict(stage=args.stage, splits=list(splits), methods=list(methods), workers=args.workers,
                    versions={p: importlib.metadata.version(p) for p in ('gymnasium', 'numpy', 'scipy', 'scikit-learn')},
                    hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    path = args.output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error('manifest changed, use a fresh output directory')
    atomic_json(path, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(unit, [(args.stage, split, args.output) for split in splits]))
    summary = summarize(args.stage, [json.loads((args.output / f'{s}.json').read_text()) for s in splits])
    atomic_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

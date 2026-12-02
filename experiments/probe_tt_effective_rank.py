"""Probe whether cold fits, wider initialization or weaker regularization restore rank."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from run_tt_tangent import (
    FourierBasis, HISTORY_ARCHIVE, PTTRegressor, REPLAY_ARCHIVE, ROOT, STUDIES,
    WeightedTangent, atomic_json, local_box, np, stats,
)

SETTINGS = {
    'cold': dict(),
    'wide': dict(init_noise=.5),
    'weak_prior': dict(alpha=.1),
}


def measure(split):
    with ZipFile(HISTORY_ARCHIVE) as ar:
        history = json.loads(ar.read(f'symmetry/{split}.json'))['tt']
    with ZipFile(REPLAY_ARCHIVE) as ar:
        pool = json.loads(ar.read(f'{split}.json'))
    X, y = np.array(history['X'])[:20], np.array(history['y'])[:20]
    _, lo, hi, inside = local_box(X, y, history['L'][12])
    loc = lambda Z: (Z - lo) / (hi - lo)
    trX, trY = loc(X[inside]), y[inside]
    query = loc(np.array(pool['candidates']))
    truth = np.array(pool['test_loss']).mean(axis=1)
    results = {}
    for mode, settings in SETTINGS.items():
        m = PTTRegressor([FourierBasis(5, .25) for _ in range(X.shape[1])],
                         method='map', rank=4, beta=100., prior='anova',
                         seed=411000 + split, maxiter=1500, **settings).fit(trX, trY)
        phis = m._phis(query)
        pred = m.ptt.mean(Phis=phis)
        G = WeightedTangent(m.ptt.means, m.bases)
        rounded = [c * w[None, :, None] for c, w in zip(G.left, G.weights)]
        compressed = m.ptt.eval_cores(rounded, phis)
        results[mode] = dict(ranks=[c.shape[-1] for c in G.left[:-1]],
                             absolute_rounding_error=float(np.max(np.abs(pred - compressed)) * m.ys),
                             selected=int(np.argmin(pred)),
                             regret=float(truth[pred.argmin()] - truth.min()),
                             train_rmse=float(np.sqrt(np.mean((m.predict(trX)[0] - trY) ** 2))))
    return split, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    splits = STUDIES['replay'][0]
    with ProcessPoolExecutor(max_workers=8) as executor:
        rows = dict(executor.map(measure, splits))
    for s, row in rows.items():
        ref = json.loads((args.replay / f'{s}.json').read_text())
        row['warm'] = dict(ranks=ref['tangent_ranks'], selected=ref['picked']['mean'],
                           regret=ref['truth'][ref['picked']['mean']] - min(ref['truth']))
    summary = {}
    for mode in ('warm', *SETTINGS):
        rank_profiles = {}
        for r in rows.values():
            rank = ','.join(map(str, r[mode]['ranks']))
            rank_profiles[rank] = rank_profiles.get(rank, 0) + 1
        summary[mode] = dict(
            rank_profiles=rank_profiles,
            mean_regret=float(np.mean([r[mode]['regret'] for r in rows.values()])),
            vs_warm=stats([r[mode]['regret'] - r['warm']['regret'] for r in rows.values()]))
        if mode != 'warm':
            summary[mode]['max_rounding_error'] = max(r[mode]['absolute_rounding_error'] for r in rows.values())
            summary[mode]['median_train_rmse'] = float(np.median([r[mode]['train_rmse'] for r in rows.values()]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    files = [HISTORY_ARCHIVE, REPLAY_ARCHIVE, ROOT / 'pttbo' / 'tangent.py',
             ROOT / 'experiments' / 'probe_tt_effective_rank.py', ROOT / 'pttbo' / 'infer.py',
             ROOT / 'pttbo' / 'tt.py']
    hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    atomic_json(args.output, dict(hashes=hashes, summary=summary, rows=rows))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

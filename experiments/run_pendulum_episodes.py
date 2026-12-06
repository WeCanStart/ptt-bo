"""Compare regressor choices on held-out Pendulum episodes at a fixed rollout budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from run_pendulum_structure import (
    ROOT, BalancedPendulum, atomic_json, check_simulator, local_box, np, qmc, stats,
)
from scipy.special import roots_legendre
from scipy.stats import rankdata, spearmanr

from pttbo.gp import ARDGP
from pttbo.infer import PTTRegressor
from pttbo.tt import FourierBasis

SPLITS = tuple(range(6100, 6130))
METHODS = ('tt_average', 'tt_episodes', 'gp_average', 'gp_episodes')
N_PAST, N_CANDIDATES, N_TEST_PAIRS = 20, 64, 24


def episode_losses(problem, X, states):
    """Keep columns for individual states while reusing the checked simulator."""
    single = copy(problem)
    columns = []
    for state in states:
        single.train = state[None, :]
        columns.append(single.score(X))
    return np.column_stack(columns)


def context_inputs(states):
    return (states / np.array([np.pi, 1.]) + 1.) / 2.


def joint_inputs(X, contexts):
    return np.column_stack((np.repeat(X, len(contexts), axis=0),
                            np.tile(contexts, (len(X), 1))))


def fit_tt(X, y, seed):
    bases = [FourierBasis(5, .25) for _ in range(X.shape[1])]
    return PTTRegressor(bases, rank=4, method='map', prior='anova',
                        seed=seed, beta=100.).fit(X, y)


def quadrature():
    nodes, weights = roots_legendre(12)
    one_axis = (nodes + 1.) / 2.
    A, B = np.meshgrid(one_axis, one_axis, indexing='ij')
    return one_axis, weights / 2., np.column_stack((A.ravel(), B.ravel()))


def integrated_tt_mean(model, X, nodes, weights):
    """Integrate the last two TT cores with the product quadrature."""
    d = X.shape[1]
    means = [weights @ basis(nodes) for basis in model.bases[d:]]
    inputs = [basis(X[:, j]) for j, basis in enumerate(model.bases[:d])]
    inputs += [np.broadcast_to(v, (len(X), len(v))) for v in means]
    return model.ptt.mean(Phis=inputs) * model.ys + model.ym


def integrated_gp_mean(model, X, contexts, weights):
    """Use the same quadrature for the context-aware GP predictive mean."""
    mean = []
    for block in np.array_split(X, (len(X) + 7) // 8):
        joint = joint_inputs(block, contexts)
        posterior = model._Kx(joint, model.X) @ model.a
        mean.extend(posterior.reshape(len(block), -1) @ weights)
    return np.asarray(mean) * model.ys + model.ym


def evaluate(job):
    split, source, output = job
    result = output / f'{split}.json'
    if result.exists():
        return
    with ZipFile(source) as archive:
        history = json.loads(archive.read(f'symmetry/{split}.json'))['tt']
    problem = BalancedPendulum(split)
    X, y = np.array(history['X'])[:N_PAST], np.array(history['y'])[:N_PAST]
    length = history['L'][N_PAST - 8]
    center, lo, hi, inside = local_box(X, y, length)
    assert inside.all(), 'Replay design requires all 20 points in the modeling box'
    local = lambda v: (v - lo) / (hi - lo)
    a, b = np.clip(center - length / 2, 0, 1), np.clip(center + length / 2, 0, 1)
    seed = 267418 + split
    Z = a + (b - a) * qmc.Sobol(problem.d, scramble=True, seed=seed).random_base2(6)
    losses = episode_losses(problem, X, problem.train)
    np.testing.assert_allclose(losses.mean(axis=1), y, atol=1e-7, rtol=0.)
    trX, query = local(X), local(Z)
    training_contexts = context_inputs(problem.train)
    nodes, qw, mesh = quadrature()
    qw_joint = np.outer(qw, qw).ravel()
    tr_joint = joint_inputs(trX, training_contexts)
    tt_average = fit_tt(trX, y, seed)
    tt_episodes = fit_tt(tr_joint, losses.ravel(), seed)
    gp_average = ARDGP(seed=seed, n_restarts=1).fit(trX, y)
    gp_episodes = ARDGP(seed=seed, n_restarts=1).fit(tr_joint, losses.ravel())
    estimated = {
        'tt_average': tt_average.predict(query)[0],
        'tt_episodes': integrated_tt_mean(tt_episodes, query, nodes, qw),
        'gp_average': gp_average.predict(query)[0],
        'gp_episodes': integrated_gp_mean(gp_episodes, query, mesh, qw_joint),
    }
    # Verify integration by evaluating a full tensor-product grid for several probes.
    explicit = tt_episodes.predict(joint_inputs(query[:3], mesh))[0].reshape(3, -1) @ qw_joint
    np.testing.assert_allclose(estimated['tt_episodes'][:3], explicit, atol=1e-8, rtol=1e-12)
    rng = np.random.default_rng([412504, split])
    states = rng.uniform([-np.pi, -1.], [np.pi, 1.], size=(N_TEST_PAIRS, 2))
    states = np.vstack((states, -states))
    assert not any(np.array_equal(s, z) for s in states for z in np.vstack((problem.train, problem.test)))
    # Evaluate unseen states only after freezing the four lists of predictions.
    heldout = episode_losses(problem, Z, states)
    atomic_json(result, dict(train_X=X.tolist(), train_states=problem.train.tolist(),
                            train_loss=losses.tolist(), candidates=Z.tolist(),
                            test_states=states.tolist(), test_loss=heldout.tolist(),
                            predictions={k: v.tolist() for k, v in estimated.items()}))


def summarize(output):
    regret = {method: [] for method in METHODS}
    ranks = {method: [] for method in METHODS}
    correlation = {method: [] for method in METHODS}
    for split in SPLITS:
        data = json.loads((output / f'{split}.json').read_text())
        truth = np.array(data['test_loss']).mean(axis=1)
        for method in METHODS:
            mu = np.array(data['predictions'][method])
            pick = np.argmin(mu)
            regret[method].append(truth[pick] - truth.min())
            ranks[method].append(rankdata(truth)[pick])
            correlation[method].append(spearmanr(mu, truth).statistic)
    runs = {m: dict(mean_gap_to_pool_oracle=float(np.mean(regret[m])),
                    median_rank=float(np.median(ranks[m])),
                    top_7=sum(bool(r <= 7) for r in ranks[m]),
                    mean_spearman=float(np.mean(correlation[m]))) for m in METHODS}
    tt = np.array(regret['tt_episodes']) - regret['tt_average']
    gp = np.array(regret['gp_episodes']) - regret['gp_average']
    return dict(methods=runs, tt_effect=stats(tt), gp_effect=stats(gp), interaction=stats(tt-gp),
                episode_tt_minus_gp=stats(np.array(regret['tt_episodes']) - regret['gp_episodes']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'results' / 'pendulum_structure' / 'runs.zip'
    files = ('experiments/run_pendulum_episodes.py', 'experiments/run_pendulum_structure.py',
             'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/gp.py', str(source.relative_to(ROOT)))
    manifest = dict(splits=list(SPLITS), n_past=N_PAST, n_candidates=N_CANDIDATES,
                    n_test_pairs=N_TEST_PAIRS, methods=list(METHODS),
                    hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error('manifest changed, use a fresh output directory')
    check_simulator()
    atomic_json(manifest_path, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(evaluate, [(s, source, args.output) for s in SPLITS]))
    summary = summarize(args.output)
    atomic_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

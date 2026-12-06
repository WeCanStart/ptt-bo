"""Compare finalist rechecks, controller classes, and time/episode budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from run_pendulum_structure import ROOT, BalancedPendulum, atomic_json, check_simulator, np, qmc, stats
from pttbo.bo import run_bo

STRUCTURE = ROOT / 'results' / 'pendulum_structure' / 'runs.zip'
TANGENT = ROOT / 'results' / 'tt_tangent' / 'runs.zip'
COUNTS = (8, 20, 40)
HORIZONS = (.25, 1., 3., 5.)
BENCH_METHODS = ('tt', 'gp', 'sobol_serial', 'sobol_batch')
RECHECK = ((36, 6, 2), (34, 6, 3), (32, 8, 3))


def states(split, salt, n_pairs):
    rng = np.random.default_rng([salt, split])
    base = rng.uniform([-np.pi, -1.], [np.pi, 1.], (n_pairs, 2))
    return np.vstack((base, -base))


def with_states(split, train, test):
    problem = BalancedPendulum(split)
    if train is not None:
        problem.train = train
    problem.test = test
    return problem


def finalist_unit(split):
    structure = split < 6400
    with ZipFile(STRUCTURE if structure else TANGENT) as archive:
        stage = 'symmetry' if structure else 'pendulum'
        history = json.loads(archive.read(f'{stage}/{split}.json'))
    sources = {'tt': history['tt'], 'gp': history['gp']} if structure else {'tt': history['full']}
    extra = states(split, 411857, 3)
    test = states(split, 188959, 24)
    problem = with_states(split, None, test)
    results = {}
    for kind, run in sources.items():
        X, y = np.array(run['X']), np.array(run['y'])
        np.testing.assert_allclose(problem.score(X), y, rtol=0., atol=1e-7)
        row = {'full': dict(picked=int(np.argmin(y)))}
        for n_search, k, n_new_pairs in RECHECK:
            assert 3 * n_search + k * n_new_pairs == 120
            finalists = np.argsort(y[:n_search], kind='stable')[:k]
            scenario = np.concatenate((extra[:n_new_pairs], extra[3:3+n_new_pairs]))
            additional = with_states(split, scenario, test).score(X[finalists])
            pooled = (3 * y[finalists] + n_new_pairs * additional) / (3 + n_new_pairs)
            row[str(n_search)] = dict(picked=int(finalists[pooled.argmin()]), finalists=finalists.tolist(),
                                      additional_loss=additional.tolist(), final_scores=pooled.tolist())
        scores = problem.score(X[[v['picked'] for v in row.values()]], test=True)
        for v, score in zip(row.values(), scores):
            v['test'] = float(score)
        results[kind] = row
    return dict(results=results, fresh_episode_states=extra.tolist(), test_states=test.tolist())


def swing_score(X, initial_states):
    """Energy shaping around the lower sector and saturated PD near upright."""
    el = .2 * 60 ** X[:, 0:1]
    kp = 5.2 + 11 * X[:, 1:2]
    kd = .2 + 5. * X[:, 2:3]
    switch_angle = .08 + 1.02 * X[:, 3:4]
    switch_speed = .4 + 4.6 * X[:, 4:5]
    theta, v = np.broadcast_to(initial_states.T[:, None, :], (2, len(X), len(initial_states))).copy()
    loss = np.zeros_like(theta)
    for _ in range(200):
        c, s, velocity = (p.astype(np.float32).astype(float) for p in (np.cos(theta), np.sin(theta), v))
        angle = np.arctan2(s, c)
        energy_gap = 1. - c - velocity ** 2 / 30.
        swing = el * energy_gap * velocity
        pd = -kp * angle - kd * velocity
        upright = (np.abs(angle) < switch_angle) & (np.abs(velocity) < switch_speed)
        action = np.clip(np.where(upright, pd, swing), -2., 2.).astype(np.float32)
        wrap = (theta + np.pi) % (2 * np.pi) - np.pi
        loss += wrap ** 2 + .1 * v ** 2 + .001 * action ** 2
        v = np.clip(v + (15. * np.sin(theta) + 3. * action) * .05, -8., 8.)
        theta += v * .05
    return loss.mean(axis=1)


def check_swing():
    import gymnasium as gym

    sample = np.random.default_rng(81462).uniform(size=(5, 5))
    initial = states(6799, 361639, 3)
    measured = []
    with gym.make('Pendulum-v1') as env:
        for w in sample:
            scores = []
            for state in initial:
                env.reset(seed=0)
                env.unwrapped.state = state.copy()
                obs = env.unwrapped._get_obs()
                total = 0.
                for _ in range(200):
                    c, s, v = map(float, obs)
                    angle = np.arctan2(s, c)
                    if abs(angle) < .08 + 1.02*w[3] and abs(v) < .4 + 4.6*w[4]:
                        u = -(5.2 + 11*w[1])*angle - (.2 + 5*w[2])*v
                    else:
                        u = .2 * 60**w[0] * (1.-c-v**2/30.) * v
                    obs, reward, _, _, _ = env.step(np.array([np.clip(u, -2., 2.)], dtype=np.float32))
                    total -= reward
                scores.append(total)
            measured.append(np.mean(scores))
    np.testing.assert_allclose(swing_score(sample, initial), measured, rtol=0., atol=1e-6)


def headroom_unit(split):
    train, test = states(split, 118891, 8), states(split, 752349, 32)
    linear = with_states(split, train, test)
    arm_loss = {
        'linear_tanh': (6, linear.score, lambda X: linear.score(X, test=True)),
        'swing_pd': (5, lambda X: swing_score(X, train), lambda X: swing_score(X, test)),
    }
    results = {}
    for method, (d, score, heldout) in arm_loss.items():
        X = qmc.Sobol(d, scramble=True, seed=167000+split).random_base2(12)
        y = np.concatenate([score(block) for block in np.array_split(X, 32)])
        budgets = (40, 256, 1024, 4096)
        indices = [int(y[:n].argmin()) for n in budgets]
        results[method] = dict(X=X.tolist(), train=y.tolist(), test=dict(zip(map(str, budgets),
                               heldout(X[indices]).tolist())), chosen=indices)
    return dict(results=results, train_states=train.tolist(), test_states=test.tolist(),
                hand_baseline=float(swing_score(np.array([[.65, .48, .35, .42, .55]]), test)[0]))


class BudgetReached(Exception):
    pass


class TimedObjective:
    def __init__(self, problem, limit):
        self.problem, self.limit = problem, limit
        self.d = problem.d
        self.X, self.y, self.t = [], [], []
        self.started = perf_counter()

    def __call__(self, X):
        if len(self.y) >= 40 and perf_counter() - self.started >= self.limit:
            raise BudgetReached
        value = self.problem.score(X)
        elapsed = perf_counter() - self.started
        self.X.extend(X.tolist())
        self.y.extend(value.tolist())
        self.t.extend([elapsed] * len(X))
        return value


def measured_search(method, problem, seed, design):
    objective = TimedObjective(problem, max(HORIZONS))
    try:
        if method == 'tt':
            run_bo(objective, 'tt_eilf', len(design), 8, seed, tr=True,
                   initial_X=design[:8], tt_kw={'lafull_solver': 'dual'})
        elif method == 'gp':
            run_bo(objective, 'gpp_ei', len(design), 8, seed, initial_X=design[:8])
        else:
            objective(design[:8])
            batch = 1 if method == 'sobol_serial' else 16
            for i in range(8, len(design), batch):
                objective(design[i:i+batch])
    except BudgetReached:
        pass
    X, y, t = np.asarray(objective.X), np.asarray(objective.y), np.asarray(objective.t)
    assert len(X) >= 40
    checkpoints = {f'n{n}': int(np.argmin(y[:n])) for n in COUNTS}
    for h in HORIZONS:
        n = int(np.count_nonzero(t <= h))
        checkpoints[f't{h:g}'] = int(np.argmin(y[:n])) if n else None
    valid = [i for i in checkpoints.values() if i is not None]
    scores = iter(problem.score(X[valid], test=True).tolist())
    return dict(X=X.tolist(), y=y.tolist(), seconds=t.tolist(), elapsed_for_40=float(t[39]),
                test={k: next(scores) if i is not None else None for k, i in checkpoints.items()},
                evaluated_by_time={f't{h:g}': int(np.count_nonzero(t <= h)) for h in HORIZONS})


def timing_unit(split):
    state_train = states(split, 669395, 3)
    state_test = states(split, 350099, 24)
    problem = with_states(split, state_train, state_test)
    seed = 984000 + split
    design = qmc.Sobol(problem.d, scramble=True, seed=seed).random_base2(11)
    order = np.random.default_rng(seed+1).permutation(BENCH_METHODS)
    row = {m: measured_search(m, problem, seed, design) for m in order}
    first = row['tt']['X'][:8]
    assert all(v['X'][:8] == first for v in row.values())
    return dict(results=row, train_states=state_train.tolist(), test_states=state_test.tolist())


def unit(job):
    stage, split, folder = job
    path = folder / f'{split}.json'
    if not path.exists():
        method = {'finalists': finalist_unit, 'headroom': headroom_unit, 'timing': timing_unit}[stage]
        atomic_json(path, method(split))


def paired(A, B):
    available = [(a, b) for a, b in zip(A, B) if a is not None and b is not None]
    if len(available) < 2:
        return dict(n=len(available))
    a, b = np.array(available).T
    return dict(mean_a=float(a.mean()), mean_b=float(b.mean()), paired=stats(a-b))


def summarize(stage, rows):
    if stage == 'finalists':
        groups = {}
        for label in ('tt_structure', 'gp_structure', 'tt_tangent'):
            method, cohort = label.split('_')
            subset = [r['results'][method] for r in rows if (('gp' in r['results']) == (cohort == 'structure'))]
            base = [r['full']['test'] for r in subset]
            groups[label] = {str(n): paired([r[str(n)]['test'] for r in subset], base) for n, _, _ in RECHECK}
        return groups
    if stage == 'headroom':
        linear = [[r['results']['linear_tanh']['test'][str(n)] for r in rows] for n in (40, 256, 1024, 4096)]
        swing = [[r['results']['swing_pd']['test'][str(n)] for r in rows] for n in (40, 256, 1024, 4096)]
        return dict(by_budget={str(n): paired(s, lin) for n, s, lin in zip((40, 256, 1024, 4096), swing, linear)},
                    linear_large_vs_small=paired(linear[-1], linear[0]),
                    swing_large_vs_small=paired(swing[-1], swing[0]),
                    hand_vs_linear_large=paired([r['hand_baseline'] for r in rows], linear[-1]))
    summary = {}
    for method in BENCH_METHODS:
        subset = [r['results'][method] for r in rows]
        tt = [r['results']['tt'] for r in rows]
        summary[method] = dict(median_seconds_to_40=float(np.median([r['elapsed_for_40'] for r in subset])),
                               med_evals={k: float(np.median([r['evaluated_by_time'][k] for r in subset]))
                                          for k in subset[0]['evaluated_by_time']},
                               versus_tt={k: paired([r['test'][k] for r in subset], [r['test'][k] for r in tt])
                                          for k in subset[0]['test']})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('finalists', 'headroom', 'timing'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check_simulator()
    if args.stage == 'headroom':
        check_swing()
    splits = {'finalists': [*range(6100, 6130), *range(6400, 6424)],
              'headroom': list(range(6800, 6812)), 'timing': list(range(6900, 6908))}[args.stage]
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    files = ['experiments/run_pendulum_decisions.py', 'experiments/run_pendulum_structure.py',
             'pttbo/bo.py', 'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/gp.py']
    if args.stage == 'finalists':
        files += [str(p.relative_to(ROOT)) for p in (STRUCTURE, TANGENT)]
    plan = dict(stage=args.stage, splits=splits,
                versions={p: importlib.metadata.version(p) for p in ('gymnasium', 'numpy', 'scipy', 'scikit-learn')},
                hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    path = folder / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        parser.error('manifest changed, use a fresh output directory')
    atomic_json(path, plan)
    jobs = [(args.stage, s, folder) for s in splits]
    if args.stage == 'timing':
        # Warm the simulator and native kernels before isolated timing.
        BalancedPendulum(6899).score(np.full((8, 6), .5))
        for job in jobs:
            unit(job)
    else:
        with ProcessPoolExecutor(max_workers=8) as executor:
            list(executor.map(unit, jobs))
    results = summarize(args.stage, [json.loads((folder / f'{s}.json').read_text()) for s in splits])
    atomic_json(folder / 'summary.json', results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

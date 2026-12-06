"""Fit simple dynamics from telemetry, then tune the residual at equal budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path

from run_coupling_study import BUDGET, N_INIT, ROOT, atomic_json, np, qmc, search, stats
from run_pendulum_decisions import states, swing_score

SPLITS = tuple(range(7200, 7216))
METHODS = ('tt_ordered', 'tt_blocked', 'gp_ard', 'gp_additive', 'sobol')
BASE_SETTING = np.array([.65, .48, .35, .42, .55])


class Plant:
    def __init__(self, g, viscous, dry, lag, cap):
        self.g, self.viscous, self.dry, self.lag, self.cap = g, viscous, dry, lag, cap

    def step(self, theta, velocity, previous, command):
        torque = (self.lag * previous + (1.-self.lag) * np.clip(command, -self.cap, self.cap)).astype(np.float32)
        acceleration = (1.5 * self.g * np.sin(theta) + 3. * torque
                        - self.viscous * velocity - self.dry * np.tanh(velocity / .35))
        following = np.clip(velocity + .05 * acceleration, -8., 8.)
        return theta + .05 * following, following, torque


def identify(plant, seed):
    """Two 64-step open-loop probes, observing angle, speed and commanded torque."""
    rng = np.random.default_rng([943117, seed])
    measurements, columns = [], []
    initial = rng.uniform([-np.pi, -1.], [np.pi, 1.], size=(2, 2))
    for theta, v in initial:
        previous = 0.
        commands = np.repeat(rng.uniform(-1.3, 1.3, size=16), 4).astype(np.float32)
        for u in commands:
            next_theta, next_v, applied = plant.step(theta, v, previous, u)
            if abs(next_v) < 7.999:
                measurements.append((next_v-v)/.05)
                columns.append((1.5*np.sin(theta), -v, float(u)))
            theta, v, previous = next_theta, next_v, applied
    c, _, rank, _ = np.linalg.lstsq(np.array(columns), np.array(measurements), rcond=None)
    if rank != 3:
        raise RuntimeError('identification probes are rank deficient')
    return dict(gravity=float(np.clip(c[0], 4., 18.)), damping=float(np.clip(c[1], 0., 2.)),
                input_gain=float(c[2]), retained_steps=len(columns))


def loss(plant, estimate, X, initial):
    theta, v = np.broadcast_to(initial.T[:, None, :], (2, len(X), len(initial))).copy()
    prev, total = np.zeros_like(v), np.zeros_like(v)
    w = 1.6 * (X-.5)
    eg = estimate['gravity']
    damping = estimate['damping']
    egain = .2 * 60**BASE_SETTING[0]
    kp, kd = 5.2 + 11*BASE_SETTING[1], .2 + 5*BASE_SETTING[2]
    switch_angle, switch_speed = .08 + 1.02*BASE_SETTING[3], .4 + 4.6*BASE_SETTING[4]
    for _ in range(200):
        c, s, vel = (z.astype(np.float32).astype(float) for z in (np.cos(theta), np.sin(theta), v))
        angle = np.arctan2(s, c)
        gap = (eg/10.) * (1.-c) - vel**2/30.
        sw = egain * gap * vel
        sw += w[:, 0:1]*s + w[:, 1:2]*vel/8. + w[:, 2:3]*gap*vel
        pd = -kp*angle - kd*vel
        pd += w[:, 3:4]*angle + w[:, 4:5]*vel + w[:, 5:6]*np.tanh(vel)
        upright = (np.abs(angle) < switch_angle) & (np.abs(vel) < switch_speed)
        command = np.where(upright, pd, sw) + damping*vel/3.
        next_theta, next_v, applied = plant.step(theta, v, prev, command)
        wrap = (theta + np.pi) % (2 * np.pi) - np.pi
        total += wrap**2 + .1*v**2 + .001*applied**2
        theta, v, prev = next_theta, next_v, applied
    return total.mean(axis=1)


def draw(split):
    rng = np.random.default_rng([170629, split])
    return Plant(*rng.uniform([7., .04, .05, .08, 1.4], [13., .65, .65, .4, 2.]))


def checks():
    initial = states(7199, 524173, 8)
    estimate = dict(gravity=10., damping=0.)
    got = loss(Plant(10., 0., 0., 0., 2.), estimate, np.full((1, 6), .5), initial)
    np.testing.assert_allclose(got, swing_score(BASE_SETTING[None, :], initial), atol=1e-7, rtol=0.)
    for g, damping in ((7., .3), (13., .6)):
        e = identify(Plant(g, damping, 0., 0., 2.), 7199)
        np.testing.assert_allclose([e['gravity'], e['damping'], e['input_gain']], [g, damping, 3.],
                                   atol=1e-6, rtol=0.)


def unit(job):
    split, folder = job
    path = folder / f'{split}.json'
    if path.exists():
        return
    plant = draw(split)
    estimate = identify(plant, split)
    train, test = states(split, 668501, 3), states(split, 308933, 24)
    seed = 746000 + split
    design = qmc.Sobol(6, scramble=True, seed=seed).random_base2(6)[:BUDGET]
    design[0] = .5
    objective = lambda X: loss(plant, estimate, X, train)
    row = {}
    for method in METHODS:
        order = np.array([0, 3, 1, 4, 2, 5]) if method == 'tt_blocked' else None
        r = search(objective, design, seed, method, order=order)
        X, y = np.array(r['X']), np.array(r['y'])
        np.testing.assert_allclose(objective(X), y, atol=1e-7, rtol=0.)
        np.testing.assert_array_equal(X[:N_INIT], design[:N_INIT])
        r['test'] = float(loss(plant, estimate, X[[y.argmin()]], test)[0])
        row[method] = r
    fixed = np.full((1, 6), .5)
    references = {
        'nominal': float(loss(plant, dict(gravity=10., damping=0.), fixed, test)[0]),
        'identified': float(loss(plant, estimate, fixed, test)[0]),
        'oracle_g_damping': float(loss(plant, dict(gravity=plant.g, damping=plant.viscous), fixed, test)[0]),
    }
    atomic_json(path, dict(plant=vars(plant), identified_model=estimate, results=row, references=references,
                           train_states=train.tolist(), test_states=test.tolist()))


def summarize(folder):
    rows = [json.loads((folder / f'{s}.json').read_text()) for s in SPLITS]
    Y = {m: np.array([r['results'][m]['test'] for r in rows]) for m in METHODS}
    for baseline in ('nominal', 'identified', 'oracle_g_damping'):
        Y[baseline] = np.array([r['references'][baseline] for r in rows])
    differences = dict(identified_minus_nominal=stats(Y['identified'] - Y['nominal']),
                       ordered_minus_ard=stats(Y['tt_ordered'] - Y['gp_ard']),
                       ordered_minus_additive=stats(Y['tt_ordered'] - Y['gp_additive']),
                       blocked_minus_ordered=stats(Y['tt_blocked'] - Y['tt_ordered']))
    return dict(test_mean={m: float(y.mean()) for m, y in Y.items()},
                versus_id={m: stats(y-Y['identified']) for m, y in Y.items() if m != 'identified'},
                differences=differences,
                mean_absolute_g_error=float(np.mean([abs(r['plant']['g']-r['identified_model']['gravity']) for r in rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    checks()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    files = ('experiments/run_residual_control.py', 'experiments/run_coupling_study.py',
             'experiments/run_pendulum_decisions.py', 'experiments/run_pendulum_structure.py',
             'pttbo/bo.py', 'pttbo/infer.py', 'pttbo/tt.py', 'pttbo/gp.py')
    manifest = dict(splits=list(SPLITS), methods=list(METHODS), budget=BUDGET, n_init=N_INIT,
                    versions={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'scikit-learn')},
                    hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    path = folder / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        parser.error('manifest changed, use a fresh output directory')
    atomic_json(path, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(unit, [(s, folder) for s in SPLITS]))
    summary = summarize(folder)
    atomic_json(folder / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

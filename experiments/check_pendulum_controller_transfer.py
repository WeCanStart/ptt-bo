"""Re-evaluate frozen controllers with one component or the dynamics changed."""
import argparse
import hashlib
import json
from pathlib import Path

from run_pendulum_decisions import ROOT, atomic_json, np, paired, swing_score, with_states

DYNAMICS = dict(nominal=(10., 2.), gravity_7=(7., 2.), gravity_13=(13., 2.),
                torque_1p5=(10., 1.5), joint_shift=(13., 1.5))
HAND = np.array([.65, .48, .35, .42, .55])


def simulate(kind, x, states, g, cap, energy_g=10.):
    theta, v = states.T.copy()
    loss = np.zeros_like(v)
    if kind == 'linear':
        w = 4. * (x - .5)
    else:
        el, kp, kd = .2 * 60**x[0], 5.2 + 11*x[1], .2 + 5*x[2]
        a, b = .08 + 1.02*x[3], .4 + 4.6*x[4]
    for _ in range(200):
        c, s, vel = (p.astype(np.float32) for p in (np.cos(theta), np.sin(theta), v))
        if kind == 'linear':
            features = np.column_stack((c, s, vel/8, c*vel/8, s*vel/8, np.ones_like(v)))
            action = 2. * np.tanh(features @ w)
        else:
            c, s, vel = (p.astype(float) for p in (c, s, vel))
            angle = np.arctan2(s, c)
            pd = -kp * angle - kd * vel
            swing = el * ((energy_g/10.) * (1.-c) - vel**2/30.) * vel
            if kind == 'energy_only':
                action = swing
            elif kind == 'pd_only':
                action = pd
            else:
                action = np.where((np.abs(angle) < a) & (np.abs(vel) < b), pd, swing)
        u = np.clip(action, -cap, cap).astype(np.float32)
        wrap = (theta + np.pi) % (2 * np.pi) - np.pi
        loss += wrap**2 + .1*v**2 + .001*u**2
        v = np.clip(v + (1.5*g*np.sin(theta) + 3.*u) * .05, -8., 8.)
        theta += v * .05
    return float(loss.mean())


def run(folder):
    rows = []
    for split in range(6800, 6812):
        run = json.loads((folder / f'{split}.json').read_text())
        states = np.array(run['test_states'])
        A, B = (run['results'][k] for k in ('linear_tanh', 'swing_pd'))
        x, y = (np.array(r['X'][r['chosen'][-1]]) for r in (A, B))
        results = {label: dict(linear=simulate('linear', x, states, *dyn),
                               swing_pd=simulate('switch', y, states, *dyn),
                               hand=simulate('switch', HAND, states, *dyn),
                               hand_gravity_aware=simulate('switch', HAND, states, *dyn, energy_g=dyn[0]),
                               tuned_gravity_aware=simulate('switch', y, states, *dyn, energy_g=dyn[0]))
                   for label, dyn in DYNAMICS.items()}
        expected = with_states(split, None, states).score(x[None], test=True)[0]
        np.testing.assert_allclose(results['nominal']['linear'], expected, atol=1e-6, rtol=0.)
        np.testing.assert_allclose(results['nominal']['swing_pd'], swing_score(y[None], states)[0],
                                   atol=1e-6, rtol=0.)
        results['nominal']['energy_only'] = simulate('energy_only', y, states, *DYNAMICS['nominal'])
        results['nominal']['pd_only'] = simulate('pd_only', y, states, *DYNAMICS['nominal'])
        rows.append(dict(split=split, results=results))
    summary = {}
    for label in DYNAMICS:
        mode = [r['results'][label] for r in rows]
        reference = [r['linear'] for r in mode]
        summary[label] = {m: paired([r[m] for r in mode], reference) for m in mode[0] if m != 'linear'}
    return dict(rows=rows, summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('headroom', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = run(args.headroom)
    files = ('experiments/check_pendulum_controller_transfer.py', 'experiments/run_pendulum_decisions.py')
    data['hashes'] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    atomic_json(args.output, data)
    print(json.dumps(data['summary'], indent=2))

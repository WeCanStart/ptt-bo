"""Reproduce the major outputs and package the three Pendulum comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from run_pendulum_decisions import (
    COUNTS, HORIZONS, ROOT, atomic_json, finalist_unit, np, summarize, swing_score, with_states,
)


def audit_headroom(row, split):
    train, test = np.array(row['train_states']), np.array(row['test_states'])
    problem = with_states(split, train, test)
    sample = np.random.default_rng(split).choice(4096, 32, replace=False)
    for mode, data in row['results'].items():
        X, y = np.array(data['X']), np.array(data['train'])
        budgets = (40, 256, 1024, 4096)
        picks = [int(y[:n].argmin()) for n in budgets]
        assert picks == data['chosen']
        idx = np.unique(np.concatenate((sample, picks)))
        if mode == 'swing_pd':
            result = swing_score(X[idx], train)
            heldout = swing_score(X[picks], test)
        else:
            result = problem.score(X[idx])
            heldout = problem.score(X[picks], test=True)
        np.testing.assert_allclose(result, y[idx], atol=1e-6, rtol=0.)
        np.testing.assert_allclose(heldout, [data['test'][str(n)] for n in budgets], atol=1e-6, rtol=0.)
    np.testing.assert_allclose(swing_score(np.array([[.65, .48, .35, .42, .55]]), test)[0],
                               row['hand_baseline'], atol=1e-6, rtol=0.)


def audit_timing(row, split):
    problem = with_states(split, np.asarray(row['train_states']), np.asarray(row['test_states']))
    designs = []
    initial_y = []
    for data in row['results'].values():
        X, y, t = (np.array(data[k]) for k in ('X', 'y', 'seconds'))
        assert 40 <= len(y) <= 2048 and len(t) == len(X) == len(y) and np.all(np.diff(t) >= 0)
        recomputed = np.concatenate([problem.score(x) for x in np.array_split(X, (len(X)+127)//128)])
        np.testing.assert_allclose(recomputed, y, atol=1e-7, rtol=0.)
        designs.append(X[:8])
        initial_y.append(y[:8])
        picks = {f'n{n}': int(y[:n].argmin()) for n in COUNTS}
        for horizon in HORIZONS:
            key = f't{horizon:g}'
            count = int((t <= horizon).sum())
            assert data['evaluated_by_time'][key] == count
            picks[key] = int(y[:count].argmin()) if count else None
        idx = [i for i in picks.values() if i is not None]
        measured = iter(problem.score(X[idx], test=True))
        for key, i in picks.items():
            if i is None:
                assert data['test'][key] is None
            else:
                np.testing.assert_allclose(next(measured), data['test'][key], atol=1e-7, rtol=0.)
    for design, y in zip(designs[1:], initial_y[1:]):
        np.testing.assert_array_equal(design, designs[0])
        np.testing.assert_array_equal(y, initial_y[0])


def audit(source, destination):
    result = {}
    with ZipFile(destination / 'runs.zip', 'w', compression=ZIP_DEFLATED) as out:
        for stage in ('finalists', 'headroom', 'timing'):
            folder = source / stage
            manifest = json.loads((folder / 'manifest.json').read_text())
            for name, digest in manifest['hashes'].items():
                assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
            rows = []
            for split in manifest['splits']:
                path = folder / f'{split}.json'
                row = json.loads(path.read_text())
                if stage == 'finalists':
                    assert finalist_unit(split) == row
                elif stage == 'headroom':
                    audit_headroom(row, split)
                else:
                    audit_timing(row, split)
                rows.append(row)
                out.write(path, path.relative_to(source))
            summary = json.loads((folder / 'summary.json').read_text())
            assert summarize(stage, rows) == summary
            atomic_json(destination / f'{stage}_manifest.json', manifest)
            atomic_json(destination / f'{stage}_summary.json', summary)
            result[stage] = dict(splits=len(rows), status='pass')
    with ZipFile(destination / 'runs.zip') as ar:
        assert ar.testzip() is None
    atomic_json(destination / 'audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    audit(args.source, args.destination)

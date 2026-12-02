"""Recompute the paired TT tangent outcomes and package the raw records."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from run_tt_tangent import (
    BUDGET, N_INIT, REPLAY_ARCHIVE, ROOT, STUDIES, BalancedPendulum, atomic_json,
    get_problem, np, summarize,
)


def audit(source, destination):
    results = {}
    with ZipFile(destination / 'runs.zip', 'w', compression=ZIP_DEFLATED) as out, ZipFile(REPLAY_ARCHIVE) as episodes:
        for stage, (splits, methods) in STUDIES.items():
            folder = source / stage
            manifest = json.loads((folder / 'manifest.json').read_text())
            assert manifest['splits'] == list(splits) and manifest['methods'] == list(methods)
            for name, digest in manifest['hashes'].items():
                assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
            rows, recomputed, heldout = [], 0, 0
            for split in splits:
                path = folder / f'{split}.json'
                row = json.loads(path.read_text())
                rows.append(row)
                out.write(path, path.relative_to(source))
                if stage == 'replay':
                    pool = json.loads(episodes.read(f'{split}.json'))
                    np.testing.assert_array_equal(np.array(pool['test_loss']).mean(axis=1), row['truth'])
                    continue
                levy = stage == 'levy'
                problem = get_problem('levy', 10) if levy else BalancedPendulum(split)
                X = np.array([row[m]['X'] for m in methods])
                Y = np.array([row[m]['y'] for m in methods])
                assert X.shape == (len(methods), BUDGET, problem.d) and ((0 <= X) & (X <= 1)).all()
                np.testing.assert_equal(X[:, :N_INIT], np.broadcast_to(X[0, :N_INIT], (len(methods), N_INIT, problem.d)))
                pts = X.reshape(-1, problem.d)
                actual = problem(pts) if levy else problem.score(pts)
                np.testing.assert_allclose(actual, Y.ravel(), atol=1e-7, rtol=0.)
                recomputed += len(pts)
                selected = X[np.arange(len(methods)), Y.argmin(axis=1)]
                measured = Y.min(axis=1) if levy else problem.score(selected, test=True)
                np.testing.assert_allclose(measured, [row[m]['test'] for m in methods], atol=1e-7, rtol=0.)
                heldout += 0 if levy else len(measured)
            summary_path = folder / 'summary.json'
            summary = json.loads(summary_path.read_text())
            assert summarize(stage, rows) == summary
            for name, data in (('manifest', manifest), ('summary', summary)):
                atomic_json(destination / f'{stage}_{name}.json', data)
            results[stage] = dict(recomputed=recomputed, heldout=heldout, splits=len(splits))
    with ZipFile(destination / 'runs.zip') as archive:
        assert archive.testzip() is None
    atomic_json(destination / 'audit.json', results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    audit(args.source, args.destination)

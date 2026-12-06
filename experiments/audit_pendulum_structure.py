"""Recompute saved objectives and assemble the reproducibility archive."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from run_pendulum_structure import (
    BUDGET, N_INIT, ROOT, STUDIES, BalancedPendulum, atomic_json, get_problem, np, summarize,
)


def audit(source, destination):
    results = {}
    trace_files = []
    for study, (first, count, methods) in STUDIES.items():
        folder = source / study
        splits = range(first, first + count)
        manifest_path = folder / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        assert manifest['splits'] == list(splits) and manifest['methods'] == list(methods)
        for name, digest in manifest['hashes'].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
        trace_files.append(manifest_path)
        values, held_out, rows = 0, 0, []
        for split in splits:
            path = folder / f'{split}.json'
            row = json.loads(path.read_text())
            rows.append(row)
            trace_files.append(path)
            if study == 'decisions':
                upstream = source / 'symmetry' / path.name
                assert hashlib.sha256(upstream.read_bytes()).hexdigest() == manifest['upstream_hashes'][str(split)]
                data = json.loads(upstream.read_text())['tt']
                assert row['incumbent'] == min(data['y'][:20])
                truth = BalancedPendulum(split).score(np.array(row['X']))
                np.testing.assert_allclose(truth, row['truth'], rtol=0, atol=1e-7)
                for pick in row['methods'].values():
                    np.testing.assert_allclose(truth[pick['picked']], pick['actual'], rtol=0, atol=1e-7)
                values += len(truth)
                continue
            levy = study == 'beta_levy'
            problem = get_problem('levy', 10) if levy else BalancedPendulum(split)
            X = np.array([row[m]['X'] for m in methods])
            y = np.array([row[m]['y'] for m in methods])
            design = np.array([row[m]['design'] for m in methods])
            assert X.shape == (len(methods), BUDGET, problem.d) and ((0 <= X) & (X <= 1)).all()
            np.testing.assert_array_equal(design, np.broadcast_to(design[0], design.shape))
            np.testing.assert_array_equal(y[:, :N_INIT], np.broadcast_to(y[0, :N_INIT], (len(methods), N_INIT)))
            flat = X.reshape(-1, problem.d)
            recalculated = problem(flat) if levy else problem.score(flat)
            np.testing.assert_allclose(recalculated, y.ravel(), rtol=0, atol=1e-7)
            values += len(flat)
            test = y.min(axis=1) if levy else problem.score(X[np.arange(len(methods)), y.argmin(axis=1)], test=True)
            np.testing.assert_allclose(test, [row[m]['test'] for m in methods], rtol=0, atol=1e-7)
            held_out += 0 if levy else len(test)
        summary_path = folder / 'summary.json'
        assert summarize(study, rows) == json.loads(summary_path.read_text())
        results[study] = dict(objective_values=values, held_out_values=held_out, split_count=count)
        for path in (manifest_path, summary_path):
            atomic_json(destination / f'{study}_{path.name}', json.loads(path.read_text()))
    atomic_json(destination / 'audit.json', results)
    with ZipFile(destination / 'runs.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for path in trace_files:
            archive.write(path, path.relative_to(source))
    with ZipFile(destination / 'runs.zip') as archive:
        assert archive.testzip() is None
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    audit(args.source, args.destination)

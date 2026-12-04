"""Verify exact graph ranks, rescore both series and collect their raw records."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import run_coupling_study as structure
import run_coupling_controls as controls
import run_residual_control as transfer

np = structure.np


def verify_ranks():
    natural = np.arange(10)
    blocked = np.r_[natural[::2], natural[1::2]]
    for edges, strength in structure.CONDITIONS.values():
        target = structure.CoupledLoss(structure.SPLITS[0], edges, strength)
        grid = np.column_stack([u.ravel() for u in np.meshgrid(*([(.125, .5, .875)] * 10), indexing='ij')])
        values = target(grid).reshape((3,) * 10)
        for order in (natural, blocked):
            expected = target.ranks(order)
            actual = []
            tensor = values.transpose(order)
            for cut in range(1, 10):
                matrix = tensor.reshape(3**cut, -1)
                s = np.linalg.svd(matrix, compute_uv=False)
                actual.append(int(np.count_nonzero(s > s[0] * 1e-10)))
            assert actual == expected, (edges, strength, actual, expected)


def audit_structure(folder):
    observations = 0
    for condition, cfg in structure.CONDITIONS.items():
        for s in structure.SPLITS:
            row = json.loads((folder / f'{condition}_{s}.json').read_text())
            f = structure.CoupledLoss(s, *cfg)
            assert row['optimum'] == f.optimum.tolist() and row['scale'] == f.scale.tolist()
            initial = np.asarray(row['results']['sobol']['X'])[:structure.N_INIT]
            for r in row['results'].values():
                X = np.asarray(r['X'])
                assert X.shape == (structure.BUDGET, f.d) and ((0 <= X) & (X <= 1)).all()
                np.testing.assert_array_equal(X[:structure.N_INIT], initial)
                np.testing.assert_allclose(f(X), r['y'], atol=1e-14, rtol=0.)
                observations += len(X)
    assert structure.summarize(folder) == json.loads((folder / 'summary.json').read_text())
    return observations


def audit_residual(folder):
    observations = 0
    references = 0
    for s in transfer.SPLITS:
        row = json.loads((folder / f'{s}.json').read_text())
        plant, estimate = transfer.draw(s), row['identified_model']
        train, test = np.asarray(row['train_states']), np.asarray(row['test_states'])
        assert vars(plant) == row['plant'] and transfer.identify(plant, s) == estimate
        initial = np.asarray(row['results']['sobol']['X'])[:structure.N_INIT]
        for r in row['results'].values():
            X, y = np.asarray(r['X']), np.asarray(r['y'])
            assert X.shape == (structure.BUDGET, 6) and ((0 <= X) & (X <= 1)).all()
            np.testing.assert_array_equal(X[:structure.N_INIT], initial)
            np.testing.assert_allclose(transfer.loss(plant, estimate, X, train), y, atol=1e-7, rtol=0.)
            np.testing.assert_allclose(transfer.loss(plant, estimate, X[[y.argmin()]], test)[0],
                                       r['test'], atol=1e-7, rtol=0.)
            observations += len(X)
        for name, config in (('nominal', dict(gravity=10., damping=0.)), ('identified', estimate),
                             ('oracle_g_damping', dict(gravity=plant.g, damping=plant.viscous))):
            np.testing.assert_allclose(transfer.loss(plant, config, np.full((1, 6), .5), test)[0],
                                       row['references'][name], atol=1e-7, rtol=0.)
            references += 1
    assert transfer.summarize(folder) == json.loads((folder / 'summary.json').read_text())
    return observations, references


def audit_controls(source, folder):
    observations = 0
    hashes = json.loads((folder / 'manifest.json').read_text())['source_hashes']
    for name, cfg in structure.CONDITIONS.items():
        for split in structure.SPLITS:
            path = f'{name}_{split}.json'
            raw = (source / path).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == hashes[path]
            old = json.loads(raw)
            row = json.loads((folder / path).read_text())
            design = np.array(old['results']['sobol']['X'])[:structure.N_INIT]
            f = structure.CoupledLoss(split, *cfg)
            for r in row['results'].values():
                X = np.asarray(r['X'])
                np.testing.assert_array_equal(X[:structure.N_INIT], design)
                np.testing.assert_allclose(f(X), r['y'], atol=1e-14, rtol=0.)
                observations += len(X)
    assert controls.summarize(source, folder) == json.loads((folder / 'summary.json').read_text())
    return observations


def collect(source, destination, name):
    manifest = json.loads((source / 'manifest.json').read_text())
    for path, digest in manifest['hashes'].items():
        assert hashlib.sha256((structure.ROOT / path).read_bytes()).hexdigest() == digest, path
    for f in ('manifest.json', 'summary.json'):
        (destination / f'{name}_{f}').write_bytes((source / f).read_bytes())
    path = destination / f'{name}_runs.zip'
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as out:
        for p in sorted(source.glob('*.json')):
            out.write(p, p.name)
    with ZipFile(path) as ar:
        assert ar.testzip() is None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('structure', type=Path)
    parser.add_argument('transfer', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--controls', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    verify_ranks()
    obs = audit_structure(args.structure)
    obs_residual, refs = audit_residual(args.transfer)
    collect(args.structure, args.destination, 'coupling')
    collect(args.transfer, args.destination, 'residual')
    data = dict(graph_ranks_checks='pass', structure_objective_values=obs,
                control_objective_values=obs_residual, control_held_out_values=len(transfer.SPLITS)*len(transfer.METHODS),
                control_reference_values=refs)
    if args.controls is not None:
        data['quadratic_controls_objective_values'] = audit_controls(args.structure, args.controls)
        collect(args.controls, args.destination, 'coupling_controls')
    structure.atomic_json(args.destination / 'audit.json', data)
    print(json.dumps(data, indent=2))

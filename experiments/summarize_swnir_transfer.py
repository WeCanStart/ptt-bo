"""Verify and summarize the frozen SW-NIR transfer protocol."""

import argparse
from collections import defaultdict
import json
from math import prod
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from summarize_tensor_completion import load_runs, paired


TT = 'vi+additive+post0.15+sm1+decouple'
NO_SMOOTH = 'vi+additive+post0.15+decouple'
ARMS = {
    'main': ((TT, 'random'), (TT, 'space-var'), ('sptt', 'random'), ('sptt', 'space-var'),
             (NO_SMOOTH, 'random'), (NO_SMOOTH, 'space-var'), ('constant', 'random'),
             ('gp-mixed', 'space-var')),
    'raw': (('sptt', 'random'), ('sptt', 'space-var')),
    'optimizer': (('vi', 'random'), ('coordinate', 'random')),
}
SOURCE_SHA256 = 'fd8075b1a88905674096777d212d57949f5d1a6a68845430e7ba379fa9c52fc3'


def load_experiment(parent, dataset, first_seed, shape):
    results = {}
    manifests = {}
    paths = []
    seeds = list(range(first_seed, first_seed + 16))
    for name, arms in ARMS.items():
        path = parent / f'active_{dataset.replace("-", "_")}_{name}'
        manifest = json.loads((path / 'manifest.json').read_text())
        runs = load_runs(path)
        expected = {(m, p, s) for m, p in arms for s in seeds}
        matched = name == 'optimizer'
        settings = dict(dataset=dataset, seeds=seeds, rank=3, start=64, budget=320,
                        test_size=1024, pool_size=6000, split='random', raw_target=name == 'raw',
                        steps=375 if matched else 100, update_steps=375 if matched else 7,
                        batch_size=500 if matched else 1, fit_from_scratch=matched,
                        report_objective=matched, data_sha256=SOURCE_SHA256)
        if runs.keys() != expected or any(manifest[k] != v for k, v in settings.items()):
            raise ValueError(f'{path} does not match the declared panels')
        results[name], manifests[name] = runs, manifest
        paths.append(path)
    verify_panels(results, shape, dataset)
    return results, manifests, paths


def verify_panels(results, shape, dataset):
    n_cells = prod(shape)
    for label, runs in results.items():
        for (_, policy, seed), run in runs.items():
            ref = results['main'][TT, 'random', seed]
            history = run['history']
            indexes = set(history + run['test'])
            if (run['dataset'] != dataset or run['shape'] != shape or run['axis_order'] != [2, 0, 1]
                    or len(history) != 320 or len(run['test']) != 1024
                    or len(indexes) != 1344 or min(indexes) < 0 or max(indexes) >= n_cells
                    or run['test'] != ref['test'] or history[:64] != ref['history'][:64]
                    or set(run['checkpoints']) != {'64', '128', '224', '320'}):
                raise ValueError(f'mismatched test, start, or budget in {label}, seed {seed}')
            if policy == 'random' and history != ref['history']:
                raise ValueError(f'mismatched exposure on the passive arm, seed {seed}')
            normalization = (run['location'], run['scale'])
            expected = (0., 1.) if label == 'raw' else (ref['location'], ref['scale'])
            if normalization != expected:
                raise ValueError(f'mismatched input scale in {label}, seed {seed}')


def table(runs):
    groups = defaultdict(list)
    for (model, policy, _), row in runs.items():
        groups[model, policy].append(row)
    rows = []
    for (model, policy), values in sorted(groups.items()):
        stages = {}
        for n in ('64', '128', '224', '320'):
            part = [r['checkpoints'][n] for r in values]
            stages[n] = dict(relative=median(r['relative'] for r in part),
                             rmse=median(r['rmse'] for r in part),
                             median_seconds=median(sum(r['times'].values()) for r in part))
            if 'training_objective' in part[0]:
                stages[n]['negative_elbo_up_to_constant'] = median(
                    r['training_objective']['negative_elbo_up_to_constant'] for r in part)
        rows.append(dict(model=model, policy=policy, n=len(values), checkpoints=stages))
    return rows


def analyze(data):
    main = data['main']
    targets = [((TT, 'random'), ('sptt', 'random')), ((TT, 'space-var'), ('sptt', 'space-var')),
               ((TT, 'random'), (NO_SMOOTH, 'random'))]
    primary = [paired(main, left, right, 320) for left, right in targets]
    running = 0.
    for i, row in enumerate(sorted(primary, key=lambda x: x['p'])):
        running = max(running, min(1., (len(primary) - i) * row['p']))
        row['p_holm'] = running
    both = main | {('raw-sptt', policy, seed): value for (_, policy, seed), value in data['raw'].items()}
    controls = [paired(both, (TT, p), ('raw-sptt', p), 320) for p in ('random', 'space-var')]
    controls += [paired(main, (TT, 'space-var'), (g, 'space-var'), 320)
                 for g in (NO_SMOOTH, 'gp-mixed')]
    controls += [paired(main, (TT, 'space-var'), ref, 320)
                 for ref in ((TT, 'random'), ('constant', 'random'))]
    controls.append(paired(data['optimizer'], ('vi', 'random'), ('coordinate', 'random'), 320))
    return dict(primary=primary, exploratory=controls,
                tables={name: table(runs) for name, runs in data.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data, manifests, paths = load_experiment(args.runs_root, 'swnir-spectra', 266, [301, 240, 8])
    pilot, pilot_manifests, pilot_paths = load_experiment(args.runs_root, 'swnir', 250, [301, 241, 8])
    summary = analyze(data)
    summary['manifests'] = manifests
    summary['n_runs'] = sum(map(len, data.values()))
    summary['raw_array_pilot'] = dict(tables={name: table(runs) for name, runs in pilot.items()},
                                      manifests=pilot_manifests, n_runs=sum(map(len, pilot.values())))
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output / 'runs.tmp'
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths + pilot_paths:
            for file in sorted(path.glob('*.json')):
                archive.write(file, file.relative_to(args.runs_root))
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('archive validation failed')
    temp_summary = args.output / 'summary.tmp'
    temp_summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output / 'runs.zip')
    temp_summary.replace(args.output / 'summary.json')
    for name, records in summary['tables'].items():
        for row in records:
            print(name, row['model'], row['policy'], row['checkpoints']['320'])
    for row in summary['primary'] + summary['exploratory']:
        print(row)
    print(summary['n_runs'], 'verified SW-NIR spectra runs and',
          summary['raw_array_pilot']['n_runs'], 'raw-array pilot runs')


if __name__ == '__main__':
    main()

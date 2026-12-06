"""Verify transfer panels, summarize all runs, and archive the original trajectories."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from run_completion_transfer import (BUDGETS, CHECK_SEEDS, CODE, FAMILIES, REAL_SEEDS, TUNE_SEEDS,
                                     checksum, coordinates, indices_for, read_json, write_json)
from summarize_completion_followup import holm, ratio


def quantiles(values):
    return np.quantile(values, [0.25, 0.5, 0.75]).tolist()


def phase(root, name):
    folder = root / name
    manifest = read_json(folder / 'manifest.json')
    expected = {(dataset, seed, group, index, count)
                for dataset in manifest['names'] for seed in manifest['seeds']
                for group, arms in manifest['models'].items()
                for index in range(len(arms)) for count in manifest['anchors']}
    runs = {}
    for path in folder.glob('*.json'):
        if path.name == 'manifest.json':
            continue
        run = read_json(path)
        name, seed, group, count = (run[key] for key in ('dataset', 'seed', 'group', 'anchors'))
        arm = [run['method'], run['rank']]
        i = manifest['models'][group].index(arm)
        key = (name, seed, group, i, count)
        if key in runs:
            raise ValueError(f'Duplicate {path}')
        runs[key] = run
        if run['phase_split'] != manifest['split'] or list(map(int, run['checkpoints'])) != manifest['budgets']:
            raise ValueError(f'Mismatched split or budgets in {path}')
    if expected != runs.keys():
        raise ValueError(f'{folder}: expected {len(expected)} runs, found {len(runs)}')
    for (name, seed, group, i, count), run in runs.items():
        # Compare observation histories and the hidden test for every method, not just mask sizes.
        reference = runs[name, seed, 'tt', 0, count]
        if any(run[key] != reference[key] for key in ('history', 'test', 'location', 'scale')):
            raise ValueError(f'Different observations in {name}, {seed}, {group}, {i}, {count}')
        if group == 'tt':
            shape = tuple(run['shape'])
            axis = next((j for j in range(len(shape)) if j not in run['ordered']), 0)
            if manifest['split'] == 'shift':
                axis = run['ordered'][0]
            history, test, extra = indices_for(shape, seed, manifest['budgets'][-1],
                                               manifest['split'], axis, count)
            if run['history'] != history.tolist() or run['test'] != test.tolist():
                raise ValueError(f'Mask differs from the declared generator: {name}, {seed}, {count}')
            if manifest['split'] == 'series':
                series = coordinates(history, shape)[:, axis]
                if (series == extra).sum() != count or run['held_out'] != extra:
                    raise ValueError(f'Incorrect number of anchors: {name}, {seed}, {count}')
    return manifest, runs


def regroup(manifest, runs):
    out = {}
    for dataset in manifest['names']:
        groups = out.setdefault(dataset, {})
        for group in manifest['models']:
            records = [runs[dataset, seed, group, 0, 0] for seed in manifest['seeds']]
            groups[group] = {}
            for budget in manifest['budgets']:
                at_budget = [row['checkpoints'][str(budget)] for row in records]
                fields = {}
                for field in ('relative', 'fit_wall', 'fit_cpu', 'predict_wall', 'rss', 'peak'):
                    values = [row[field] for row in at_budget if row[field] is not None]
                    fields[field] = quantiles(values) if values else None
                groups[group][str(budget)] = fields
    return out


def comparisons(manifest, runs):
    out = {}
    for dataset in manifest['names']:
        tests = []
        for budget in (320, 1000):
            errors = {group: [runs[dataset, seed, group, 0, 0]['checkpoints'][str(budget)]['relative']
                              for seed in manifest['seeds']]
                      for group in manifest['models']}
            if not np.allclose(errors['tt'], errors['tt-mean'], atol=1e-12, rtol=0):
                raise ValueError(f'Decoupled and mean-only TT differ: {dataset}, {budget}')
            for group in ('sptt', 'linked', 'gp', 'basis', 'tt-no-penalty'):
                test = ratio(errors['tt'], errors[group])
                tests.append(dict(test, budget=budget, competitor=group))
        out[dataset] = holm(tests)
    return out


def held_out_series(manifest, runs):
    out = {}
    for dataset in manifest['names']:
        out[dataset] = {}
        for group in manifest['models']:
            errors = {
                count: [runs[dataset, seed, group, 0, count]['checkpoints']['320']['relative']
                        for seed in manifest['seeds']] for count in manifest['anchors']}
            # Compare anchor counts on exactly the same held-out test.
            for seed in manifest['seeds']:
                test = runs[dataset, seed, group, 0, 0]['test']
                if any(runs[dataset, seed, group, 0, count]['test'] != test for count in errors):
                    raise ValueError(f'{dataset}, {seed}: test set changed with anchor count')
            out[dataset][group] = dict(errors={count: quantiles(v) for count, v in errors.items()},
                                       ratio_8_to_0=ratio(errors[8], errors[0]))
    return out


def intervals(manifest, runs):
    out = {}
    for dataset in manifest['names']:
        records = [runs[dataset, seed, 'tt', 0, 0]['calibration'] for seed in manifest['seeds']]
        methods = list(records[0]['methods'])
        summary = {method: {} for method in methods}
        for method in methods:
            for field in records[0]['methods'][method]:
                values = [r['methods'][method][field] for r in records]
                finite = [v for v in values if v is not None]
                summary[method][field] = dict(quartiles=quantiles(finite) if finite else None,
                                               count=len(finite))
        differences = {field: quantiles([r['methods']['0.9-weighted'][field]
                                         - r['methods']['0.9-unweighted'][field] for r in records])
                       for field in ('coverage', 'coverage_rare', 'coverage_common')}
        out[dataset] = dict(n_cal=quantiles([r['n_cal'] for r in records]),
                            n_rare_cal=quantiles([r['n_rare_cal'] for r in records]),
                            methods=summary, paired_changes_90=differences)
    return out


def ttc_panel(root, panel, reference):
    folder = root / panel
    manifest = read_json(folder / 'manifest.json')
    out = {}
    for dataset in manifest['names']:
        for budget in manifest['budgets']:
            errors, times, failures = [], [], []
            refs = []
            for seed in manifest['seeds']:
                row = read_json(folder / f'{dataset}_{seed}_{budget}.json')
                ref = reference[dataset, seed, 'tt', 0, 0]
                if (row['history'] != ref['history'][:budget] or row['test'] != ref['test']
                        or row['location'] != ref['location'] or row['scale'] != ref['scale']):
                    raise ValueError(f'TTC-TV observations differ: {dataset}, {seed}, {budget}')
                if row['status'] != 'ok':
                    if row['status'] != 'timeout':
                        raise ValueError(f'Unknown TTC-TV status: {row["status"]}')
                    failures.append(seed)
                    continue
                estimate, = row['runs']
                errors.append(estimate['relative'])
                times.append(row['wall'])
                refs.append(ref['checkpoints'][str(budget)]['relative'])
            out.setdefault(dataset, {})[str(budget)] = dict(
                tt_median_matched=float(np.median(refs)) if refs else None,
                ttc_quartiles=quantiles(errors) if errors else None,
                wall_quartiles=quantiles(times) if times else None,
                ratio=ratio(refs, errors) if len(errors) >= 2 else None,
                timeouts=failures, n_success=len(errors))
    return out


def gp_refit_panel(root, runs):
    results = {}
    for dataset in ('flow', 'indian-pines'):
        full, capped, tt = [], [], []
        for seed in REAL_SEEDS[:4]:
            row = read_json(root / 'gp_full_refit' / f'{dataset}_{seed}_gp_0.json')
            ref = runs[dataset, seed, 'gp', 0, 0]
            if (row['kernel_refit'] != 'all_budgets'
                    or any(row[key] != ref[key] for key in ('method', 'history', 'test', 'location', 'scale'))):
                raise ValueError(f'GP full-refit diagnostic changed inputs: {dataset}, {seed}')
            np.testing.assert_allclose(
                [row['checkpoints'][str(n)]['relative'] for n in BUDGETS[:5]],
                [ref['checkpoints'][str(n)]['relative'] for n in BUDGETS[:5]], rtol=1e-9)
            full.append(row['checkpoints']['1000']['relative'])
            capped.append(ref['checkpoints']['1000']['relative'])
            tt.append(runs[dataset, seed, 'tt', 0, 0]['checkpoints']['1000']['relative'])
        results[dataset] = dict(full=quantiles(full), capped=quantiles(capped), tt=quantiles(tt),
                                paired_ratio=ratio(full, capped))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.runs_root
    tune, _ = phase(root, 'tune')
    check, check_runs = phase(root, 'check')
    real, real_runs = phase(root, 'real')
    anchor, anchor_runs = phase(root, 'anchors')
    shift, shift_runs = phase(root, 'shift')
    cost, cost_runs = phase(root, 'cost')
    assert tuple(tune['seeds']) == TUNE_SEEDS and tuple(check['seeds']) == CHECK_SEEDS
    assert tuple(real['seeds']) == REAL_SEEDS and tuple(real['budgets']) == BUDGETS
    assert tuple(tune['names']) == tuple(check['names']) == FAMILIES
    frozen_path = root / 'frozen.json'
    lock = read_json(frozen_path)
    expected = {group: [arm] for group, arm in lock['selected'].items()}
    if lock['manifest_sha256'] != checksum(root / 'tune' / 'manifest.json'):
        raise ValueError('Frozen configuration points to a different tuning manifest')
    for manifest in (check, real, anchor, shift, cost):
        if (manifest['lock'] != checksum(frozen_path)
                or any(arms != expected[group] for group, arms in manifest['models'].items())
                or any(tune['code'][path] != manifest['code'][path] for path in CODE)):
            raise ValueError('Evaluation did not use the code and configurations frozen at tuning')
    for (dataset, seed, group, i, count), row in cost_runs.items():
        ref = real_runs[dataset, seed, group, i, count]
        if (row['history'], row['test']) != (ref['history'], ref['test']):
            raise ValueError('Timing replay used a different mask')
        np.testing.assert_allclose([m['relative'] for m in row['checkpoints'].values()],
                                   [m['relative'] for m in ref['checkpoints'].values()], rtol=1e-9)
    summary = dict(frozen=lock, frozen_ttc=read_json(root / 'frozen_ttc.json'),
                   synthetic=regroup(check, check_runs), real=regroup(real, real_runs),
                   comparisons=comparisons(real, real_runs), anchors=held_out_series(anchor, anchor_runs),
                   intervals=intervals(shift, shift_runs), isolated_cost=regroup(cost, cost_runs),
                   ttc_real=ttc_panel(root, 'ttc-real', real_runs),
                   ttc_synthetic=ttc_panel(root, 'ttc-check', check_runs),
                   gp_full_refit=gp_refit_panel(root, real_runs),
                   inputs=real['inputs'])
    args.output.mkdir(parents=True, exist_ok=True)
    archive_path = args.output / 'runs.tmp'
    phases = ('tune', 'check', 'real', 'anchors', 'shift', 'cost', 'gp_full_refit',
              'ttc-tune', 'ttc-check', 'ttc-real')
    with ZipFile(archive_path, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        records = [path for phase_name in phases for path in sorted((root / phase_name).glob('*.json'))]
        for path in records + [frozen_path, root / 'frozen_ttc.json']:
            archive.write(path, path.relative_to(root))
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Transfer archive did not pass its integrity check')
    archive_path.replace(args.output / 'runs.zip')
    write_json(args.output / 'summary.json', summary)
    print('Verified and summarized transfer, calibration, anchors, TTC-TV and isolated cost.')


if __name__ == '__main__':
    main()

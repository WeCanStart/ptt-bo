"""Analyze paired acquisition controls and equal-budget interval calibration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from summarize_tensor_completion import load_runs, paired, signflip_p


def _holm(rows):
    corrected = 0.
    for i, row in enumerate(sorted(rows, key=lambda x: x['p'])):
        corrected = max(corrected, min(1., (len(rows) - i) * row['p']))
        row['p_holm'] = corrected


def _endpoint(run):
    return run['checkpoints'][max(run['checkpoints'], key=int)]


def _ratio(left, right):
    values = np.log(np.maximum(left, 1e-12) / np.maximum(right, 1e-12))
    rng = np.random.default_rng(501)
    sample = rng.choice(values, size=(10000, len(values))).mean(axis=1)
    return dict(n=len(values), ratio=float(np.exp(values.mean())),
                ci95=np.exp(np.quantile(sample, [0.025, 0.975])).tolist(),
                wins=int((values < 0).sum()), p=signflip_p(values, rng))


def _check_panels(acquired, full):
    if (acquired['test'] != full['test'] or acquired['calibration'] != full['calibration']
            or acquired['history'] != full['history'][:len(acquired['history'])]):
        raise ValueError(f"mismatched evaluation panels for seed {acquired['seed']}")
    for run in (acquired, full):
        union = [*run['test'], *run['history'], *run['calibration']]
        if len(union) != len(set(union)):
            raise ValueError(f"overlapping observations and holdout for seed {run['seed']}")


def summarize(calibrated, full):
    methods = set(m for m, _, _ in calibrated)
    if len(methods) != 1:
        raise ValueError('expected one fixed model in each diagnostic suite')
    method = methods.pop()
    controls = ('random', 'maximin', 'space-shuffled', 'space-count', 'space-slope')
    comparisons = [paired(calibrated, (method, 'space-var'), (method, policy), None)
                   for policy in controls]
    if any(row is None for row in comparisons):
        raise ValueError('a requested control has no paired runs')
    _holm(comparisons)
    acquired = {s: r for (_, p, s), r in calibrated.items() if p == 'space-var'}
    baseline = {s: r for (_, p, s), r in full.items() if p == 'space-var'}
    if set(acquired) != set(baseline):
        raise ValueError('different panels for interval comparison')
    for seed, run in acquired.items():
        _check_panels(run, baseline[seed])
    seeds = sorted(acquired)
    final = [_endpoint(acquired[s]) for s in seeds]
    full_final = [_endpoint(baseline[s]) for s in seeds]
    if [r['observation_budget'] for r in final] != [r['observation_budget'] for r in full_final]:
        raise ValueError('different observation budgets for interval comparison')

    learning = defaultdict(list)
    for (_, policy, _), r in calibrated.items():
        for n, metric in r['checkpoints'].items():
            learning[policy, int(n)].append(metric['relative'])
    curves = [dict(policy=policy, fitting_budget=n, n=len(values), relative_error=median(values))
              for (policy, n), values in sorted(learning.items())]
    intervals = {}
    for level in ('0.9', '0.95'):
        values = {key: [r['calibration'][level][key] for r in final]
                  for key in ('gaussian', 'constant', 'tt_sd', 'distance', 'combined')}
        values['full_gaussian'] = [r['gaussian_intervals'][level] for r in full_final]
        rows = {name: {metric: median(r[metric] for r in observations)
                       for metric in ('coverage', 'width', 'interval_score')}
                for name, observations in values.items()}
        comparisons_interval = []
        for left, right in [('tt_sd', 'constant'), ('combined', 'distance'),
                            ('constant', 'full_gaussian'), ('tt_sd', 'full_gaussian'),
                            ('combined', 'full_gaussian')]:
            a, b = ([r['interval_score'] for r in values[k]] for k in (left, right))
            comparisons_interval.append(dict(left=left, right=right, **_ratio(a, b)))
        _holm(comparisons_interval)
        intervals[level] = dict(metrics=rows, comparisons=comparisons_interval)
    diagnostics = {}
    for key in final[0]['calibration']['score_diagnostics']:
        usable = [r['calibration']['score_diagnostics'][key] for r in final
                  if r['calibration']['score_diagnostics'][key] is not None]
        diagnostics[key] = median(usable) if usable else None
    withheld, used = ([r['relative'] for r in group] for group in (final, full_final))
    return dict(acquisition_curves=curves, acquisition_comparisons=comparisons,
                observation_budget=final[0]['observation_budget'], interval_metrics=intervals,
                score_diagnostics=diagnostics, fitting_cost_of_calibration=dict(
                    median_calibrated_error=median(withheld), median_full_error=median(used),
                    **_ratio(withheld, used)))


def smaller_reserve(calibrated, small, full):
    results = {}
    panels = ({k: r for k, r in collection.items() if k[1] == 'space-var'}
              for collection in (calibrated, small, full))
    forty, twenty, zero = panels
    if not set(forty) == set(twenty) == set(zero):
        raise ValueError('different panels for calibration budgets')
    for key, candidate in twenty.items():
        _check_panels(candidate, zero[key])
        _check_panels(forty[key], candidate)
        assert _endpoint(candidate)['observation_budget'] == _endpoint(zero[key])['observation_budget']
    ordered = sorted(twenty)
    endpoints = {n: [_endpoint(p[key]) for key in ordered]
                 for n, p in ((0, zero), (20, twenty), (40, forty))}
    result = {str(n): {'relative_error': median(r['relative'] for r in rows), 'intervals': {}}
              for n, rows in endpoints.items()}
    for level in ('0.9', '0.95'):
        selected = {}
        for n, rows in endpoints.items():
            obs = [r['calibration'][level]['tt_sd'] if n else r['gaussian_intervals'][level] for r in rows]
            result[str(n)]['intervals'][level] = {
                m: median(r[m] for r in obs) for m in ('coverage', 'width', 'interval_score')}
            selected[n] = [r['interval_score'] for r in obs]
        results[level] = dict(twenty_vs_full=_ratio(selected[20], selected[0]),
                              twenty_vs_forty=_ratio(selected[20], selected[40]))
    return dict(budgets=result, interval_score_comparisons=results,
                point_error_twenty_vs_full=_ratio([r['relative'] for r in endpoints[20]],
                                                  [r['relative'] for r in endpoints[0]]))


def compare_replays(replays, baseline):
    baseline = {seed: r for (_, policy, seed), r in baseline.items() if policy == 'space-var'}
    rows = []
    tests = []
    for suite, runs in replays.items():
        groups = defaultdict(dict)
        for (model, _, seed), run in runs.items():
            groups[model][seed] = run
        for model, observations in groups.items():
            seeds = sorted(observations)
            for seed in seeds:
                _check_panels(observations[seed], baseline[seed])
                assert len(observations[seed]['history']) == len(baseline[seed]['history'])
            final = [_endpoint(observations[s])['relative'] for s in seeds]
            reference = [_endpoint(baseline[s])['relative'] for s in seeds]
            checkpoints = {n: median(r['checkpoints'][n]['relative'] for r in observations.values())
                           for n in observations[seeds[0]]['checkpoints']}
            entry = dict(suite=suite, model=model, n=len(seeds), errors=checkpoints)
            before = '344'
            if before in checkpoints:
                earlier = [observations[s]['checkpoints'][before]['relative'] for s in seeds]
                entry['late_change'] = _ratio(final, earlier)
            rows.append(entry)
            if not np.allclose(final, reference, rtol=0., atol=1e-12):
                tests.append(dict(suite=suite, model=model, **_ratio(final, reference)))
    _holm(tests)
    return dict(rows=rows, against_reference=tests)


def compare_active_models(panels, families):
    groups = defaultdict(list)
    combined = {}
    for suite, runs in panels.items():
        for (model, policy, seed), run in runs.items():
            groups[suite, model].append(run)
            combined[f'{suite}/{model}', policy, seed] = run
    comparisons = []
    for family, pairs in families.items():
        rows = [paired(combined, (a, 'space-var'), (b, 'space-var'), None) for a, b in pairs]
        if any(row is None for row in rows):
            raise ValueError(f'{family} has incomplete pairs')
        _holm(rows)
        comparisons.extend(dict(family=family, **row) for row in rows)
    scores = []
    for (suite, model), group in groups.items():
        checkpoints = sorted(group[0]['checkpoints'], key=int)
        scores.append(dict(suite=suite, model=model, n=len(group),
                           errors={n: median(r['checkpoints'][n]['relative'] for r in group)
                                   for n in checkpoints},
                           median_seconds=median(sum(_endpoint(r)['times'].values()) for r in group)))
    return dict(rows=scores, comparisons=comparisons)


def compare_transfer(panels):
    base = 'vi+additive+post0.15+sm1+decouple'
    standard = f'standard/{base}'
    rank5 = f'{standard}+r5'
    variants = (f'{standard}+r8', f'{standard}+r12', f'short/{base}+r5', f'short/{base}+r8')
    return compare_active_models(panels, {
        'screening_winner': [(rank5, standard), (rank5, 'standard/gp-ard')],
        'exploratory': [(name, rank5) for name in variants],
    })


def compare_capacity(panels):
    base = 'vi+additive+post0.15+sm1+decouple'
    variants = [f'{schedule}/{base}+r{rank}' for schedule in ('short', 'standard')
                for rank in (12, 16, 24)]
    return compare_active_models(panels, {
        'higher_rank_vs_gp': [(name, 'short/gp-ard') for name in variants],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', default='flow,amino,carphone')
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    summary = {}
    temporary_archive = output / 'runs.tmp'
    with ZipFile(temporary_archive, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for dataset in args.datasets.split(','):
            dirs = [args.runs_root / f'active_diagnostic_{dataset}_{panel}' for panel in ('cal', 'full')]
            extra = args.runs_root / f'active_diagnostic_{dataset}_cal20'
            replays = sorted(args.runs_root.glob(f'active_diagnostic_{dataset}_replay_*'))
            transfers = sorted(args.runs_root.glob(f'active_diagnostic_{dataset}_transfer_*'))
            capacities = sorted(args.runs_root.glob(f'active_diagnostic_{dataset}_capacity_*'))
            panels = {}
            if extra.exists():
                dirs.append(extra)
            dirs.extend(replays)
            dirs.extend(transfers)
            dirs.extend(capacities)
            for path in dirs:
                manifest = json.loads((path / 'manifest.json').read_text())
                expected = len(manifest['seeds']) * (len(manifest['pairs'].split(',')) if manifest['pairs'] else
                           len(manifest['methods'].split(',')) * len(manifest['policies'].split(',')))
                panels[path] = load_runs(path)
                if len(panels[path]) != expected:
                    raise ValueError(f'{path} does not contain every declared run')
                for file in sorted(path.glob('*.json')):
                    archive.write(file, file.relative_to(args.runs_root))
            cal, full = (panels[path] for path in dirs[:2])
            summary[dataset] = summarize(cal, full)
            if extra in panels:
                summary[dataset]['calibration_budget'] = smaller_reserve(cal, panels[extra], full)
            if replays:
                summary[dataset]['training_replay'] = compare_replays(
                    {path.name.rsplit('_', 1)[-1]: panels[path] for path in replays}, full)
            if transfers:
                summary[dataset]['rank_transfer'] = compare_transfer(
                    {path.name.rsplit('_', 1)[-1]: panels[path] for path in transfers})
            if capacities:
                summary[dataset]['rank_capacity'] = compare_capacity(
                    {path.name.rsplit('_', 1)[-1]: panels[path] for path in capacities})
    with ZipFile(temporary_archive) as archive:
        if archive.testzip() is not None:
            raise ValueError('archive validation failed')
    temporary_summary = output / 'summary.tmp'
    temporary_summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temporary_archive.replace(output / 'runs.zip')
    temporary_summary.replace(output / 'summary.json')
    for dataset, r in summary.items():
        print(dataset, json.dumps(dict(
            acquisition=[(x['right'], round(x['geometric_ratio'], 3), round(x['p_holm'], 4))
                         for x in r['acquisition_comparisons']],
            intervals=r['interval_metrics']['0.9']['metrics'],
            diagnostics=r['score_diagnostics'],
            tradeoff=r['fitting_cost_of_calibration'])), flush=True)


if __name__ == '__main__':
    main()

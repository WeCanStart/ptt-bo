"""Verify and summarize the tensor completion follow-up protocol.

Reads the ``followup_*`` run directories written by ``run_tensor_completion.py``
and ``run_ttc_tv.py`` next to the repository, checks every panel against the
protocol in ``docs/completion_followup_protocol.md``, and writes a machine
readable summary with an archive of the per-run files.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from summarize_tensor_completion import load_runs, paired, signflip_p

TT = 'vi+additive+post0.15+sm1+decouple'
MEAN = 'mean+additive+post0.15+sm1+decouple'
SPTT, CENTERED, LINKED = 'sptt', 'sptt+fiber0', 'sptt+fiber16'
BASIS3, BASIS10, GP = 'basis-linear-32-3', 'basis-linear-32-10', 'gp-mixed'
FREE10 = MEAN + '+r10'
MATCHED_BASIS = {'flow': 'basis-linear-38-5', 'amino': 'basis-linear-35-7', 'swnir': 'basis-linear-31-10'}
R = 'random'
TRANSFER = (SPTT, CENTERED, LINKED, TT, MEAN, BASIS3, BASIS10)
STRUCTURE = (BASIS3, BASIS10, TT, SPTT, CENTERED, LINKED, GP)
TENSORS = {'flow': ('flow', [12, 100, 89], [0, 1, 2]),
           'swnir': ('swnir-spectra', [301, 240, 8], [2, 0, 1]),
           'amino': ('amino', [5, 201, 61], [0, 1, 2])}
BUDGET = 320
BLOCK_AXIS = {'swnir': 1, 'amino': 2}
SERIES_AXIS = {'swnir': 2, 'amino': 0}


def holm(tests):
    tests = [t for t in tests if t]
    running = 0.
    for i, row in enumerate(sorted(tests, key=lambda x: x['p'])):
        running = max(running, min(1., (len(tests) - i) * row['p']))
        row['p_holm'] = running
    return tests


def ratio(errors_a, errors_b):
    """Geometric mean ratio with a paired bootstrap interval and a sign-flip p-value."""
    effect = np.log(np.asarray(errors_a) / np.asarray(errors_b))
    rng = np.random.default_rng(749513)
    boot = np.exp(rng.choice(effect, size=(10_000, len(effect))).mean(axis=1))
    return dict(geometric_ratio=float(np.exp(effect.mean())), ci95=np.quantile(boot, [.025, .975]).tolist(),
                wins=int((effect < 0).sum()), n=len(effect), p=signflip_p(effect, rng))


def verify_run(run, key, split, budget, calibration_count=0):
    dataset, shape, order = TENSORS[key]
    history, test, calibration = (run[k] for k in ('history', 'test', 'calibration'))
    indices = history + test + calibration
    if (run['dataset'], run['shape'], run['axis_order'], run['split']) != (dataset, shape, order, split):
        raise ValueError(f'{key}: different tensor layout or split')
    if (len(history) != budget or len(test) != 1024 or len(calibration) != calibration_count
            or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= np.prod(shape)):
        raise ValueError(f'{key}: different budget or nondisjoint masks')
    if split == 'block':
        axis = BLOCK_AXIS[key]
        block = np.unravel_index(test + calibration, shape)[axis]
        observed = np.unravel_index(history, shape)[axis]
        if np.ptp(block) + 1 != shape[axis] // 5 or np.any((observed >= block.min()) & (observed <= block.max())):
            raise ValueError(f'{key}: training overlaps the blocked axis interval')
    if split == 'series':
        axis = SERIES_AXIS[key]
        held = np.unravel_index(test, shape)[axis]
        observed = np.unravel_index(history, shape)[axis]
        if len(set(held)) != 1 or not np.all(observed[:8] == held[0]) or np.any(observed[8:] == held[0]):
            raise ValueError(f'{key}: held-out series has unexpected anchors')


def panel(root, name, arms, seeds, split):
    key = name.rsplit('_', 1)[-1]
    directory = root / f'followup_{name}'
    runs = load_runs(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    expected = {(m, R, s) for m in arms for s in seeds}
    if runs.keys() != expected:
        raise ValueError(f'{directory}: {len(runs)} runs, expected {len(expected)}')
    if (manifest['seeds'] != seeds or manifest['split'] != split or manifest['budget'] != BUDGET
            or manifest['batch_size'] != 1 or manifest['start'] != 64 or manifest['pool_size'] != 6000):
        raise ValueError(f'{directory}: manifest differs from the protocol')
    reference = {s: r for (m, p, s), r in runs.items() if (m, p) == (TT, R)}
    for (m, _, s), run in runs.items():
        verify_run(run, key, split, BUDGET)
        ref = reference[s]
        if any(run[k] != ref[k] for k in ('test', 'history', 'location', 'scale')):
            raise ValueError(f'{directory}: {m} seed {s} saw different indices than {TT}')
    return runs


def table(runs):
    groups = defaultdict(list)
    for (m, _, _), run in runs.items():
        groups[m].append(run['checkpoints'][str(BUDGET)])
    return {m: dict(n=len(v), relative=median(x['relative'] for x in v), covered=median(x['covered'] for x in v),
                    seconds=median(sum(x['times'].values()) for x in v)) for m, v in sorted(groups.items())}


def compare(runs, pairs):
    """Pairs are (left method, right method, family). Families get their own Holm correction."""
    tests = defaultdict(list)
    for left, right, family in pairs:
        test = paired(runs, (left, R), (right, R), BUDGET)
        test.update(left=left, right=right, family=family)
        tests[family].append(test)
    return [row for family in sorted(tests) for row in holm(tests[family])]


def fixed_mask_series(root, out):
    seeds = list(range(410, 426))
    for key in TENSORS:
        name = f'transfer_{key}'
        runs = panel(root, name, TRANSFER, seeds, 'random')
        out[name] = dict(table=table(runs), comparisons=compare(runs, [
            (LINKED, CENTERED, 'structured-sptt'), (LINKED, SPTT, 'structured-sptt'),
            (BASIS3, MEAN, 'basis'), (BASIS10, MEAN, 'basis'),
            (TT, SPTT, 'exploratory'), (BASIS10, TT, 'exploratory'), (MEAN, TT, 'exploratory')]))


def structured_masks(root, out):
    seeds = list(range(410, 426))
    for kind in ('block', 'series'):
        for key in ('swnir', 'amino'):
            name = f'{kind}_{key}'
            runs = panel(root, name, STRUCTURE, seeds, kind)
            out[name] = dict(table=table(runs), comparisons=compare(runs, [
                (LINKED, CENTERED, 'structured-sptt'), (LINKED, SPTT, 'structured-sptt'),
                (BASIS3, TT, 'basis'), (BASIS10, TT, 'basis'),
                (TT, SPTT, 'exploratory'), (TT, GP, 'exploratory'),
                (BASIS10, GP, 'exploratory')]))


def capacity(root, out):
    seeds = list(range(410, 426))
    for key, basis in MATCHED_BASIS.items():
        name = f'capacity_{key}'
        directory = root / f'followup_{name}'
        runs = load_runs(directory)
        reference = load_runs(root / f'followup_transfer_{key}')
        if runs.keys() != {(m, R, s) for m in (basis, FREE10) for s in seeds}:
            raise ValueError(f'{directory}: incomplete capacity series')
        for (_, _, seed), run in runs.items():
            verify_run(run, key, 'random', BUDGET)
            if any(run[k] != reference[TT, R, seed][k] for k in ('history', 'test', 'location', 'scale')):
                raise ValueError(f'{directory}: mismatched inputs for seed {seed}')
        out[name] = dict(table=table(runs), comparisons=compare(runs | reference, [
            (basis, MEAN, 'capacity'), (BASIS10, FREE10, 'capacity'), (FREE10, MEAN, 'capacity')]))


def selection_and_intervals(root, out):
    arms = ('integrated', 'maximin', 'space-var')
    for key in ('swnir', 'amino'):
        directory = root / f'followup_cal_{key}'
        runs = load_runs(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        expected = {(TT, p, s) for p in arms for s in range(410, 426)}
        if runs.keys() != expected or manifest['split'] != 'block' or manifest['budget'] != 300 \
                or manifest['calibration_reserve'] != 20 or not manifest['calibrate']:
            raise ValueError(f'{directory}: does not match the protocol')
        policies, calibration = {}, {}
        for policy in arms:
            rows = [runs[TT, policy, s]['checkpoints']['300'] for s in range(410, 426)]
            for s in range(410, 426):
                a, b = runs[TT, policy, s], runs[TT, 'maximin', s]
                verify_run(a, key, 'block', 300, 20)
                if (any(a[k] != b[k] for k in ('test', 'calibration', 'location', 'scale'))
                        or a['history'][:64] != b['history'][:64]):
                    raise ValueError(f'{directory}: unpaired policies for seed {s}')
            policies[policy] = dict(relative=median(r['relative'] for r in rows),
                                    seconds=median(sum(r['times'].values()) for r in rows))
            calibration[policy] = {
                scale: dict(coverage=median(r['calibration']['0.9'][scale]['coverage'] for r in rows),
                            width=median(r['calibration']['0.9'][scale]['width'] for r in rows),
                            interval_score=median(r['calibration']['0.9'][scale]['interval_score'] for r in rows))
                for scale in ('gaussian', 'constant', 'tt_sd', 'distance', 'combined')}
            calibration[policy]['sd_error_rank'] = median(
                r['calibration']['score_diagnostics']['sd_error_rank'] for r in rows)
        def errors(policy):
            return [runs[TT, policy, s]['checkpoints']['300']['relative'] for s in range(410, 426)]
        def scores(policy, scale='tt_sd'):
            return [runs[TT, policy, s]['checkpoints']['300']['calibration']['0.9'][scale]['interval_score']
                    for s in range(410, 426)]
        comparisons = []
        for left, right in (('space-var', 'maximin'), ('space-var', 'integrated'), ('integrated', 'maximin')):
            comparisons.append(dict(left=left, right=right, error=ratio(errors(left), errors(right)),
                                    interval_score=ratio(scores(left), scores(right))))
        holm(row['error'] for row in comparisons)
        out[f'cal_{key}'] = dict(policies=policies, calibration=calibration, policy_comparisons=comparisons,
                                 scale_comparisons={policy: ratio(scores(policy), scores(policy, 'distance'))
                                                    for policy in arms})


def stream(root, out):
    methods = (TT, SPTT, 'post', 'bass')
    reference = load_runs(root / 'followup_transfer_swnir')
    for batch in (1, 8, 32):
        directory = root / f'followup_stream_b{batch}'
        runs = load_runs(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        if (runs.keys() != {(m, R, s) for m in methods for s in range(410, 414)} or
                (manifest['batch_size'], manifest['history_limit'], manifest['fresh_process_memory'],
                 manifest['workers']) != (batch, 0, True, 1)):
            raise ValueError(f'{directory}: does not match the protocol')
        for (_, _, seed), run in runs.items():
            verify_run(run, 'swnir', 'random', BUDGET)
            if any(run[k] != reference[TT, R, seed][k] for k in ('history', 'test')):
                raise ValueError(f'{directory}: incompatible stream for seed {seed}')
        rows = {}
        for m in methods:
            values = [runs[m, R, s]['checkpoints'][str(BUDGET)] for s in range(410, 414)]
            resources = [v['resources'] for v in values]
            if any(r['max_fit_entries'] != (BUDGET if m == TT else 64) for r in resources):
                raise ValueError(f'{directory}: unexpected fit input size')
            rows[m] = dict(relative=median(v['relative'] for v in values),
                           fit_seconds=median(v['times']['fit'] for v in values),
                           peak_rss_bytes=median(r['peak_rss_bytes'] for r in resources),
                           max_fit_entries=max(r['max_fit_entries'] for r in resources))
        out[f'stream_b{batch}'] = rows
    directory = root / 'followup_stream_history64'
    runs = load_runs(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if (runs.keys() != {(TT, R, s) for s in range(410, 414)} or
            (manifest['batch_size'], manifest['history_limit'], manifest['fresh_process_memory'],
             manifest['workers']) != (1, 64, True, 1)):
        raise ValueError(f'{directory}: does not match the protocol')
    for (_, _, seed), run in runs.items():
        verify_run(run, 'swnir', 'random', BUDGET)
        if any(run[k] != reference[TT, R, seed][k] for k in ('history', 'test')):
            raise ValueError(f'{directory}: incompatible stream for seed {seed}')
    values = [runs[TT, R, s]['checkpoints'][str(BUDGET)] for s in range(410, 414)]
    if any(v['resources']['max_fit_entries'] != 64 for v in values):
        raise ValueError(f'{directory}: history limit was not enforced')
    out['stream_history64'] = dict(
        relative=median(v['relative'] for v in values), fit_seconds=median(v['times']['fit'] for v in values),
        peak_rss_bytes=median(v['resources']['peak_rss_bytes'] for v in values),
        max_fit_entries=max(v['resources']['max_fit_entries'] for v in values))


def tuning(root, out):
    directory = root / 'followup_tune_flow'
    runs = load_runs(directory)
    arms = (SPTT, 'sptt+fiber0', 'sptt+fiber1', LINKED, 'sptt+fiber256', 'sptt+fiber4096',
            BASIS3, 'basis-cosine-32-3', MEAN)
    if runs.keys() != {(m, R, s) for m in arms for s in range(380, 388)}:
        raise ValueError(f'{directory}: does not match the protocol')
    out['tune_flow'] = {
        m: float(np.exp(np.mean([np.log(runs[m, R, s]['checkpoints'][str(BUDGET)]['relative'])
                                 for s in range(380, 388)]))) for m in arms}
    directory = root / 'followup_identical_swnir'
    runs = load_runs(directory)
    if runs.keys() != {(m, R, s) for m in (TT, MEAN) for s in range(266, 282)}:
        raise ValueError(f'{directory}: does not match the protocol')
    out['identical_swnir'] = dict(
        n=16, same_history=sum(runs[TT, R, s]['history'] == runs[MEAN, R, s]['history'] for s in range(266, 282)),
        same_mean_sha256=sum(all(runs[TT, R, s]['checkpoints'][c]['mean_sha256'] == runs[MEAN, R, s]['checkpoints'][c]['mean_sha256']
                                 for c in ('64', '128', '224', '320')) for s in range(266, 282)),
        max_relative_difference=max(abs(runs[TT, R, s]['checkpoints']['320']['relative']
                                        - runs[MEAN, R, s]['checkpoints']['320']['relative']) for s in range(266, 282)))
    for (model, _, seed), run in runs.items():
        verify_run(run, 'swnir', 'random', BUDGET)
        if any(run[k] != runs[TT, R, seed][k] for k in ('history', 'test', 'location', 'scale')):
            raise ValueError(f'{directory}: mismatched inputs for {model} seed {seed}')


def load_ttc_panel(ttc_root, name, reference, model, seeds):
    directory = ttc_root / f'followup_ttc_{name}'
    summary = json.loads((directory / 'summary.json').read_text())
    manifest, rows = summary['manifest'], summary['results']
    if (sorted(map(int, rows)) != seeds or manifest['error_scale'] != 'original units'
            or manifest['maxitr'] != 10):
        raise ValueError(f'{directory}: incomplete or incompatible TTC-TV results')
    for seed, row in rows.items():
        ref = reference[model, R, int(seed)]
        if (any(row[k] != ref[k] for k in ('history', 'test', 'location', 'scale'))
                or row['tt_relative'] != ref['checkpoints'][str(BUDGET)]['relative']):
            raise ValueError(f'{directory}: mismatched indices or scale for seed {seed}')
    return manifest, {seed: rows[str(seed)] for seed in seeds}


def ttc(root, ttc_root, out):
    manifest, rows = load_ttc_panel(ttc_root, 'tune_flow', load_runs(root / 'followup_tune_flow'),
                                    MEAN, list(range(380, 388)))
    out['ttc_tune_flow'] = {
        str(lam): float(np.exp(np.mean([np.log(row['ttc'][f'lambda={lam},rank=3']['relative'])
                                        for row in rows.values()]))) for lam in manifest['lambdas']}
    for key in TENSORS:
        manifest, rows = load_ttc_panel(ttc_root, key, load_runs(root / f'followup_transfer_{key}'),
                                        TT, list(range(410, 426)))
        expected_ranks = [3, 6] if key == 'flow' else [3]
        if (manifest['lambdas'], manifest['ranks']) != ([0.0, 0.01], expected_ranks):
            raise ValueError(f'{key}: different TTC-TV settings')
        out[f'ttc_{key}'] = dict(tt_dims=manifest['tt_dims'], maxitr=manifest['maxitr'],
                                 rank_profiles=manifest['rank_profiles'],
                                 **{setting: dict(
                                     median=median(r['ttc'][setting]['relative'] for r in rows.values()),
                                     seconds=median(r['ttc'][setting]['seconds'] for r in rows.values()),
                                     versus_tt=ratio([r['ttc'][setting]['relative'] for r in rows.values()],
                                                     [r['tt_relative'] for r in rows.values()]))
                                    for setting in next(iter(rows.values()))['ttc']})
    holm(out[f'ttc_{key}']['lambda=0.01,rank=3']['versus_tt'] for key in TENSORS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path, help='directory holding the followup_* run folders')
    parser.add_argument('--ttc-runs-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = {}
    tuning(args.runs_root, out)
    fixed_mask_series(args.runs_root, out)
    structured_masks(args.runs_root, out)
    capacity(args.runs_root, out)
    selection_and_intervals(args.runs_root, out)
    stream(args.runs_root, out)
    ttc(args.runs_root, args.ttc_runs_root, out)
    directories = [args.runs_root / f'followup_{name}' for name in out if not name.startswith('ttc_')]
    directories += [args.ttc_runs_root / f'followup_{name}' for name in out if name.startswith('ttc_')]
    out['protocol'] = dict(budget=BUDGET, seeds=list(range(410, 426)), transfer_arms=list(TRANSFER),
                           structure_arms=list(STRUCTURE))
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output / 'runs.tmp'
    count = 0
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for directory in directories:
            files = [p for p in sorted(directory.iterdir()) if p.is_file() and (
                p.suffix == '.json' or p.name.endswith('.out.mat'))]
            for file in files:
                archive.write(file, f'{directory.name}/{file.name}')
                count += 1
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('archive validation failed')
    out['archive'] = dict(directories=[p.name for p in directories], files=count)
    (args.output / 'summary.tmp').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output / 'runs.zip')
    (args.output / 'summary.tmp').replace(args.output / 'summary.json')
    for name, block in out.items():
        if 'comparisons' in block:
            for row in block['comparisons']:
                print(f"{name:16s} {row['family']:15s} {row['left']} / {row['right']}: {row['geometric_ratio']:.3f} "
                      f"[{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}] wins {row['wins']}/{row['n']} "
                      f"p_holm={row['p_holm']:.4g}")
    print('verified series:', sorted(out))


if __name__ == '__main__':
    main()

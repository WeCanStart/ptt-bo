"""Validate the basis/penalty, fixed-mask GP, TTC-TV and finite-pool BO controls."""

import argparse
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from summarize_completion_followup import BUDGET, MEAN, R, TENSORS, holm, ratio, verify_run
from summarize_tensor_completion import load_runs, paired


SEEDS = range(450, 462)
BASES = ('linear', 'cosine', 'cubic', 'lagrange')
FREE = {0: MEAN.replace('+sm1', ''), 1: MEAN}
ARMS = {'free': FREE, **{kind: {k: f'basis-{kind}-32-3-sm{k}' for k in (0, 1)} for kind in BASES}}
GP = 'gp-mixed'
BO_TT = 'vi+additive+post0.15+decouple:ei'
BO_METHODS = (BO_TT, 'turbo', 'bt-logei', 'gp-hamming:ts', 'protes', 'random')


def completion_panel(directory, key):
    manifest = json.loads((directory / 'manifest.json').read_text())
    runs = load_runs(directory)
    names = {m for methods in ARMS.values() for m in methods.values()} | {GP}
    if runs.keys() != {(m, R, seed) for m in names for seed in SEEDS}:
        raise ValueError(f'{directory}: different set of arms or splits')
    settings = {'rank': 3, 'batch_size': 1, 'steps': 100, 'update_steps': 7, 'start': 64,
                'budget': 320, 'pool_size': 6000, 'test_size': 1024, 'seeds': list(SEEDS)}
    if any(manifest[k] != v for k, v in settings.items()):
        raise ValueError(f'{directory}: different protocol')
    for (model, _, seed), run in runs.items():
        verify_run(run, key, R, BUDGET)
        ref = runs[MEAN, R, seed]
        if any(run[k] != ref[k] for k in ('history', 'test', 'location', 'scale')):
            raise ValueError(f'{directory}: unmatched masks or scales at seed {seed}')
        if model != GP:
            expected = 0. if model.endswith('-sm0') or model == FREE[0] else 1.
            if run['config']['smoothness'] != expected:
                raise ValueError(f'{directory}: unexpected penalty of {model}')

    def medians(arm):
        return {str(n): median(runs[arm, R, s]['checkpoints'][str(n)]['relative'] for s in SEEDS)
                for n in manifest['checkpoints']}

    effects = {kind: paired(runs, (p[1], R), (p[0], R), BUDGET) for kind, p in ARMS.items()}
    replacements = {kind: paired(runs, (ARMS[kind][0], R), (MEAN, R), BUDGET) for kind in BASES}
    holm([*effects.values(), *replacements.values()])
    return dict(medians={m: medians(m) for m in sorted(names)},
                effects=effects, replacements=replacements,
                tt_vs_gp=paired(runs, (MEAN, R), (GP, R), BUDGET))


def ttc_panel(directory, base, rank, steps, seeds=range(410, 414)):
    followup = json.loads((directory / 'summary.json').read_text())
    manifest = followup['manifest']
    rows = followup['results']
    seeds = [str(s) for s in seeds]
    if (set(rows) != set(seeds) or manifest['maxitr'] != steps or manifest['lambdas'] != [0.01]
            or manifest['ranks'] != [rank] or manifest['error_scale'] != 'original units'):
        raise ValueError(f'{directory}: different TTC-TV sensitivity panel')
    for seed, row in rows.items():
        if any(row[k] != base[seed][k] for k in ('history', 'test', 'location', 'scale', 'tt_relative')):
            raise ValueError(f'{directory}: mismatched TTC-TV inputs at seed {seed}')
    first = [base[s]['ttc']['lambda=0.01,rank=3']['relative'] for s in seeds]
    last = [rows[s]['ttc'][f'lambda=0.01,rank={rank}']['relative'] for s in seeds]
    tt = [rows[s]['tt_relative'] for s in seeds]
    return dict(seeds=seeds, previous_ttc=first, ttc=last, tt=tt,
                ttc_vs_previous=ratio(last, first), tt_vs_ttc=ratio(tt, last),
                rank_profile=manifest['rank_profiles'][0], half_sweeps=steps)


def bo_panel(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    methods = tuple(manifest['methods'].split(','))
    seeds = range(450, 456)
    tasks = ('qubo-0', 'nas101')
    runs = {}
    for file in directory.glob('*.json'):
        if file.name == 'manifest.json':
            continue
        row = json.loads(file.read_text())
        key = (row['problem'], row['method'], row['seed'])
        if key in runs:
            raise ValueError(f'{file}: duplicate run')
        runs[key] = row
    if (methods != BO_METHODS or runs.keys() != {(p, m, s) for p in tasks for m in methods for s in seeds}
            or manifest['start'] != 12 or manifest['budget'] != 32):
        raise ValueError(f'{directory}: incomplete BO protocol')
    for (problem, _, seed), row in runs.items():
        ref = runs[problem, 'random', seed]
        if (len(row['history']) != 32 or len(row['y']) != 32 or len(set(row['history'])) != 32
                or row['history'][:12] != ref['history'][:12] or row['y'][:12] != ref['y'][:12]
                or row['n_init'] != 12 or row['minimum'] != ref['minimum']):
            raise ValueError(f'{directory}: different oracle or initial design for {problem}, seed {seed}')
    result = {
        p: {m: {
            'median_regret': median(min(runs[p, m, s]['y']) - runs[p, m, s]['minimum'] for s in seeds),
            'reached_minimum': sum(min(runs[p, m, s]['y']) == runs[p, m, s]['minimum'] for s in seeds),
        } for m in methods}
        for p in tasks
    }
    for problem in tasks:
        comparison = [min(runs[problem, BO_TT, seed]['y']) - min(runs[problem, 'turbo', seed]['y'])
                      for seed in seeds]
        result[problem]['tt_vs_turbo'] = dict(wins=sum(d < 0 for d in comparison),
                                              ties=sum(d == 0 for d in comparison),
                                              losses=sum(d > 0 for d in comparison))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs_root', type=Path)
    parser.add_argument('--previous-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    keys = (*TENSORS, 'bo', *(f'ttc_{k}' for k in TENSORS), *(f'ttc_rank4_{k}' for k in TENSORS),
            'ttc_rank4_confirm_amino')
    dirs = {key: args.runs_root / f'basis_penalty_{key}' for key in keys}
    with ZipFile(args.previous_archive) as previous:
        controls = {}
        for key in TENSORS:
            base = json.loads(previous.read(f'followup_ttc_{key}/summary.json'))['results']
            controls[key] = dict(more_sweeps=ttc_panel(dirs[f'ttc_{key}'], base, 3, 40),
                                 higher_rank=ttc_panel(dirs[f'ttc_rank4_{key}'], base, 4, 10))
        base_amino = json.loads(previous.read('followup_ttc_amino/summary.json'))['results']
        controls['amino']['higher_rank_confirm'] = ttc_panel(dirs['ttc_rank4_confirm_amino'], base_amino,
                                                              4, 10, range(414, 426))
    confirm = controls['amino']['higher_rank_confirm']
    matched = load_runs(args.runs_root / 'followup_capacity_amino')
    basis_errors = []
    for seed in confirm['seeds']:
        match = matched['basis-linear-35-7', R, int(seed)]
        if any(match[k] != base_amino[seed][k] for k in ('history', 'test', 'location', 'scale')):
            raise ValueError(f'Amino Acid: mismatched basis comparison on seed {seed}')
        basis_errors.append(match['checkpoints'][str(BUDGET)]['relative'])
    confirm['basis'] = basis_errors
    confirm['ttc_vs_basis'] = ratio(confirm['ttc'], basis_errors)
    summary = dict(tensor={key: completion_panel(dirs[key], key) for key in TENSORS},
                   ttc=controls, bo=bo_panel(dirs['bo']))
    args.output.mkdir(parents=True, exist_ok=True)
    pending = args.output / 'runs.tmp'
    count = 0
    with ZipFile(pending, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for directory in dirs.values():
            for file in sorted(directory.iterdir()):
                if file.suffix == '.json' or file.name.endswith('.out.mat'):
                    archive.write(file, f'{directory.name}/{file.name}')
                    count += 1
    with ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise ValueError('archive validation failed')
    summary['archived_files'] = count
    summary_path = args.output / 'summary.tmp'
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    pending.replace(args.output / 'runs.zip')
    summary_path.replace(args.output / 'summary.json')
    print(f'Verified {count} files in the new control archive')


if __name__ == '__main__':
    main()

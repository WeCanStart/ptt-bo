"""Audit saved E14 runs without changing the original results.

Usage: python experiments/audit_e14.py /path/to/results/e14
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon


PROBLEMS = {
    'rosenbrock20': 200, 'dixonprice20': 200, 'levy20': 200,
    'levy10': 150, 'levy10_rot': 150, 'ackley10': 150,
    'griewank10': 150, 'michalewicz10': 150, 'rastrigin10': 150,
}
METHODS = ('tt_tr', 'tt_tr_warp', 'tt_eilf', 'tt_tr_r2', 'bt_logei_warp',
           'bt_turbo', 'bt_turbo_warp', 'cmaes', 'random')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    expected = {(p, m, s) for p in PROBLEMS for m in METHODS for s in range(10)
                if not (p.endswith('20') and m == 'tt_tr_r2')}
    runs, issues = {}, []
    for path in sorted(args.directory.glob('*.json')):
        try:
            r = json.loads(path.read_text(encoding='utf-8'))
            key = (r['problem'], r['method'], r['seed'])
            if key in runs:
                issues.append(f'duplicate {key}: {path.name}')
            runs[key] = r
            if path.name != '__'.join(map(str, key)) + '.json':
                issues.append(f'filename mismatch: {path.name}')
            budget = PROBLEMS.get(key[0])
            y, t = np.asarray(r['y'], dtype=float), np.asarray(r['t'], dtype=float)
            if budget is None or len(y) != budget or len(t) != budget:
                issues.append(f'bad budget or timing length: {path.name}')
            if not np.isfinite(y).all() or not np.isfinite(t).all() or np.any(t < 0):
                issues.append(f'invalid y or t: {path.name}')
            if r.get('fopt') is None or not np.isfinite(r['fopt']):
                issues.append(f'missing or nonfinite optimum: {path.name}')
        except (OSError, ValueError, TypeError, KeyError) as exc:
            issues.append(f'cannot read {path.name}: {exc}')
    missing, extra = expected - runs.keys(), runs.keys() - expected
    print(f'Expected {len(expected)} runs; found {len(runs)}; missing {len(missing)}; extra {len(extra)}')
    for issue in issues:
        print('ISSUE:', issue)
    for key in sorted(missing):
        print('MISSING:', key)
    for key in sorted(extra):
        print('EXTRA:', key)
    if issues or missing or extra:
        raise SystemExit(1)

    print('\nTR-PTT vs TuRBO, per task: median log10(regret ratio), wins/losses')
    effects = []
    for p in PROBLEMS:
        diffs = []
        for s in range(10):
            a, b = runs[p, 'tt_tr', s], runs[p, 'bt_turbo', s]
            ar = max(min(a['y']) - a['fopt'], 1e-10)
            br = max(min(b['y']) - b['fopt'], 1e-10)
            diffs.append(np.log10(ar / br))
        diffs = np.asarray(diffs)
        effect = float(np.median(diffs))
        effects.append(effect)
        print(f'{p:15s} {effect:+.4f}  {np.sum(diffs < 0)}:{np.sum(diffs > 0)}')
    effects = np.asarray(effects)
    wins, losses = int(np.sum(effects < 0)), int(np.sum(effects > 0))
    print(f'Task-level wins/losses: {wins}:{losses}; '
          f'median task effect: {np.median(effects):+.4f} log10')
    print(f'Exploratory task-level two-sided sign-test p: {binomtest(wins, wins + losses).pvalue:.6g}; '
          f'Wilcoxon p: {wilcoxon(effects).pvalue:.6g}')
    print('Exploratory only: benchmark tasks are not a random independent sample of all applications.')


if __name__ == '__main__':
    main()

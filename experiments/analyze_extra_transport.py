"""Pair a separately executed transport study with an identical frozen baseline."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from scipy import stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('baseline', type=Path)
    ap.add_argument('extra', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    main_plan = json.loads((a.baseline / 'manifest.json').read_text(encoding='utf-8'))
    extra_plan = json.loads((a.extra / 'manifest.json').read_text(encoding='utf-8'))
    for key in ('problems', 'splits', 'seeds', 'optimizer_seeds_by_split', 'n_init', 'budget',
                'code_sha256', 'data_sha256', 'split_model'):
        if main_plan[key] != extra_plan[key]:
            raise ValueError(f'manifest mismatch: {key}')
    if 'tt_tr' not in main_plan['methods'] or extra_plan['methods'] != ['tt_tr_transport']:
        raise ValueError('unexpected methods')
    rows, tests = [], []
    for problem in main_plan['problems']:
        diffs, ratios = [], []
        for split in main_plan['splits']:
            base, variant = [], []
            for seed in main_plan['optimizer_seeds_by_split'][str(split)]:
                f1, f2 = (root / problem / str(split) / str(seed) for root in (a.baseline, a.extra))
                d1, d2 = (json.loads((f / 'design.json').read_text(encoding='utf-8')) for f in (f1, f2))
                if d1 != d2:
                    raise ValueError(f'design mismatch: {problem} {split} {seed}')
                info = d1['split_info']
                r1 = json.loads((f1 / 'tt_tr.json').read_text(encoding='utf-8'))
                r2 = json.loads((f2 / 'tt_tr_transport.json').read_text(encoding='utf-8'))
                t1 = json.loads((f1 / 'tt_tr_test.json').read_text(encoding='utf-8'))
                t2 = json.loads((f2 / 'tt_tr_transport_test.json').read_text(encoding='utf-8'))
                for r, t in ((r1, t1), (r2, t2)):
                    if r['X'][:main_plan['n_init']] != d1['X'] or t['validation_loss'] != min(r['y']):
                        raise ValueError('invalid shared start or heldout selection')
                    if t['split_info'] != info or r['split_info'] != info:
                        raise ValueError('partition mismatch')
                base.append(t1['test_loss']); variant.append(t2['test_loss'])
            diffs.append(statistics.mean(variant) - statistics.mean(base))
            ratios.append(info['n_test'] / info['n_trainval'])
            rows.append(dict(problem=problem, split=split, tt_tr=statistics.mean(base),
                             tt_tr_transport=statistics.mean(variant), difference=diffs[-1]))
        n = len(diffs); mu = statistics.mean(diffs); sd = statistics.stdev(diffs)
        se = sd * math.sqrt(1/n + statistics.mean(ratios)); crit = stats.t.ppf(.975, n-1)
        p = float(2 * stats.t.sf(abs(mu / se), n-1)) if se else None
        tests.append(dict(problem=problem, comparison='tt_tr_transport minus tt_tr', n_splits=n,
                          mean_difference=mu, corrected_se=se, p_uncorrected=p,
                          ci95_uncorrected=[mu-crit*se, mu+crit*se] if se else [None, None]))
    valid = sorted((v for v in tests if v['p_uncorrected'] is not None), key=lambda v:v['p_uncorrected'])
    previous = 0.
    for i, entry in enumerate(valid):
        previous = max(previous, min(1., (len(tests)-i)*entry['p_uncorrected']))
        entry['p_holm'] = previous
    for entry in tests:
        entry.setdefault('p_holm', None)
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output / 'per_split.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (a.output / 'comparisons.json').write_text(json.dumps(tests, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(tests, indent=2))


if __name__ == '__main__':
    main()

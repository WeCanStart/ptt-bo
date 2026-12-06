"""Prespecified one-sided paired non-inferiority analysis with overlap correction."""
import argparse
import json
import math
from pathlib import Path
import statistics

from scipy import stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.batch/'manifest.json').read_text(encoding='utf-8'))
    if not {'tt_tr', 'tt_tr_beta3'} <= set(plan['methods']) or len(plan['splits']) < 3:
        raise ValueError('Need paired methods and at least three splits')
    margin = 0.01
    results = []
    for problem in plan['problems']:
        differences, ratios = [], []
        for split in plan['splits']:
            by_method = {'tt_tr': [], 'tt_tr_beta3': []}
            split_info = None
            for seed in plan['optimizer_seeds_by_split'][str(split)]:
                folder = a.batch/problem/str(split)/str(seed)
                for method in by_method:
                    run = json.loads((folder/(method+'.json')).read_text(encoding='utf-8'))
                    score = json.loads((folder/(method+'_test.json')).read_text(encoding='utf-8'))
                    if ((run['problem'], run['split_seed'], run['seed'], run['method']) != (problem, split, seed, method)
                            or score['validation_loss'] != min(run['y'])
                            or run['y'][score['selected_index']] != min(run['y'])
                            or not math.isfinite(score['test_loss'])):
                        raise ValueError(f'Invalid record {folder}/{method}')
                    if split_info is None:
                        split_info = score['split_info']
                    elif split_info != score['split_info']:
                        raise ValueError('Different partitions within split')
                    by_method[method].append(score['test_loss'])
            ratios.append(split_info['n_test']/split_info['n_trainval'])
            differences.append(statistics.mean(by_method['tt_tr_beta3'])-statistics.mean(by_method['tt_tr']))
        n = len(differences)
        mean, sd = statistics.mean(differences), statistics.stdev(differences)
        se = math.sqrt(1/n + statistics.mean(ratios)) * sd
        p_one = float(stats.t.cdf((mean-margin)/se, n-1)) if se else float(mean >= margin)
        upper = mean + float(stats.t.ppf(.95, n-1)) * se
        results.append(dict(problem=problem, n_splits=n, margin=margin, differences=differences,
                            mean_beta3_minus_reference=mean, split_sd=sd, corrected_se=se,
                            mean_test_trainval_ratio=statistics.mean(ratios),
                            one_sided_upper95_unadjusted=upper, p_one_sided=p_one))
    running = 0.
    for rank, row in enumerate(sorted(results, key=lambda x: x['p_one_sided'])):
        running = max(running, min(1., (len(results)-rank)*row['p_one_sided']))
        row['p_holm'] = running
        row['noninferior_at_0_05'] = running < .05
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(results, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

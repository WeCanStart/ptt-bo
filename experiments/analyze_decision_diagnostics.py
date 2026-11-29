"""Summarize candidate-pool decisions by independent dataset/split unit."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads((args.batch/'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'local_decision_diagnostics' or plan['limit_units'] is not None:
        raise ValueError('full decision study required')
    rows = []
    for problem in plan['problems']:
        for split in plan['splits']:
            seed = 10000*split+plan['seed_offset']
            r = json.loads((args.batch/problem/str(split)/f'{seed}.json').read_text(encoding='utf-8'))
            if (r['problem'],r['split'],r['seed']) != (problem,split,seed):
                raise ValueError('identity mismatch')
            truth = r['truth']; count = plan['pool_size']
            if len(truth) != count or len(r['candidates']) != count or not all(math.isfinite(x) for x in truth):
                raise ValueError('invalid candidate pool')
            if any(len(point) != len(r['lb']) or any(not lo <= x <= hi for x,lo,hi in zip(point,r['lb'],r['ub']))
                   for point in r['candidates']):
                raise ValueError('candidate outside trust box')
            oracle = max(0., r['best']-min(truth))
            if not math.isclose(oracle, r['oracle_gain'], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError('oracle gain mismatch')
            n_improving = sum(v < r['best'] for v in truth)
            row = dict(problem=problem, split=split, seed=seed, best=r['best'], oracle_gain=oracle,
                       improving_candidates=n_improving, random_improvement_probability=n_improving/count,
                       local_points=r['local_points'], tr_length=r['tr_length'])
            for name in ('ptt','gp'):
                s = r[name]; i = s['chosen_index']
                if not 0 <= i < count or s['acquisition'][i] != max(s['acquisition']):
                    raise ValueError('selected acquisition mismatch')
                gain = max(0., r['best']-truth[i])
                if not math.isclose(gain, s['gain'], rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError('selected gain mismatch')
                row.update({name+'_gain':gain, name+'_oracle_gap':oracle-gain,
                            name+'_gain_fraction':gain/oracle if oracle > 0 else None,
                            name+'_spearman':s['spearman'],
                            name+'_true_rank':1+sum(v<truth[i] for v in truth)})
                if 'mu' in s:
                    if len(s['mu']) != count or not all(math.isfinite(v) for v in s['mu']):
                        raise ValueError('invalid predictive mean')
                    greedy_i = min(range(count),key=lambda j:s['mu'][j])
                    row[name+'_mean_gain'] = max(0.,r['best']-truth[greedy_i])
                    row[name+'_mean_true_rank'] = 1+sum(v<truth[greedy_i] for v in truth)
            row['same_choice'] = r['ptt']['chosen_index'] == r['gp']['chosen_index']
            row['gp_warnings'] = len(r['gp_fit_warnings'])
            rows.append(row)
    summary = []
    for p in plan['problems']:
        group = [r for r in rows if r['problem'] == p]
        entry = dict(problem=p, groups=len(group), oracle_improvable=sum(r['oracle_gain']>0 for r in group),
                     improving_candidates=sum(r['improving_candidates'] for r in group),
                     random_expected_improvements=sum(r['random_improvement_probability'] for r in group),
                     same_choice=sum(r['same_choice'] for r in group),
                     ptt_higher_gain=sum(r['ptt_gain']>r['gp_gain']+1e-12 for r in group),
                     gp_higher_gain=sum(r['gp_gain']>r['ptt_gain']+1e-12 for r in group),
                     equal_gain=sum(abs(r['gp_gain']-r['ptt_gain'])<=1e-12 for r in group),
                     gp_warning_groups=sum(r['gp_warnings']>0 for r in group))
        for model in ('ptt','gp'):
            for key in ('gain','oracle_gap','gain_fraction','spearman','true_rank'):
                vals = [r[model+'_'+key] for r in group if r[model+'_'+key] is not None]
                entry[model+'_'+key+'_mean'] = statistics.mean(vals) if vals else None
            entry[model+'_top7'] = sum(r[model+'_true_rank'] <= 7 for r in group)
            if model+'_mean_gain' in group[0]:
                entry[model+'_mean_improvement_count'] = sum(r[model+'_mean_gain']>0 for r in group)
                entry[model+'_ei_improvement_count'] = sum(r[model+'_gain']>0 for r in group)
                entry[model+'_mean_gain_mean'] = statistics.mean(r[model+'_mean_gain'] for r in group)
                entry[model+'_mean_top7'] = sum(r[model+'_mean_true_rank'] <= 7 for r in group)
        summary.append(entry)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'per_unit.csv').open('x',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (args.output/'per_dataset.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()

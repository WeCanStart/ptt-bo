"""Summarize isolated timings without treating repeats as independent tasks."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads((args.batch/'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'isolated_cost_study' or plan['smoke']:
        raise ValueError('full cost study required')
    records = []
    for d in plan['dimensions']:
        for n in plan['sizes']:
            for seed in plan['seeds']:
                for method in plan['methods']:
                    if method == 'ptt_cv' and n not in plan['ptt_cv_sizes']:
                        continue
                    path = args.batch/method/f'd{d}_n{n}_s{seed}.json'
                    if not path.exists():
                        raise ValueError('missing result: '+str(path))
                    r = json.loads(path.read_text(encoding='utf-8'))
                    if (r['method'],r['d'],r['n'],r['seed']) != (method,d,n,seed):
                        raise ValueError('result identity mismatch')
                    if r['status'] != 'ok':
                        raise ValueError(f'failed run (must be reported separately): {path}')
                    records.append(dict(method=method,d=d,n=n,seed=seed,fit_seconds=r['fit_seconds'],
                        first_predict_seconds=r['first_predict_seconds'], repeat_predict_seconds=r['repeat_predict_seconds'],
                        fit_plus_first_seconds=r['fit_seconds']+r['first_predict_seconds'],
                        peak_working_set_mib=r['memory_after']['peak_working_set']/2**20,
                        peak_increment_mib=r['peak_increment_above_baseline']/2**20,
                        nrmse=r['nrmse'], mean_sd=r['mean_sd'], beta=r['beta'], warnings=len(r['fit_warnings'])))
    summary = []
    for d in plan['dimensions']:
        for n in plan['sizes']:
            for method in plan['methods']:
                group = [r for r in records if (r['d'],r['n'],r['method']) == (d,n,method)]
                if not group: continue
                row = dict(d=d,n=n,method=method,repeats=len(group), warning_runs=sum(r['warnings']>0 for r in group))
                for key in ('fit_seconds','first_predict_seconds','fit_plus_first_seconds','repeat_predict_seconds',
                            'peak_working_set_mib','peak_increment_mib','nrmse'):
                    values = [r[key] for r in group]
                    row[key+'_median'] = statistics.median(values)
                    row[key+'_min'] = min(values); row[key+'_max'] = max(values)
                summary.append(row)
    args.output.mkdir(parents=True,exist_ok=False)
    for name, rows in (('per_run.csv',records),('summary.csv',summary)):
        with (args.output/name).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'{len(records)} runs, {len(summary)} configurations summarized.')


if __name__ == '__main__':
    main()

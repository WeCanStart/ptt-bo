"""Audit shared-start BO timings and recompute the inexpensive objective."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch',type=Path)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    plan=json.loads((args.batch/'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'sequential_bo_cost' or plan['smoke']:
        raise ValueError('full sequential cost study required')
    for name,sha in plan['code_sha256'].items():
        if digest(args.source/name) != sha:
            raise ValueError('source hash mismatch: '+name)
    sys.path.insert(0,str(args.source.resolve()))
    import numpy as np
    from pttbo.functions import get_problem
    problem=get_problem('levy',10)
    rows=[]
    for seed in plan['seeds']:
        folder=args.batch/str(seed)
        design=json.loads((folder/'design.json').read_text(encoding='utf-8'))
        for method in plan['methods']:
            r=json.loads((folder/(method+'.json')).read_text(encoding='utf-8'))
            if ((r['problem'],r['method'],r['seed'],r['budget'],r['n_init']) !=
                    (plan['problem'],method,seed,plan['budget'],plan['n_init']) or
                    r['X'][:plan['n_init']] != design['X'] or len(r['y']) != plan['budget'] or len(r['t']) != plan['budget']):
                raise ValueError('trajectory or common design mismatch')
            for name,sha in r['code_sha256'].items():
                if plan['code_sha256'][name] != sha:
                    raise ValueError('result code hash mismatch')
            if any(not math.isfinite(t) or t<0 for t in r['t']):
                raise ValueError('invalid timings')
            actual=problem(np.asarray(r['X'],float))
            np.testing.assert_allclose(actual,r['y'],rtol=1e-10,atol=1e-10)
            rows.append(dict(method=method,seed=seed,steps_seconds=sum(r['t'][plan['n_init']:]),
                             wall_seconds=r['wall'],best=min(r['y'])))
    summary=[]
    for method in plan['methods']:
        group=[r for r in rows if r['method']==method]
        row=dict(method=method,repeats=len(group))
        for key in ('steps_seconds','wall_seconds','best'):
            values=[r[key] for r in group]
            row[key+'_median']=statistics.median(values)
            row[key+'_min']=min(values); row[key+'_max']=max(values)
        summary.append(row)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,items in (('per_run.csv',rows),('summary.csv',summary)):
        with (args.output/name).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0])); w.writeheader(); w.writerows(items)
    print(f'Validated {len(rows)} trajectories and recomputed {len(rows)*plan["budget"]} objective values.')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

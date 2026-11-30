"""Post-hoc timing sensitivity to pair order and a recorded background Git call."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics


def function_weighted_ratio(rows):
    fids=sorted({int(r['fid']) for r in rows})
    return math.exp(statistics.mean(statistics.mean(math.log(float(r['ratio']))
        for r in rows if int(r['fid'])==fid) for fid in fids))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('analysis',type=Path); p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    with (a.analysis/'bbob_per_pair.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    plan=json.loads(a.manifest.read_text(encoding='utf-8'))
    order_map={tuple(unit):order for unit,order in zip(plan['units'],plan['orders'])}
    for r in rows:
        key=tuple(int(r[k]) for k in ('fid','dimension','instance','seed'))
        r['first_solver']=order_map[key][0]
    affected=(23,10,3,220)
    reduced=[r for r in rows if tuple(int(r[k]) for k in ('fid','dimension','instance','seed'))!=affected]
    if len(reduced)!=len(rows)-1: raise ValueError('Expected exactly one potentially affected pair')
    dimensions=sorted({int(r['dimension']) for r in rows})
    strata={}
    for d in dimensions:
        subset=[r for r in rows if int(r['dimension'])==d]
        strata[str(d)]={}
        for solver in ('primal','dual'):
            samples=[float(r['ratio']) for r in subset if r['first_solver']==solver]
            strata[str(d)][solver]=dict(n=len(samples),median_ratio=statistics.median(samples),
                geometric_ratio=math.exp(statistics.mean(math.log(x) for x in samples)))
    fids=sorted({int(r['fid']) for r in rows}); rng=random.Random(94724); bootstrap=[]
    by_fid_dim={(fid,d):[math.log(float(r['ratio'])) for r in rows
                 if int(r['fid'])==fid and int(r['dimension'])==d] for fid in fids for d in dimensions}
    for _ in range(10000):
        group_values=[]
        for fid in rng.choices(fids,k=len(fids)):
            observations=[]
            for d in dimensions:
                values=by_fid_dim[fid,d]
                observations.extend(rng.choices(values,k=len(values)))
            group_values.append(statistics.mean(observations))
        bootstrap.append(math.exp(statistics.mean(group_values)))
    bootstrap.sort()
    out=dict(kind='post_hoc_descriptive_sensitivity', n_pairs=len(rows),
             n_dual_faster=sum(float(r['ratio'])<1 for r in rows),
             min_pair_ratio=min(float(r['ratio']) for r in rows),
             max_pair_ratio=max(float(r['ratio']) for r in rows),
             potentially_affected_by_git=affected,
             equal_function_ratio_all=function_weighted_ratio(rows),
             equal_function_ratio_excluding_possible_overlap=function_weighted_ratio(reduced),
             stratified_hierarchical_bootstrap_95=[bootstrap[249],bootstrap[9749]],
             by_dimension_and_order=strata,
             by_order={solver:dict(n=sum(r['first_solver']==solver for r in rows),
                 median_ratio=statistics.median(float(r['ratio']) for r in rows if r['first_solver']==solver))
                 for solver in ('primal','dual')})
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(out,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()

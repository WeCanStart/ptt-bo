"""Post-hoc arithmetic for adding equal per-evaluation latency to matched runs."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('per_pair',type=Path); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with a.per_pair.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    # Empty index means all points match exactly; approximation is descriptive only.
    matched=[r for r in rows if r['first_different_index']=='']
    if not matched: raise ValueError('No exactly matched trajectories')
    items=[]
    for extra in (0.,.01,.1,1.,10.):
        savings=[]
        for r in matched:
            primal,dual=float(r['primal_wall']),float(r['dual_wall'])
            savings.append((primal-dual)/(primal+40*extra))
        items.append(dict(added_seconds_per_evaluation=extra, evaluations=40,
                          median_fractional_saving=statistics.median(savings)))
    out=dict(kind='post_hoc_latency_scenario',n_exact_pairs=len(matched),
             note='Extra latency is added to every one of 40 evaluations in both measured wall times; no sleeping or extra evaluation was performed.',
             scenarios=items)
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(out,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()

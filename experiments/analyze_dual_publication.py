"""Audit and summarize preregistered paired BBOB and scaling benchmarks."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_hashes(plan):
    for name, expected in plan['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Source hash mismatch: '+name)


def study_bbob(batch):
    from pttbo.bbob import BBOBProblem
    plan=json.loads((batch/'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'paired_dual_timing_bbob' or plan['smoke']:
        raise ValueError('Expected full paired BO study')
    check_hashes(plan)
    rows=[]
    for fid,d,instance,seed in plan['units']:
        folder=batch/f'f{fid:02d}_d{d}_i{instance}_s{seed}'
        design=json.loads((folder/'design.json').read_text(encoding='utf-8'))
        prob=BBOBProblem(fid,instance,d)
        np.testing.assert_allclose(prob(design['X']), design['initial_y'], rtol=1e-11, atol=1e-8)
        pair=[]
        for solver in ('primal','dual'):
            rec=json.loads((folder/(solver+'.json')).read_text(encoding='utf-8'))
            if (rec['fid'],rec['dimension'],rec['instance'],rec['seed'],rec['solver'],rec['budget']) != (fid,d,instance,seed,solver,plan['budget']):
                raise ValueError('Invalid identity')
            x,y=np.asarray(rec['X']),np.asarray(rec['y'])
            if x.shape != (plan['budget'],d) or y.shape != (plan['budget'],) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(x<0) or np.any(x>1):
                raise ValueError('Invalid domain or shape')
            np.testing.assert_allclose(x[:plan['n_init']],design['X'],rtol=0,atol=0)
            np.testing.assert_allclose(prob(x),y,rtol=1e-11,atol=1e-8)
            if not np.isclose(rec['fopt'], prob.fopt,rtol=0,atol=1e-10) or min(y)<prob.fopt-1e-8:
                raise ValueError('Incorrect optimum')
            if rec['step_seconds']<=0 or not np.isfinite(rec['step_seconds']):
                raise ValueError('Invalid time')
            pair.append(rec)
        x0,x1=np.asarray(pair[0]['X']),np.asarray(pair[1]['X'])
        y0,y1=np.asarray(pair[0]['y']),np.asarray(pair[1]['y'])
        different=np.flatnonzero(np.any(x0!=x1,axis=1))
        rows.append(dict(fid=fid,dimension=d,instance=instance,seed=seed,
                         primal_seconds=pair[0]['step_seconds'],dual_seconds=pair[1]['step_seconds'],
                         ratio=pair[1]['step_seconds']/pair[0]['step_seconds'],
                         primal_wall=pair[0]['wall_seconds'],dual_wall=pair[1]['wall_seconds'],
                         primal_peak_mb=pair[0]['memory']['peak_working_set']/2**20,
                         dual_peak_mb=pair[1]['memory']['peak_working_set']/2**20,
                         first_different_index=int(different[0]) if len(different) else None,
                         max_abs_x_difference=float(np.max(np.abs(x0-x1))),
                         max_abs_y_difference=float(np.max(np.abs(y0-y1))),
                         primal_best=float(min(y0)),dual_best=float(min(y1))))
    functions=[]
    for fid in sorted(set(r['fid'] for r in rows)):
        cases=[r for r in rows if r['fid']==fid]
        log_ratio=statistics.mean(math.log(r['ratio']) for r in cases)
        functions.append(dict(fid=fid,n_cases=len(cases),log_ratio=log_ratio,
                              geometric_ratio=math.exp(log_ratio),
                              exact_pairs=sum(r['first_different_index'] is None for r in cases)))
    vals=np.array([r['log_ratio'] for r in functions]); rng=np.random.default_rng(94722)
    boot=np.mean(rng.choice(vals,size=(20000,len(vals)),replace=True),axis=1)
    ci=np.exp(np.quantile(boot,[.025,.975])).tolist()
    k=int(np.sum(vals<0)); non_ties=int(np.sum(vals!=0))
    summary=dict(n_pairs=len(rows), exact_pairs=sum(r['first_different_index'] is None for r in rows),
                 max_abs_x_difference=max(r['max_abs_x_difference'] for r in rows),
                 max_abs_y_difference=max(r['max_abs_y_difference'] for r in rows),
                 median_pair_ratio=statistics.median(r['ratio'] for r in rows),
                 equal_function_geometric_ratio=float(np.exp(np.mean(vals))),
                 bootstrap_95_ratio=ci, faster_functions=k, n_functions=len(vals),
                 sign_test_one_sided=float(binomtest(k, non_ties, .5, alternative='greater').pvalue) if non_ties else 1.,
                 total_recomputed_values=2*plan['budget']*len(rows), functions=functions)
    return rows,summary


def study_scaling(batch):
    plan=json.loads((batch/'manifest.json').read_text(encoding='utf-8'))
    if plan['kind']!='dual_scaling' or plan['smoke']:
        raise ValueError('Expected full scaling study')
    check_hashes(plan)
    records={}
    for d,n,seed,solver in plan['jobs']:
        r=json.loads((batch/f'd{d}_n{n}_s{seed}_{solver}.json').read_text(encoding='utf-8'))
        if (r['d'],r['n'],r['seed'],r['solver']) != (d,n,seed,solver): raise ValueError('Invalid identity')
        records[d,n,seed,solver]=r
    rows=[]
    for d in (6,10,20):
        for n in (20,150,800,1600):
            pairs=[(records[d,n,s,'primal'],records[d,n,s,'dual']) for s in (310,311,312)]
            failed=[dict(seed=a['seed'],primal=a['status'],dual=b['status'],
                         primal_error=a.get('error'),dual_error=b.get('error')) for a,b in pairs
                    if a['status']!='ok' or b['status']!='ok']
            good=[(a,b) for a,b in pairs if a['status']==b['status']=='ok']
            row=dict(d=d,n=n,n_pairs=len(good),failed=failed)
            if good:
                row['p']=good[0][0]['p']
                for label, idx in (('primal',0),('dual',1)):
                    row[label+'_fit_median']=statistics.median(p[idx]['fit_seconds'] for p in good)
                    row[label+'_predict64_median']=statistics.median(p[idx]['predict64_seconds'] for p in good)
                    row[label+'_predict2000_median']=statistics.median(p[idx]['predict2000_seconds'] for p in good)
                    row[label+'_peak_mb_median']=statistics.median(p[idx]['memory_after']['peak_working_set']/2**20 for p in good)
                errs=[]; disagree=0
                for a,b in good:
                    for name in ('mean','sd'):
                        x,y=np.asarray(a[name]),np.asarray(b[name])
                        if x.shape!=(2000,) or y.shape!=(2000,) or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('Invalid predictions')
                        errs.append(float(np.max(np.abs(x-y)/np.maximum(np.abs(x),1e-30))))
                        disagree+=int(not np.allclose(x,y,rtol=3e-8,atol=1e-8))
                row['max_pointwise_relative_difference']=max(errs)
                row['prediction_arrays_outside_tolerance']=disagree
            rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bbob',type=Path,required=True); p.add_argument('--scaling',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); rows,bo=study_bbob(a.bbob); scaling=study_scaling(a.scaling)
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/'bbob_per_pair.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (a.output/'bbob_summary.json').write_text(json.dumps(bo,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (a.output/'scaling_summary.json').write_text(json.dumps(scaling,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(bo,indent=2))
    print(json.dumps(scaling,indent=2))


if __name__=='__main__':
    main()

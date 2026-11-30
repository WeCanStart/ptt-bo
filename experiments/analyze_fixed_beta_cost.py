"""Audit the post-hoc paired fixed-beta timing and objective trajectories."""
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
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    plan=json.loads((args.batch/'manifest.json').read_text(encoding='utf-8'))
    if plan['kind']!='fixed_beta_bo_cost_followup' or digest(args.baseline/'manifest.json')!=plan['baseline_manifest_sha256']:
        raise ValueError('baseline manifest mismatch')
    for name,sha in plan['code_sha256'].items():
        if digest(args.source/name)!=sha: raise ValueError('source hash mismatch: '+name)
    sys.path.insert(0,str(args.source.resolve()))
    import numpy as np
    from pttbo.functions import get_problem
    problem=get_problem('levy',10); rows=[]
    for seed in sorted(plan['seeds']):
        old_path=args.baseline/str(seed)/'tt_tr.json'; design_path=args.baseline/str(seed)/'design.json'
        if digest(old_path)!=plan['baseline_result_sha256'][str(seed)] or digest(design_path)!=plan['design_sha256'][str(seed)]:
            raise ValueError('baseline result or design mismatch')
        old=json.loads(old_path.read_text(encoding='utf-8'))
        new=json.loads((args.batch/f'{seed}.json').read_text(encoding='utf-8'))
        if (new['problem'],new['seed'],new['method'],new['settings']) != ('levy10',seed,'tt_tr_fixedbeta',{'beta':100.}):
            raise ValueError('unexpected fixed-beta run')
        for name,sha in new['code_sha256'].items():
            if plan['code_sha256'][name]!=sha: raise ValueError('run code hash mismatch')
        np.testing.assert_allclose(new['X'][:23],old['X'][:23],rtol=0,atol=1e-12)
        np.testing.assert_allclose(new['y'][:23],old['y'][:23],rtol=0,atol=1e-10)
        np.testing.assert_allclose(problem(np.asarray(new['X'],float)),new['y'],rtol=1e-10,atol=1e-10)
        for r in (old,new):
            if len(r['t'])!=40 or any(not math.isfinite(v) or v<0 for v in r['t']):
                raise ValueError('invalid timings')
        ot=sum(old['t'][8:]); nt=sum(new['t'][8:])
        rows.append(dict(seed=seed,original_steps_seconds=ot,fixed_steps_seconds=nt,
                         saved_fraction=(ot-nt)/ot,original_best=min(old['y']),fixed_best=min(new['y']),
                         cv_step_seconds=old['t'][23]+old['t'][38]))
    summary={k+'_median':statistics.median(r[k] for r in rows) for k in
             ('original_steps_seconds','fixed_steps_seconds','saved_fraction','original_best','fixed_best','cv_step_seconds')}
    summary.update(validated_runs=len(rows),recomputed_objective_values=40*len(rows),matched_prefix=23)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'per_run.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

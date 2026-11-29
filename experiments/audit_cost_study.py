"""Validate isolated-cost records and independently reproduce selected predictions."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch',type=Path)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args = ap.parse_args()
    plan = json.loads((args.batch/'manifest.json').read_text(encoding='utf-8'))
    if plan['kind'] != 'isolated_cost_study' or plan['smoke']:
        raise ValueError('full cost study required')
    for name, sha in plan['code_sha256'].items():
        if digest(args.source/name) != sha:
            raise ValueError('frozen source mismatch: '+name)
    actual = []
    for d,n,seed,method in plan['execution_order']:
        path = args.batch/method/f'd{d}_n{n}_s{seed}.json'
        r = json.loads(path.read_text(encoding='utf-8'))
        if (r['d'],r['n'],r['seed'],r['method'],r['status']) != (d,n,seed,method,'ok'):
            raise ValueError('invalid identity or failed run: '+str(path))
        if any(not math.isfinite(r[k]) or r[k] < 0 for k in
               ('fit_seconds','first_predict_seconds','repeat_predict_seconds','nrmse','mean_sd')):
            raise ValueError('invalid measurements: '+str(path))
        if r['memory_after']['peak_working_set'] < r['memory_before']['working_set']:
            raise ValueError('invalid peak working set: '+str(path))
        if r['peak_increment_above_baseline'] != max(0,r['memory_after']['peak_working_set']-r['memory_before']['working_set']):
            raise ValueError('invalid peak increment: '+str(path))
        actual.append(r)
    if len(actual) != 102 or len({(r['d'],r['n'],r['seed'],r['method']) for r in actual}) != 102:
        raise ValueError('missing or duplicate jobs')
    args.output.mkdir(parents=True,exist_ok=False)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL',NUMEXPR_NUM_THREADS='1',PYTHONIOENCODING='utf-8')
    checks = []
    for d,n,seed,method in [(6,20,30,'ptt_fixed'),(6,20,30,'gp_fit'),
                            (10,1000,30,'ptt_fixed'),(10,1000,30,'gp_fit')]:
        dest = args.output/f'{method}_d{d}_n{n}_s{seed}.json'
        cmd = [sys.executable,str(args.source/'experiments/run_cost_study.py'),'--worker',
               '--output',str(dest),'--method',method,'--d',str(d),'--n',str(n),'--seed',str(seed)]
        subprocess.run(cmd,cwd=args.source,env=env,check=True,timeout=600,capture_output=True,text=True)
        r = json.loads(dest.read_text(encoding='utf-8'))
        old = next(v for v in actual if (v['d'],v['n'],v['seed'],v['method']) == (d,n,seed,method))
        error = abs(r['nrmse']-old['nrmse'])
        if not math.isclose(r['nrmse'],old['nrmse'],rel_tol=1e-8,abs_tol=1e-10):
            raise ValueError(f'prediction accuracy mismatch for {method} d={d} n={n}: {error}')
        checks.append(dict(method=method,d=d,n=n,seed=seed,nrmse_abs_difference=error))
    warnings = sum(bool(r['fit_warnings']) for r in actual)
    (args.output/'audit.json').write_text(json.dumps(dict(validated=len(actual),reruns=checks,
        warning_runs=warnings),indent=2)+'\n',encoding='utf-8')
    print(f'Validated {len(actual)} measurements, {warnings} warning runs, and {len(checks)} reproduced NRMSE values.')


if __name__ == '__main__':
    main()

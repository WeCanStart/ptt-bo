"""Sequential paired end-to-end BO timing on a cheap fixed synthetic objective."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT/'experiments/run_baseline.py'
FILES = ('experiments/run_bo_cost_study.py', 'experiments/run_baseline.py',
         'pttbo/functions.py', 'pttbo/applied.py', 'pttbo/bo.py', 'pttbo/bo_botorch.py',
         'pttbo/tt.py', 'pttbo/infer.py', 'pttbo/gp.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    seeds=[80] if args.smoke else [80,81,82]
    methods=['tt_tr','bt_turbo','bt_logei'] if args.smoke else ['random','tt_tr','bt_turbo','bt_logei']
    n_init=8; budget=9 if args.smoke else 40
    jobs=[(s,m) for s in seeds for m in methods]
    random.Random(314159).shuffle(jobs)
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               MKL_THREADING_LAYER='SEQUENTIAL',NUMEXPR_NUM_THREADS='1',PYTHONIOENCODING='utf-8',JAX_PLATFORMS='cpu')
    version_cmd=("import json,platform,importlib.metadata as m; print(json.dumps(dict(python=platform.python_version(),"
                 "**{p:m.version(p) for p in ('numpy','scipy','torch','gpytorch','botorch')})))")
    versions=json.loads(subprocess.run([sys.executable,'-c',version_cmd],env=env,check=True,
                                       capture_output=True,text=True).stdout)
    plan=dict(kind='sequential_bo_cost',problem='levy10',n_init=n_init,budget=budget,seeds=seeds,
              methods=methods,execution_order=[list(j) for j in jobs],smoke=args.smoke,
              versions=versions,processor=os.environ.get('PROCESSOR_IDENTIFIER'),
              code_sha256={name:digest(ROOT/name) for name in FILES})
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != plan:
        raise ValueError('manifest mismatch')
    if not manifest.exists():
        manifest.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    def call(cmd, log):
        with log.open('a',encoding='utf-8') as stream:
            stream.write('\n--- attempt ---\n'); stream.flush()
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=1200)
        if result.returncode:
            raise RuntimeError(f'exit={result.returncode}, inspect {log}')
    for seed in seeds:
        folder=out/str(seed); folder.mkdir(parents=True,exist_ok=True)
        design=folder/'design.json'
        if not design.exists():
            call([sys.executable,str(RUNNER),'prepare','--problem','levy10','--seed',str(seed),
                  '--n-init',str(n_init),'--output',str(design)],folder/'design.log')
    for i,(seed,method) in enumerate(jobs,1):
        folder=out/str(seed); design=json.loads((folder/'design.json').read_text(encoding='utf-8'))
        target=folder/(method+'.json')
        if not target.exists():
            call([sys.executable,str(RUNNER),'run','--design',str(folder/'design.json'),
                  '--method',method,'--budget',str(budget),'--output',str(target)],folder/(method+'.log'))
        r=json.loads(target.read_text(encoding='utf-8'))
        if ((r['problem'],r['seed'],r['method'],r['n_init'],r['budget']) != ('levy10',seed,method,n_init,budget)
                or r['X'][:n_init] != design['X'] or len(r['y']) != budget or len(r['t']) != budget
                or any(not math.isfinite(v) or v<0 for v in r['t'])
                or any(not math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8) for a,b in zip(r['y'][:n_init],design['initial_y']))):
            raise ValueError('invalid trajectory: '+str(target))
        print(f'[{i}/{len(jobs)}] {method} seed={seed}: steps={sum(r["t"]):.3f}s, wall={r["wall"]:.3f}s',flush=True)
    print('Sequential BO cost study completed.',flush=True)


if __name__=='__main__':
    main()

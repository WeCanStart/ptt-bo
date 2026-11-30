"""Post-hoc paired fixed-beta BO timing against a previously recorded run."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
RUNNER=ROOT/'experiments/run_baseline.py'
FILES=('experiments/run_fixed_beta_cost.py','experiments/run_baseline.py','pttbo/functions.py',
       'pttbo/applied.py','pttbo/bo.py','pttbo/bo_botorch.py','pttbo/tt.py','pttbo/infer.py','pttbo/gp.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    base=args.baseline.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    old=json.loads((base/'manifest.json').read_text(encoding='utf-8'))
    if (old['kind'],old['problem'],old['n_init'],old['budget'],old['seeds']) != ('sequential_bo_cost','levy10',8,40,[80,81,82]):
        raise ValueError('unexpected baseline protocol')
    seeds=old['seeds'].copy(); random.Random(91).shuffle(seeds)
    plan=dict(kind='fixed_beta_bo_cost_followup',baseline_manifest_sha256=digest(base/'manifest.json'),
              baseline_result_sha256={str(s):digest(base/str(s)/'tt_tr.json') for s in seeds},
              design_sha256={str(s):digest(base/str(s)/'design.json') for s in seeds},
              beta=100.,method='tt_tr_fixedbeta',seeds=seeds,n_init=8,budget=40,
              code_sha256={n:digest(ROOT/n) for n in FILES})
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != plan:
        raise ValueError('manifest mismatch')
    if not manifest.exists():
        manifest.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        MKL_THREADING_LAYER='SEQUENTIAL',NUMEXPR_NUM_THREADS='1',PYTHONIOENCODING='utf-8',JAX_PLATFORMS='cpu')
    for i,seed in enumerate(seeds,1):
        target=out/f'{seed}.json'; design=base/str(seed)/'design.json'
        if not target.exists():
            cmd=[sys.executable,str(RUNNER),'run','--design',str(design),'--method','tt_tr_fixedbeta',
                 '--budget','40','--output',str(target)]
            with (out/f'{seed}.log').open('a',encoding='utf-8') as stream:
                proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=1200)
            if proc.returncode:
                raise RuntimeError(f'fixed-beta process failed, see {seed}.log')
        r=json.loads(target.read_text(encoding='utf-8'))
        original=json.loads((base/str(seed)/'tt_tr.json').read_text(encoding='utf-8'))
        if ((r['problem'],r['seed'],r['method'],r['budget'],r['settings']) !=
                ('levy10',seed,'tt_tr_fixedbeta',40,{'beta':100.}) or len(r['t']) != 40):
            raise ValueError('fixed-beta result identity mismatch')
        for j in range(23):
            if any(not math.isclose(a,b,rel_tol=0,abs_tol=1e-12) for a,b in zip(r['X'][j],original['X'][j])):
                raise ValueError('prefix diverged before first original beta reselection')
            if not math.isclose(r['y'][j],original['y'][j],rel_tol=1e-10,abs_tol=1e-10):
                raise ValueError('prefix objective mismatch')
        print(f'[{i}/{len(seeds)}] seed={seed} fixed={sum(r["t"]):.3f}s original={sum(original["t"]):.3f}s',flush=True)
    print('Fixed-beta cost follow-up completed.',flush=True)


if __name__=='__main__':
    main()

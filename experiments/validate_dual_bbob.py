"""Repeat four prespecified BBOB trajectories with the dual Laplace solver."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pttbo.bbob import BBOBProblem
from pttbo.bo import run_bo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads((a.batch/'manifest.json').read_text(encoding='utf-8'))
    for name, sha in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != sha:
            raise ValueError('Source changed: '+name)
    a.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for fid, dim in ((6,10),(17,20),(21,10),(23,20)):
        folder = a.batch/f'f{fid:02d}_d{dim}_i1_s120'
        design = json.loads((folder/'design.json').read_text(encoding='utf-8'))
        primal = json.loads((folder/'tt_tr.json').read_text(encoding='utf-8'))
        prob = BBOBProblem(fid, 1, dim)
        X = np.asarray(design['X'])
        np.testing.assert_allclose(prob(X), design['initial_y'], rtol=1e-12, atol=1e-10)
        print(fid, dim, flush=True)
        start = time.perf_counter()
        result = run_bo(prob, 'tt_eilf', 60, 20, 120, tr=True, rank=4 if dim <= 12 else 2,
                        initial_X=X, tt_kw={'lafull_solver':'dual'})
        x, y = np.asarray(result['X']), np.asarray(result['y'])
        np.testing.assert_allclose(prob(x), y, rtol=1e-11, atol=1e-8)
        baseline_x, baseline_y = np.asarray(primal['X']), np.asarray(primal['y'])
        diverged = np.flatnonzero(np.any(x != baseline_x, axis=1))
        row = dict(fid=fid, dimension=dim, instance=1, seed=120,
                   first_different_index=int(diverged[0]) if len(diverged) else None,
                   max_abs_x_difference=float(np.max(np.abs(x-baseline_x))),
                   max_abs_y_difference=float(np.max(np.abs(y-baseline_y))),
                   primal_best=float(np.min(baseline_y)), dual_best=float(np.min(y)),
                   wall=time.perf_counter()-start)
        summary.append(row)
        (a.output/f'f{fid:02d}_d{dim}.json').write_text(json.dumps(dict(summary=row,X=x.tolist(),y=y.tolist(),
            t=list(map(float,result['t']))), indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (a.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

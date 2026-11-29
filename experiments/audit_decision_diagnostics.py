"""Audit local decision records and independently re-evaluate candidate scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--runner', type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads((args.batch/'manifest.json').read_text(encoding='utf-8'))
    if digest(args.archive) != plan['archive_sha256'] or digest(args.runner) != plan['script_sha256']:
        raise ValueError('archive or diagnostic script hash mismatch')
    for name, expected in plan['source_hashes'].items():
        if digest(args.source/name) != expected:
            raise ValueError('source hash mismatch: '+name)
    sys.path.insert(0,str(args.source.resolve()))
    import numpy as np
    from pttbo.applied import get_applied_problem
    from pttbo.bo import TrustRegion
    count = evaluations = warnings_count = 0
    with zipfile.ZipFile(args.archive) as z:
        for name in plan['problems']:
            for split in plan['splits']:
                seed = 10000*split+plan['seed_offset']
                path = args.batch/name/str(split)/f'{seed}.json'
                if not path.exists() and plan['limit_units'] is not None:
                    continue
                r = json.loads(path.read_text(encoding='utf-8'))
                run = json.loads(z.read(f'{name}/{split}/{seed}/tt_tr.json'))
                p = get_applied_problem(name,split_seed=split)
                if p.data_sha256 != plan['data_hashes'][name]:
                    raise ValueError('data hash mismatch')
                X, y = np.asarray(run['X'][:20]), np.asarray(run['y'][:20])
                state = TrustRegion(p.d)
                for k in range(8,20):
                    state.update(y[k], y[:k].min())
                c = X[np.argmin(y)]
                lb, ub = np.clip(c-state.L/2,0,1), np.clip(c+state.L/2,0,1)
                expected = lb + np.random.default_rng(seed+plan['candidate_rng_offset']).random((plan['pool_size'],p.d))*(ub-lb)
                np.testing.assert_allclose(expected, r['candidates'], rtol=0, atol=1e-14)
                if not math.isclose(float(y.min()),r['best'],rel_tol=0,abs_tol=1e-12):
                    raise ValueError('best value mismatch')
                indices = sorted({r['ptt']['chosen_index'], r['gp']['chosen_index'], int(np.argmin(r['truth']))})
                actual = p(np.asarray(r['candidates'])[indices])
                np.testing.assert_allclose(actual,np.asarray(r['truth'])[indices],rtol=1e-9,atol=1e-10)
                evaluations += len(indices); count += 1
                warnings_count += bool(r['gp_fit_warnings'])
    if plan['limit_units'] is None and count != len(plan['problems'])*len(plan['splits']):
        raise ValueError('incomplete result')
    print(f'Validated {count} pools and state histories; independently evaluated {evaluations} candidate scores; '
          f'{warnings_count} GP fits emitted warnings.')


if __name__ == '__main__':
    main()

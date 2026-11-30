"""Independently compare one replayed surrogate against a complete original BO run."""
import argparse
import json
from pathlib import Path
import sys
import zipfile


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--diagnostic', type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    import numpy as np
    from pttbo.applied import get_applied_problem
    from pttbo.infer import PTTRegressor
    from pttbo.bo import run_bo
    rec = json.loads(args.diagnostic.read_text(encoding='utf-8'))
    prefix = f"{rec['problem']}/{rec['split']}/{rec['seed']}/"
    with zipfile.ZipFile(args.archive) as z:
        design = json.loads(z.read(prefix + 'design.json'))
        original = json.loads(z.read(prefix + 'tt_tr.json'))
    captured = []; old = PTTRegressor.fit
    def fit(self, *a, **kw):
        result = old(self, *a, **kw); captured.append(self); return result
    PTTRegressor.fit = fit
    try:
        problem = get_applied_problem(rec['problem'], split_seed=rec['split'])
        result = run_bo(problem, 'tt_eilf', 21, 8, rec['seed'], rank=4, tr=True,
                        initial_X=np.asarray(design['X'], float))
    finally:
        PTTRegressor.fit = old
    np.testing.assert_allclose(result['X'], original['X'][:21], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result['y'], original['y'][:21], rtol=0, atol=1e-12)
    if len(captured) != 13:
        raise ValueError(f'expected 13 fits, got {len(captured)}')
    c = np.asarray(rec['candidates']); lb, ub = np.asarray(rec['model_lb']), np.asarray(rec['model_ub'])
    mu, sd = captured[-1].predict((c-lb)/(ub-lb))
    np.testing.assert_allclose(mu, rec['ptt']['mu'], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(sd, rec['ptt']['sd'], rtol=1e-9, atol=1e-10)
    print('Original 21-step trajectory and replayed PTT mean/std match.')


if __name__ == '__main__':
    main()

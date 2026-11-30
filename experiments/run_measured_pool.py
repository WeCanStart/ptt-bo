"""Optimize only measured configurations from Olympus or fixed-chain NAS CSV.

The optimizer sees candidate coordinates, but outcomes only after selection.
This is a finite-pool benchmark, not a continuous or laboratory experiment.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from pttbo.bo import ei_min
from pttbo.gp import ARDGP
from pttbo.infer import PTTRegressor
from pttbo.tt import FourierBasis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('agnp', 'photo_pce10', 'nasbench101_chain'), required=True)
    parser.add_argument('--data', type=Path, required=True, help='Olympus dataset data.csv')
    parser.add_argument('--method', choices=('ptt_ei', 'gp_ei', 'random'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--n-init', type=int, default=10)
    parser.add_argument('--budget', type=int, default=40)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.time()
    table = np.loadtxt(args.data, delimiter=',', ndmin=2)
    d, direction = {'agnp': (5, -1), 'photo_pce10': (4, 1), 'nasbench101_chain': (5, 1)}[args.dataset]
    nas = args.dataset == 'nasbench101_chain'
    if table.shape[1] != d + (2 if nas else 1) or not np.isfinite(table).all():
        parser.error('dataset must contain only numeric input columns followed by one measurement')
    # Repeated measurements of the exact same composition are combined into one
    # deterministic candidate; their average is revealed only when it is selected.
    raw_x, inverse, counts = np.unique(table[:, :d], axis=0, return_inverse=True, return_counts=True)
    outcomes = direction * np.bincount(inverse, weights=table[:, d]) / counts
    heldout = np.bincount(inverse, weights=table[:, d + 1]) / counts if nas else None
    low, high = raw_x.min(axis=0), raw_x.max(axis=0)
    if np.any(high <= low):
        parser.error('candidate coordinates must have nonconstant features')
    if not 2 <= args.n_init <= args.budget <= len(raw_x) or args.seed < 0:
        parser.error('require nonnegative seed and 2 <= n-init <= budget <= pool size')
    Xpool = (raw_x - low) / (high - low)
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(raw_x), size=args.n_init, replace=False).tolist()
    times, model = [0.] * args.n_init, None
    for iteration in range(args.budget - args.n_init):
        t0 = time.time()
        remain = np.setdiff1d(np.arange(len(raw_x)), chosen)
        if args.method == 'random':
            idx = int(rng.choice(remain))
        else:
            X, y = Xpool[chosen], outcomes[chosen]
            if args.method == 'ptt_ei':
                basis = [FourierBasis(5, .25) for _ in range(d)]
                new_model = PTTRegressor(basis, method='lafull', rank=4, prior='anova',
                                         seed=args.seed, maxiter=1500 if model is None else 250)
                new_model.fit(X, y, warm=model, reselect_beta=(model is None or iteration % 15 == 0))
                model = new_model
            else:
                new_model = ARDGP(seed=args.seed, n_restarts=1 if model is not None else 3)
                if model is not None:
                    new_model.p = model.p
                new_model.fit(X, y)
                model = new_model
            mu, sd = model.predict(Xpool[remain])
            idx = int(remain[np.argmax(ei_min(mu, sd, min(y)))])
        chosen.append(idx)
        times.append(time.time() - t0)
    record = dict(problem=('nasbench101_chain' if nas else 'olympus_' + args.dataset), method=args.method, seed=args.seed,
                  n_init=args.n_init, budget=args.budget, selected_indices=chosen,
                  X=Xpool[chosen].tolist(), X_original=raw_x[chosen].tolist(),
                  y=outcomes[chosen].tolist(), t=times, fopt=float(outcomes.min()),
                  measurement_direction='maximize' if direction == -1 else 'minimize',
                  data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  pool_size=len(raw_x), source_rows=len(table), wall=time.time() - started,
                  replicate_counts=counts[chosen].tolist(), python=platform.python_version(),
                  code_sha256={name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
                               for name in ('experiments/run_measured_pool.py', 'pttbo/bo.py', 'pttbo/tt.py',
                                            'pttbo/infer.py', 'pttbo/gp.py')})
    if nas:
        # The test accuracy is accessed once, only for the best validation architecture.
        selected = int(np.argmin(outcomes[chosen]))
        record['selected_index'] = selected
        record['heldout_loss'] = float(heldout[chosen[selected]])
        record['categorical_encoding'] = {'conv3x3-bn-relu': 0., 'conv1x1-bn-relu': .5, 'maxpool3x3': 1.}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(f'{args.dataset} {args.method}: best loss={min(record["y"]):.6g}; saved {args.output}')


if __name__ == '__main__':
    main()

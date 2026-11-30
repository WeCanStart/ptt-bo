"""Check paired predictions and summarize isolated primal/dual timings."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.batch / 'manifest.json').read_text(encoding='utf-8'))
    records = {}
    for d, n, seed, solver in plan['jobs']:
        path = a.batch / f'd{d}_n{n}_s{seed}_{solver}.json'
        r = json.loads(path.read_text(encoding='utf-8'))
        if (r['d'], r['n'], r['seed'], r['solver']) != (d, n, seed, solver):
            raise ValueError(f'Unexpected identity: {path}')
        records[d, n, seed, solver] = r
    rows = []
    for d in (6, 10, 20):
        for n in (20, 150):
            primals = [records[d, n, seed, 'primal'] for seed in (90, 91)]
            duals = [records[d, n, seed, 'dual'] for seed in (90, 91)]
            errors = []
            for primal, dual in zip(primals, duals):
                for name in ('mean', 'sd'):
                    x, y = np.asarray(primal[name]), np.asarray(dual[name])
                    if not np.allclose(x, y, rtol=3e-8, atol=1e-8):
                        raise ValueError(f'Prediction mismatch {d}/{n}/{primal["seed"]}/{name}')
                    errors.append(float(np.max(np.abs(x-y) / np.maximum(np.abs(x), 1e-30))))
            row = dict(d=d, n=n, p=primals[0]['p'], max_relative_error=max(errors))
            for label, group in (('primal', primals), ('dual', duals)):
                row[label + '_fit'] = statistics.median(x['fit_seconds'] for x in group)
                row[label + '_predict'] = statistics.median(x['predict_seconds'] for x in group)
                row[label + '_total'] = statistics.median(x['fit_seconds'] + x['predict_seconds'] for x in group)
                row[label + '_peak_mb'] = statistics.median(x['memory_after']['peak_working_set'] for x in group) / 2**20
            rows.append(row)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()

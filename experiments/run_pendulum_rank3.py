"""Compare two nominal ranks in the standard TR-PTT loop on fresh Pendulum splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import process_time

from run_pendulum_structure import (
    BUDGET, N_INIT, ROOT, BalancedPendulum, atomic_json, check_simulator, np, stats,
)
from pttbo.bo import run_bo

SPLITS = tuple(range(6600, 6624))


class PendulumObjective(BalancedPendulum):
    __call__ = BalancedPendulum.score


def unit(job):
    split, folder = job
    result = folder / f'{split}.json'
    if result.exists():
        return
    problem = PendulumObjective(split)
    seed = 858000 + split
    row = {}
    for rank in np.random.default_rng(seed).permutation([3, 4]):
        start = process_time()
        run = run_bo(prob=problem,
                     method='tt_eilf', budget=BUDGET, n_init=N_INIT, seed=seed, rank=int(rank),
                     tr=True, tt_kw={'lafull_solver': 'dual'})
        elapsed = process_time() - start
        x, y = run['X'], run['y']
        row[str(rank)] = dict(X=x.tolist(), y=y.tolist(), cpu_seconds=elapsed,
                              test=float(problem.score(x[y.argmin()][None], test=True)[0]))
    np.testing.assert_array_equal(row['3']['X'][:N_INIT], row['4']['X'][:N_INIT])
    np.testing.assert_array_equal(row['3']['y'][:N_INIT], row['4']['y'][:N_INIT])
    atomic_json(result, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check_simulator()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    files = ('experiments/run_pendulum_rank3.py', 'experiments/run_pendulum_structure.py',
             'pttbo/bo.py', 'pttbo/infer.py', 'pttbo/tt.py')
    manifest = dict(splits=list(SPLITS), n_init=N_INIT, budget=BUDGET, workers=8,
                    hashes={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error('manifest changed, use a fresh directory')
    atomic_json(manifest_path, manifest)
    with ProcessPoolExecutor(max_workers=8) as executor:
        list(executor.map(unit, [(s, folder) for s in SPLITS]))
    Y, elapsed = [], []
    for s in SPLITS:
        row = json.loads((folder / f'{s}.json').read_text())
        p = BalancedPendulum(s)
        measurements, times = [], []
        for rank in ('3', '4'):
            run = row[rank]
            pts, ys = np.array(run['X']), np.array(run['y'])
            np.testing.assert_allclose(p.score(pts), ys, atol=1e-7, rtol=0.)
            np.testing.assert_allclose(p.score(pts[[ys.argmin()]], test=True)[0], run['test'], atol=1e-7, rtol=0.)
            measurements.append(run['test'])
            times.append(run['cpu_seconds'])
        Y.append(measurements)
        elapsed.append(times)
    a, b = np.asarray(Y).T
    c, d = np.asarray(elapsed).T
    result = dict(mean_rank3=float(a.mean()), mean_rank4=float(b.mean()), delta=stats(a-b),
                  median_cpu_rank3=float(np.median(c)), median_cpu_rank4=float(np.median(d)),
                  median_cpu_ratio=float(np.median(c/d)), rank3_faster=int(np.count_nonzero(c < d)))
    atomic_json(folder / 'summary.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

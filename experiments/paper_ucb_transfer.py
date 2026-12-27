"""Apply the synthetic weights to the existing software search sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import run_regime as r
import regime_search as real
import synthetic_ucb as syn

NEW = ('tt-nosm@10', 'gp@4', 'gp@10')
DEST = r.a.ROOT / 'results' / 'ucb_transfer'


def inputs(task, seed):
    x, cost, shape, axes, key, _ = real.pool(task, seed)
    return x, -cost, shape, axes, key


def run(job):
    task, seed, arm = job
    target = real.path(task, seed, arm)
    if target.exists() and arm in NEW:
        return
    rec = syn.simulate(task, seed, arm, inputs=inputs, model_seed=seed)
    _, cost, _, _, key, index = real.pool(task, seed)
    hist = rec.pop('history')
    rec.update(rows=index[hist].tolist(), observed=cost[hist].tolist(), best=float(cost.min()))
    if arm in NEW:
        r.write(target, rec)
    else:
        original = json.loads(real.path(task, seed, arm.replace('@0','-greedy')).read_text())
        assert original['rows'] == rec['rows'] and original['mask'] == key, arm


def export():
    methods = (*real.ARMS, *NEW)
    rows, values, loss, masks = [], [], [], []
    for task in real.TASKS:
        for seed in r.SEEDS:
            _, cost, _, _, key, index = real.pool(task, seed)
            masks.append(key)
            pos = {v:i for i,v in enumerate(index)}
            for arm in methods:
                rec = json.loads(real.path(task, seed, arm).read_text())
                ids = rec['rows']
                assert len(set(ids)) == len(ids) == 128 and ids[:32] == index[:32].tolist()
                assert rec['mask'] == key and rec['seed'] == seed and rec['task'] == task
                obs = cost[[pos[i] for i in ids]]
                regret = (np.minimum.accumulate(obs) - cost.min()) / np.ptp(cost)
                np.testing.assert_array_equal(obs, rec['observed'])
                np.testing.assert_allclose(regret, rec['regret'], atol=1e-14)
                rows.append(ids)
                values.append(obs)
                loss.append(regret)
    dims = (len(real.TASKS), len(r.SEEDS), len(methods), 128)
    DEST.mkdir(exist_ok=True)
    np.savez_compressed(DEST/'search.npz', tasks=real.TASKS, seeds=list(r.SEEDS),
                        methods=methods, masks=masks, rows=np.array(rows,'i4').reshape(dims),
                        observed=np.array(values).reshape(dims), regret=np.array(loss).reshape(dims))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    if not args.export_only:
        with ProcessPoolExecutor(args.workers, initializer=r.setup) as pool:
            list(pool.map(run, [('vp9',8500,m) for m in ('tt-nosm@0','tt-nosm','gp')]))
            print('Replayed three reference histories.', flush=True)
            list(pool.map(run, [(t,s,m) for t in real.TASKS for s in r.SEEDS for m in NEW]))
    export()

"""Post-hoc sensitivity check. Reuse 4096 parameters; no re-training earlier budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed


def wait_windows(pids):
    """Wait for the memory-heavy stages to release their workers, without polling."""
    import ctypes
    api = ctypes.windll.kernel32
    api.OpenProcess.restype = ctypes.c_void_p
    handles = [ctypes.c_void_p(api.OpenProcess(0x00100000, False, pid)) for pid in pids]
    for handle in handles:
        if handle:
            if api.WaitForSingleObject(handle, 0xffffffff) != 0:
                raise OSError('Waiting for earlier process failed')
            api.CloseHandle(handle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stop', type=int, choices=(4096, 8192, 16384), default=8192)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--after-pid', type=int, nargs='+')
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if args.after_pid:
        print('Waiting for earlier processes', args.after_pid, flush=True)
        wait_windows(args.after_pid)

from run_completion_scaling import (ROOT, NAMES, REAL_SEEDS, path_for, data, old, save,
                                    read_json, evaluate, validate, prepare_model, np)
from scaling_gp import dense, predict, update

METHOD = 'gp-long'
SEEDS = REAL_SEEDS[:4]
SIZES = (4096, 8192, 16384)


def run(name, seed, stop):
    path = path_for(name, seed, METHOD)
    baseline = read_json(path_for(name, seed, 'gp-update'))
    row = read_json(path) if path.exists() else dict(name=name, seed=seed, method=METHOD,
                                                     checkpoints={}, mask=baseline['mask'])
    assert row['mask'] == baseline['mask']
    checks = row['checkpoints']
    if str(stop) in checks:
        return
    a = old(name, seed, 'gp')
    x0, y, test0, target = data(name, seed, a)
    wrapper = prepare_model(a['method'], a['rank'], tuple(a['shape']), tuple(a['ordered']), seed)
    x, test = wrapper.encode(x0), wrapper.encode(test0)
    for n in SIZES:
        if n > stop or str(n) in checks:
            continue
        prev = baseline['checkpoints']['4096'] if n == 4096 else checks[str(n//2)]
        meta = {}

        def fit():
            p = np.array(prev['params'])
            if n == 4096:
                p, info = update(x[:n], y[:n], p, maxiter=32)
                meta.update(info)
            meta['params'] = p.tolist()
            return dense(x[:n], y[:n], p)

        result = evaluate(a, prev, n, target, fit, lambda state: predict(state, test))
        checks[str(n)] = dict(result, **meta)
        save(row)


if __name__ == '__main__':
    validate()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run, name, seed, args.stop): (name, seed)
                for seed in SEEDS for name in NAMES}
        for i, future in enumerate(as_completed(jobs), 1):
            future.result()
            print(i, '/', len(jobs), *jobs[future], args.stop, flush=True)
    if args.publish:
        from summarize_completion_scaling import summarize
        summarize(ROOT/'results/completion_scaling', True)

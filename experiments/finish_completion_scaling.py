"""Drain the 8192/16384 queue while the 4096 producer is working, then publish."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import os
from pathlib import Path
import subprocess
import sys
import time

from run_completion_scaling import (ROOT, OUT, GPS, BASE, NAMES, REAL_SEEDS, path_for, job,
                                    complete, read_json, validate)


def ready(key, n, methods=GPS):
    for method in methods:
        f = path_for(*key, method)
        if not f.exists() or not complete(read_json(f), n):
            return False
    return True


def report(final=False):
    target = ROOT/'results/completion_scaling' if final else OUT/'report'
    subprocess.run([sys.executable, str(Path(__file__).with_name('summarize_completion_scaling.py')),
                    '--output', str(target), *(['--final'] if final else [])], check=True)


def memory_gib():
    if os.name != 'nt':
        return float('inf')
    import ctypes
    memory = (ctypes.c_ulonglong*8)()
    memory[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError('GlobalMemoryStatusEx failed')
    return min(memory[2], memory[4]) / 2**30


def stage(n, workers, producer):
    keys = [(name, seed) for seed in REAL_SEEDS for name in NAMES]
    todo = [key for key in keys if not ready(key, n)]
    pending = {}
    last_report = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while todo or pending:
            for key in todo.copy():
                if len(pending) >= workers:
                    break
                if producer and not ready(key, n//2):
                    continue
                # Allow space for simultaneous dense factorizations and leave desktop headroom.
                if memory_gib() < 1.5 + (len(pending)+1)*(2.45 if n == 16384 else 1.12):
                    break
                pending[pool.submit(job, *key, 'gp', n)] = key
                todo.remove(key)
            if pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
                    key = pending.pop(f)
                    if not ready(key, n):
                        raise RuntimeError(f'Incomplete write for {key} {n}')
                    print(n, len(keys)-len(todo)-len(pending), '/', len(keys), *key, flush=True)
            elif todo:
                if producer and producer.poll() is not None and not all(ready(k, n//2) for k in todo):
                    raise RuntimeError('4096 process ended early. Resume without --producer-pid.')
                time.sleep(30)
            if time.monotonic()-last_report > 600:
                report()
                last_report = time.monotonic()
    report()


class WindowsProcess:
    def __init__(self, pid):
        import ctypes
        self.api = ctypes.windll.kernel32
        self.api.OpenProcess.restype = ctypes.c_void_p
        self.handle = ctypes.c_void_p(self.api.OpenProcess(0x00100000, False, pid))

    def poll(self):
        return None if self.handle and self.api.WaitForSingleObject(self.handle, 0) == 258 else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--producer-pid', type=int, help='Running Windows process for gp --stop 4096')
    args = parser.parse_args()
    validate()
    producer = WindowsProcess(args.producer_pid) if args.producer_pid else None
    if not all(ready((name, seed), 16384, BASE) for seed in REAL_SEEDS for name in NAMES):
        raise RuntimeError('Run the base stage first')
    stage(8192, 3, producer)
    stage(16384, 2, None)
    report(final=True)
    print('Finished', flush=True)

"""Small, restartable process queue. Windows workers share no mutable model state."""
import argparse
import ctypes
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from threading import Thread
from queue import Queue, Empty

from run_structure_day import ROOT, OUT, jobs, methods, path_for, sha256


def missing(key):
    return [m for m in methods(*key[:2]) if not path_for(*key, m).exists()]


def resource_sample():
    if os.name == 'nt':
        api = ctypes.windll.kernel32
        mem = (ctypes.c_ulonglong*8)()
        mem[0] = 64
        if not api.GlobalMemoryStatusEx(ctypes.byref(mem)):
            raise OSError('GlobalMemoryStatusEx failed')
        a, b, c = [ctypes.c_ulonglong() for _ in range(3)]
        if not api.GetSystemTimes(ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)):
            raise OSError('GetSystemTimes failed')
        return a.value, b.value+c.value, mem[0] >> 32, min(mem[2], mem[4])/2**30
    return 0, 0, 0, float('inf')


class Process:
    def __init__(self, slot, done):
        self.slot = slot
        self.key = None
        self.done = done
        self.p = subprocess.Popen([sys.executable, '-u', str(ROOT/'experiments/run_structure_day.py'),
                                   '--worker'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self.thread = Thread(target=self.listen, daemon=True)
        self.thread.start()

    def listen(self):
        for line in self.p.stdout:
            msg = line.strip()
            if msg in ('DONE', 'FAILED'):
                self.done.put((self.slot, msg))
            else:
                print(self.slot, msg, flush=True)
        self.done.put((self.slot, 'EXIT'))

    def start(self, key):
        self.key = key
        self.p.stdin.write(json.dumps(key)+'\n')
        self.p.stdin.flush()


def publish():
    script = ROOT/'experiments/summarize_structure_day.py'
    if script.exists():
        subprocess.run([sys.executable, str(script)], check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours', type=float, default=22)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--after-pid', type=int)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if os.name == 'nt':
        import msvcrt
        lock = (OUT/'queue.lock').open('a+b')
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    if args.after_pid:
        api = ctypes.windll.kernel32
        api.OpenProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(api.OpenProcess(0x00100000, False, args.after_pid))
        if h:
            print('Waiting for pilot', args.after_pid, flush=True)
            api.WaitForSingleObject(h, 0xffffffff)
            api.CloseHandle(h)
    files = ('experiments/structure_tasks.py', 'experiments/run_structure_day.py',
             'pttbo/multiscale_tt.py', 'experiments/scaling_gp.py')
    manifest = {f: sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    seal = OUT/'code.json'
    if seal.exists() and json.loads(seal.read_text()) != manifest:
        raise ValueError('Computation changed. Check cached trajectories before resuming.')
    seal.write_text(json.dumps(manifest, indent=2))
    stop = time.monotonic()+3600*args.hours
    queue = deque(k for k in jobs() if missing(k))
    print(len(queue), 'pending panels', flush=True)
    done, workers, retries = Queue(), {}, set()
    idle, total, _, _ = resource_sample()
    last_report = time.monotonic()
    serial = 0
    while queue or workers:
        now = time.monotonic()
        if now >= stop and queue:
            print('Time window ended, leaving unstarted panels for resume', len(queue), flush=True)
            queue.clear()
        a, b, memory, available = resource_sample()
        cpu = 100*(1-(a-idle)/max(1, b-total)) if b > total else 0
        idle, total = a, b
        if os.name == 'nt':
            # If other applications already occupy the soft target, keep one small worker.
            reserve = 0 if memory >= 68 or available < 3.5 or cpu > 64 else 1
            ceiling = min(args.workers, len(workers)+reserve)
            if memory >= 71 or cpu > 72 or available < 3.:
                ceiling = max(1, len(workers)-1)
            if memory > 85 or available < 1.8 or cpu > 90:
                ceiling = 0
            elif not workers:
                ceiling = max(1, ceiling)
        else:
            ceiling = args.workers
        if queue and len(workers) < ceiling:
            serial += 1
            workers[serial] = Process(serial, done)
            print('Worker', serial, 'CPU', round(cpu), 'RAM', memory, 'free GiB', round(available, 1), flush=True)
        for slot, worker in list(workers.items()):
            if worker.key is not None:
                continue
            if len(workers) > ceiling or not queue:
                worker.p.stdin.close()
                del workers[slot]
                continue
            worker.start(queue.popleft())
        if not workers and not queue:
            break
        try:
            slot, msg = done.get(timeout=15)
        except Empty:
            continue
        if slot not in workers:
            continue
        worker = workers[slot]
        key = worker.key
        worker.key = None
        if msg == 'EXIT':
            del workers[slot]
        if key is not None:
            absent = missing(key)
            print(time.strftime('%H:%M:%S'), *key, msg, 'pending', len(queue),
                  'missing', absent, flush=True)
            if absent and key not in retries and now < stop:
                retries.add(key)
                queue.append(key)
        if time.monotonic()-last_report > 1200:
            publish()
            last_report = time.monotonic()
    publish()
    incomplete = {str(k): missing(k) for k in jobs() if missing(k)}
    print('Remaining panels:', len(incomplete), flush=True)
    (OUT/'incomplete.json').write_text(json.dumps(incomplete, indent=2))


if __name__ == '__main__':
    main()

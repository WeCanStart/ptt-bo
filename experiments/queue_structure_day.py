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

STUDY = 'structure_day'
is_complete = Path.exists


def missing(key):
    return [m for m in methods(*key[:2]) if not is_complete(path_for(*key, m))]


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


def worker_limit(active, maximum, cpu, free):
    """CPU hysteresis and machine-wide GiB headroom, including the commit limit."""
    if free < 1.8 or cpu > 93:
        return 0
    if free < 2.8 or cpu > 75:
        return min(maximum, max(1, active-1))
    if cpu < 66 and free >= 3.6:
        return min(maximum, active + (2 if free >= 4.5 else 1))
    return min(maximum, max(1, active))


class Process:
    def __init__(self, slot, done):
        self.slot = slot
        self.key = None
        self.done = done
        self.p = subprocess.Popen([sys.executable, '-u', str(ROOT/f'experiments/run_{STUDY}.py'),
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
    script = ROOT/f'experiments/summarize_{STUDY}.py'
    if script.exists():
        subprocess.run([sys.executable, str(script)], check=False)


def main():
    global STUDY, OUT, jobs, methods, path_for, is_complete
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axis', action='store_true', help='Run the independent axis-selection ablations')
    parser.add_argument('--hours', type=float, default=22)
    parser.add_argument('--workers', type=int, default=13)
    parser.add_argument('--after-pid', type=int)
    args = parser.parse_args()
    if args.axis:
        import run_axis_study as study
        STUDY = 'axis_study'
        OUT, jobs, methods, path_for, is_complete = (study.OUT, study.jobs, study.methods,
                                                      study.path_for, study.complete)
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
    if args.axis:
        files += ('experiments/axis_cases.py','experiments/run_axis_study.py',
                  'pttbo/axis_tt.py','pttbo/tensor_completion.py','pttbo/torch_discrete.py',
                  'experiments/run_completion_transfer.py','experiments/run_tensor_completion.py')
    manifest = {f: sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    seal = OUT/'code.json'
    if seal.exists() and json.loads(seal.read_text()) != manifest:
        raise ValueError('Computation changed. Check cached trajectories before resuming.')
    seal.write_text(json.dumps(manifest, indent=2))
    stop = time.monotonic()+3600*args.hours
    queue = deque(k for k in jobs() if missing(k))
    print(len(queue), 'pending panels', flush=True)
    began = time.monotonic()
    initial = len(queue)
    done, workers, retries = Queue(), {}, set()
    idle, total, _, _ = resource_sample()
    last_report = time.monotonic()
    next_sample, ceiling = 0., 0
    serial = 0
    while queue or workers:
        now = time.monotonic()
        if now >= stop and queue:
            print('Time window ended, leaving unstarted panels for resume', len(queue), flush=True)
            queue.clear()
        if now >= next_sample:
            a, b, memory, available = resource_sample()
            cpu = 100*(1-(a-idle)/max(1, b-total)) if b > total else 0
            idle, total = a, b
            ceiling = (worker_limit(len(workers), args.workers, cpu, available)
                       if os.name == 'nt' else args.workers)
            next_sample = now+6
        while len(workers) < ceiling and len(queue) > sum(w.key is None for w in workers.values()):
            serial += 1
            workers[serial] = Process(serial, done)
            print('Worker', serial, 'CPU', round(cpu), 'RAM', memory, 'free GiB', round(available, 1), flush=True)
        for slot, worker in list(workers.items()):
            if worker.key is not None:
                continue
            while queue and not missing(queue[0]):
                queue.popleft()
            if len(workers) > ceiling or not queue:
                worker.p.stdin.close()
                del workers[slot]
                continue
            worker.start(queue.popleft())
        if not workers and not queue:
            break
        try:
            slot, msg = done.get(timeout=max(.1, next_sample-time.monotonic()))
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
            print(time.strftime('%H:%M:%S'), *key, msg, 'workers', len(workers),
                  'CPU', round(cpu), 'free GiB', round(available, 1), 'pending', len(queue),
                  'missing', absent, flush=True)
            if initial-len(queue) >= 100 and not absent:
                used = (time.monotonic()-began)/3600
                print('Estimated remaining hours',round(used*(len(queue)+len(workers)-1)/
                      max(1,initial-len(queue)-len(workers)+1),2),flush=True)
            if absent and key not in retries and now < stop:
                retries.add(key)
                queue.append(key)
        if time.monotonic()-last_report > 600:
            publish()
            last_report = time.monotonic()
    publish()
    incomplete = {str(k): missing(k) for k in jobs() if missing(k)}
    print('Remaining panels:', len(incomplete), flush=True)
    (OUT/'incomplete.json').write_text(json.dumps(incomplete, indent=2))


if __name__ == '__main__':
    main()

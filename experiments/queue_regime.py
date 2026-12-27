"""Restartable panel queue. One dispatcher per disjoint set of tasks."""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import json,time,traceback,os
from contextlib import contextmanager
import run_regime as r
from queue_structure_day import resource_sample


@contextmanager
def lock(name):
    (r.OUT/'logs').mkdir(parents=True,exist_ok=True)
    with (r.OUT/'logs'/f'{name}.lock').open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def sizes(task):
    return (*r.BUDGETS[:4],8192) if task in ('ff-banks','hsqldb') else r.BUDGETS


def max_budget(task):
    return sizes(task)[-1]


def methods(task):
    return (*r.REF,*r.TT) if task in r.CODECS else (*r.REF,'gp-raw','trees-raw',*r.TT)


def jobs(tasks,seeds):
    for seed in seeds:
        for task in tasks:
            limit=max_budget(task)
            # Delay the dense 2 GiB solves until medium-size comparisons finish.
            refs=tuple(m for m in methods(task) if m not in r.TT)
            yield task,seed,refs,4096
            yield task,seed,r.TT[:9],limit
            yield task,seed,r.TT[9:17],limit
            yield task,seed,r.TT[17:],limit
    for seed in seeds:
        for task in tasks:
            if max_budget(task)>4096:
                yield task,seed,tuple(m for m in methods(task) if m not in r.TT),max_budget(task)


def missing(job):
    task,seed,arms,limit=job
    needed={str(n) for n in sizes(task) if n<=limit}
    result=[]
    for m in arms:
        p=r.path(task,seed,m)
        if not p.exists() or not needed<=json.loads(p.read_bytes())['checkpoints'].keys():
            result.append(m)
    return result


def perform(job):
    task,seed,arms,limit=job
    arms=missing(job)
    if not arms:return []
    budgets=tuple(n for n in sizes(task) if n<=limit)
    try:
        r.run(task,seed,arms,budgets)
    except Exception:
        traceback.print_exc()
        for m in missing(job):
            try:r.run(task,seed,[m],budgets)
            except Exception:
                print('Failed',task,seed,m,flush=True)
                traceback.print_exc()
    return missing(job)


def run_stage(jobs,workers,heavy,worker=perform,initializer=r.setup):
    todo=list(jobs)
    if not todo:return
    count=len(todo)
    print('Stage','large' if heavy else 'main','scheduled',count,flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=initializer) as pool:
        running={}
        idle,tot,*_=resource_sample()
        while running or todo:
            it,tt,used,free=resource_sample()
            cpu=100*(1-(it-idle)/max(1,tt-tot))
            idle,tot=it,tt
            if (todo and len(running)<workers and free>(3.6 if heavy else 2.5)
                    and (not running or cpu<71)):
                key=todo.pop(0)
                running[pool.submit(worker,key)]=key
            if not running:
                if todo:time.sleep(10)
                continue
            done,_=wait(running,timeout=2,return_when=FIRST_COMPLETED)
            for f in done:
                key=running.pop(f)
                try:miss=f.result()
                except Exception:
                    traceback.print_exc()
                    miss=missing(key) if worker==perform else list(key[2])
                print(time.strftime('%H:%M:%S'),count-len(todo)-len(running),'/',count,*key[:2],
                      key[2][0],len(running),'active',round(free,1),'GiB free','missing',miss,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+')
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--repeats',type=int,default=16)
    parser.add_argument('--name',required=True)
    parser.add_argument('--after',nargs='*',default=[],help='wait for other task locks')
    args=parser.parse_args()
    for task in args.after:
        print('Waiting for',task,flush=True)
        while True:
            try:
                with lock(task):break
            except OSError:time.sleep(60)
    from contextlib import ExitStack
    with ExitStack() as stack:
        for task in sorted(args.tasks):stack.enter_context(lock(task))
        schedule=list(jobs(args.tasks,range(8500,8500+args.repeats)))
        def heavy(k):return k[-1]>4096 and k[2][0]=='gp'
        def todo(h):return [k for k in schedule if heavy(k)==h and missing(k)]
        for _ in range(2):
            run_stage(todo(False),args.workers,False)
            if todo(True):
                while True:
                    try:
                        handle=lock('large')
                        handle.__enter__()
                        break
                    except OSError:time.sleep(30)
                try:run_stage(todo(True),1,True)
                finally:handle.__exit__(None,None,None)
            if not todo(False) and not todo(True):break
        remaining=[(k[0],k[1],missing(k),k[-1]) for k in schedule if missing(k)]
        r.write(r.OUT/'logs'/f'{args.name}-missing.json',remaining)
        print('Missing',len(remaining),flush=True)


if __name__=='__main__':main()

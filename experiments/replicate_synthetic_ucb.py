"""Additional independent replication. This cohort is not pooled with the first 128."""
from concurrent.futures import ProcessPoolExecutor
import time
import synthetic_ucb as s
import run_regime as r

ARMS=('tt@10','tt@0','variance','gp@4','gp@10','gp-ei','ensemble@4')
SEEDS=range(20000,20512)
TASK='invert-3'


def main():
    with s.q.lock('synthetic-replication'):
        while True:
            try:
                with s.q.lock('synthetic-confirm'):break
            except OSError:time.sleep(15)
        jobs=[(TASK,i,(m,),128) for i in SEEDS for m in ARMS if not s.path(TASK,i,m).exists()]
        print(time.ctime(),len(jobs),'pending',flush=True)
        with ProcessPoolExecutor(max_workers=11,initializer=r.setup) as pool:
            for i,_ in enumerate(pool.map(s.work,jobs),1):
                if i%200==0:print(time.ctime(),i,'/',len(jobs),flush=True)
        if any(not s.path(TASK,i,m).exists() for i in SEEDS for m in ARMS):
            raise RuntimeError('missing results')
        print(time.ctime(),'Complete',flush=True)


if __name__=='__main__':main()

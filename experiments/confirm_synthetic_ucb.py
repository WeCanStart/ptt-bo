"""Independent confirmation. Fixed before reading any of the test values."""
import synthetic_ucb as s
import run_regime as r
from concurrent.futures import ProcessPoolExecutor
from queue_structure_day import resource_sample
import time

ARMS=tuple('tt@10 tt@0 tt variance frozen@10 frozen@20 shuffled@10 gp@4 gp@10 gp-ei additive@20 hamming@20 trees@10 ensemble@4 ensemble@20 sptt protes random'.split())
SETS={'invert-3':(12000,128),'fixed-3':(13000,64),
      'permute-3':(14000,32),'perturb-3':(15000,32)}


def main():
    jobs=[(task,i,(m,),128) for task,(first,count) in SETS.items()
          for i in range(first,first+count) for m in ARMS if not s.path(task,i,m).exists()]
    print(time.ctime(),len(jobs),'pending',flush=True)
    with s.q.lock('synthetic-confirm'),ProcessPoolExecutor(max_workers=11,initializer=r.setup) as pool:
        for i,_ in enumerate(pool.map(s.work,jobs),1):
            if i%100==0:print(time.ctime(),i,'/',len(jobs),round(resource_sample()[3],2),'GiB free',flush=True)
    if any(not s.path(t,i,m[0]).exists() for t,i,m,_ in jobs):raise RuntimeError('missing results')
    print(time.ctime(),'Complete',flush=True)


if __name__=='__main__':main()

"""Black-box preset selection. Costs and physical responses are hidden from all models."""
import argparse,hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import synthetic_ucb as bo
from synthetic_ucb import r

ROOT=r.OUT.parent/'preset_search'
SHAPE=(16,16,16)
TASKS=('line','thrust','bridge','combiner','balance','polar')
EARLY=('tt@0','tt@4','tt@10','frozen@10','gp','gp@4','gp-ei')

def objective(task,seed,x):
    rng=np.random.default_rng([26031,seed,(TASKS+('gain',)).index(task)])
    i,j,k=x.T
    def catalog(typ):
        z=rng.uniform(.5,1.5,16)
        if typ=='boost':
            z[rng.integers(16)]=rng.uniform(3.5,5)
        return z
    if task=='gain':
        # Same combiner without a designated exceptional level on either side.
        amps=rng.lognormal(0,.65,(2,16))
        phase=rng.uniform(-.7,.7,(2,16))
        d=phase[0,i]-phase[1,j]+rng.uniform(-1,1,16)[k]
        return combine(amps[0,i],amps[1,j],d)
    a,b=catalog('boost')[i],catalog('boost')[j]
    c=catalog('normal')[k]
    if task=='line':
        # Two serial machines and an output contract. No inventory carried.
        return np.minimum(a,b)*(.8+.4*c)-.36*(a+b)-.08*(a-b)**2
    if task=='thrust':
        # Two offset propellers. Useful forward thrust minus yaw and drag penalties.
        return a+b-.9*(a-b)**2-.25*((a+b)/5-c)**2
    if task=='bridge':
        # Voltage across a tunable load in a series AC circuit with opposing reactances.
        return c/((.25+c)**2+(a-b)**2)
    if task=='combiner':
        # Difference of output powers at the bright and dark ports of a hybrid.
        phase=rng.uniform(-.7,.7,(2,16))
        d=phase[0,i]-phase[1,j]+rng.uniform(-1,1,16)[k]
        return combine(a,b,d)
    if task=='balance':
        # Three drive heads on a rotating shaft with discrete counterweights.
        vectors=rng.normal(size=(3,16,2))
        return -np.square(vectors[0,i]+vectors[1,j]+vectors[2,k]).sum(1)
    if task=='polar':
        # Transmitter, receiver and rotator presets. Signed differential power.
        u,v,w=rng.uniform(0,np.pi,(3,16))
        a,b=rng.uniform(.2,1,(2,16))
        return a[i]*b[j]*np.cos(2*(u[i]+w[k]-v[j]))
    raise KeyError(task)

def combine(a,b,d):
    # 0.45 times sum-port power minus 1.55 times difference-port power.
    return 2*a*b*np.cos(d)-.55*(a*a+b*b)

@lru_cache(maxsize=3)
def inputs(task,seed):
    x=np.indices(SHAPE).reshape(3,-1).T
    x=np.random.default_rng([7321,seed]).permutation(x,axis=0)
    y=objective(task,seed,x)
    assert np.isfinite(y).all() and np.count_nonzero(y==y.max())==1
    key=hashlib.sha256(x.astype('<i8').tobytes()+y.astype('<f8').tobytes()).hexdigest()
    return x,y,SHAPE,(),key

def path(task,seed,m):
    return ROOT/task/f'{seed}_{m}.json'

def work(job):
    t,i,m=job
    p=path(t,i,m)
    if not p.exists():
        r.write(p,bo.simulate(t,i,m,inputs=inputs,model_seed=i))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',default=TASKS)
    p.add_argument('--arms',nargs='+',default=EARLY)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--first',type=int,default=33000)
    p.add_argument('--count',type=int,default=12)
    args=p.parse_args()
    jobs=[(t,i,m) for i in range(args.first,args.first+args.count) for t in args.tasks
           for m in args.arms if not path(t,i,m).exists()]
    print('Pending',len(jobs),flush=True)
    if jobs:
        with ProcessPoolExecutor(args.workers,initializer=r.setup) as pool:
            list(pool.map(work,jobs))
    print('Completed',len(jobs),flush=True)

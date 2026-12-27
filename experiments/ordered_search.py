"""Paired search on four synthetic systems with ordered controls."""
import run_regime as r
import synthetic_ucb as s
import numpy as np
from structure_tasks import points
import hashlib
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path

ARMS=('tucker','tucker@0','gp','gp-ei','additive','trees','tt','tt@0','sptt','random')
TASKS=('arm','phase','heat','schedule')
EXTRA=('rotors',)
SEEDS=range(31000,31024)
DEST=Path(__file__).resolve().parents[1]/'results'/'ordered_search'
CACHE=r.OUT.parent/'ordered_search'


def endpoint(angle, lengths):
    return np.exp(1j*np.cumsum(angle,axis=-1)) @ lengths


def objective(task, u, seed):
    rng=np.random.default_rng([1442,seed,(TASKS+EXTRA).index(task)])
    if task=='rotors':
        theta=2*np.pi*u*15/16
        preferred=rng.uniform(-np.pi,np.pi,24)
        return np.cos(theta-preferred).sum(1)+.6*np.cos(np.diff(theta,axis=1)).sum(1)
    if task=='arm':
        lengths=rng.uniform(.6,1.4,4)
        target=endpoint(rng.uniform(-np.pi/2,np.pi/2,4),lengths)
        return -abs(endpoint((u-.5)*np.pi,lengths)-target)**2
    if task=='phase':
        theta=2*np.pi*u*7/8+rng.uniform(-np.pi,np.pi,4)
        return abs(1+np.exp(1j*theta).sum(axis=1))**2
    if task=='heat':
        h=np.full(len(u),.4)
        score=np.zeros(len(u))
        phase=rng.uniform(0,2*np.pi)
        alpha=rng.uniform(.5,.8)
        tariff=rng.uniform(.5,1.5,12)
        for t in range(12):
            h=alpha*h+(1-alpha)*u[:,t]
            target=.55+.23*np.sin(2*np.pi*t/12+phase)
            score-=(h-target)**2+.035*tariff[t]*u[:,t]
        return score
    if task=='schedule':
        benefit=rng.uniform(.5,1.8,12)
        cost=rng.uniform(.5,1.8,12)
        return (benefit*np.log1p(4*u)-cost*u).sum(1)-.6*(np.diff(u,axis=1)**2).sum(1)
    raise ValueError(task)


@lru_cache(maxsize=3)
def inputs(task,seed):
    if task in ('arm','phase'):
        shape=(8,)*4
        x=np.indices(shape).reshape(4,-1).T
        x=np.random.default_rng([907,seed]).permutation(x,axis=0)
    else:
        shape=(16,)*(24 if task=='rotors' else 12)
        x=points(shape,seed,4096,907)
    y=objective(task,x/(shape[0]-1),seed)
    assert np.isfinite(y).all() and np.ptp(y)>0
    key=hashlib.sha256(x.astype('<i8').tobytes()+y.astype('<f8').tobytes()).hexdigest()
    return x,y,shape,tuple(range(len(shape))),key


def path(task,seed,m):
    return CACHE/task/f'{seed}_{m}.json'


def run(job):
    t,i,m=job
    target=path(t,i,m)
    if not target.exists():
        r.write(target,s.simulate(t,i,m,inputs=inputs,model_seed=i))
    return t,i,m


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--extra',action='store_true')
    args=p.parse_args()
    tasks=EXTRA if args.extra else TASKS
    jobs=[(t,i,m) for i in SEEDS for t in tasks for m in ARMS if not path(t,i,m).exists()]
    print('Pending',len(jobs),flush=True)
    with ProcessPoolExecutor(args.workers,initializer=r.setup) as pool:
        for j,_ in enumerate(pool.map(run,jobs),1):
            if j%120==0:print(j,flush=True)
    print('Done',flush=True)

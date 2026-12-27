"""Finite observed-set optimization. The target is minimum measured runtime."""
import run_regime as r
import queue_regime as q
from regime_inputs import software
import numpy as np
from scipy.special import ndtr
import hashlib,time,traceback
from functools import lru_cache

TASKS=('vp9','vp8','opus','lrzip','hsqldb')
ARMS=('tt','tt-nosm','axis','tucker','qtt','gp','gp-ei','additive','trees','random',
      'axis-greedy','tucker-greedy','tt-nosm-greedy',
      *(m for m in r.TT if m not in ('tt','tt-nosm','axis','tucker','qtt')))


@lru_cache(maxsize=1)
def pool(task,seed):
    x,y,_,axes=software(task)
    index=np.random.default_rng([seed,59]).choice(len(x),4096,replace=False)
    shape=tuple(map(int,x.max(0)+1))
    signature=hashlib.sha256(index.astype('<i8').tobytes()+x[index].astype('<i8').tobytes()
                             +y[index].astype('<f8').tobytes()).hexdigest()
    return x[index],y[index],shape,axes,signature,index


def path(task,seed,m):
    return r.OUT/'search'/task/f'{seed}_{m}.json'


def choose(method,shape,axes,seed,x,y):
    a=r.a
    kind=method.removesuffix('-greedy')
    sel=a.choose_bases(shape,[j for j in axes if shape[j]>=4],x,y,seed)
    if kind.startswith('gp'):
        return a.GP((2,)*a.gp_features(x,shape,axes).shape[1])
    if kind=='trees':return a.Trees(seed)
    if kind=='additive':return r.Additive(shape,axes)
    if kind=='sptt':
        model=a.prepare_model('sptt',3,shape,axes,seed)
        model.config=a.replace(model.config,steps=30,update_steps=12)
        return model
    if kind=='ensemble':
        return [a.make_tt('tucker-mean',shape,axes,seed+100*j+5,sel,3) for j in range(4)]
    if kind in ('linear','cosine','lagrange'):
        sel=([kind]*len(shape),*sel[1:])
        kind='axis'
    return a.make_tt(kind,shape,axes,seed,sel,3)


def search(task,seed,m):
    x,cost,shape,axes,key,index=pool(task,seed)
    y=(cost[:32].mean()-cost)/max(cost[:32].std(),1e-10)
    history=list(range(32))
    tic=time.process_time()
    random=np.random.default_rng([seed,93])
    model=None if m=='random' else choose(m,shape,axes,seed,x[:32],y[:32])
    xx=r.a.gp_features(x,shape,axes) if m.startswith('gp') or m=='trees' else x
    for n in range(32,128,4):
        ids=np.asarray(history)
        candidates=np.setdiff1d(np.arange(len(y)),ids,assume_unique=True)
        if m=='random':
            history.extend(map(int,random.choice(candidates,4,replace=False)))
            continue
        train,v,test=xx[ids],y[ids],xx[candidates]
        steps=80 if n==32 else 8
        if m=='additive':
            if n%16==0:p=model.fit_params(train,v)
            mu,var=model.moments(train,v,test,p)
        elif m=='ensemble':
            preds=[]
            for j,net in enumerate(model):
                boot=np.random.default_rng([seed,n,j]).integers(n,size=n)
                net.fit(train[boot],v[boot],steps)
                preds.append(net.predict(test)[0])
            mu,var=np.mean(preds,axis=0),np.var(preds,axis=0)
        else:
            if m=='sptt':model.fit(train,v)
            else:model.fit(train,v,steps)
            mu,var=model.predict(test)
        if not np.all(np.isfinite(mu+var)) or np.min(var)<-1e-8:
            raise FloatingPointError((task,seed,m,n))
        sd=np.sqrt(np.maximum(0,var))
        if m=='gp-ei':
            gap=mu-v.max()
            ratio=gap/np.maximum(sd,1e-15)
            score=gap*ndtr(ratio)+sd*np.exp(-.5*ratio**2)/np.sqrt(2*np.pi)
        else:score=mu if m.endswith('-greedy') else mu+sd
        history.extend(map(int,candidates[np.argsort(-score,kind='stable')[:4]]))
    assert len(history)==len(set(history))==128
    loss=(np.minimum.accumulate(cost[history])-cost.min())/np.ptp(cost)
    r.write(path(task,seed,m),dict(seed=seed,task=task,method=m,mask=key,
            rows=index[history].tolist(),regret=loss.tolist(),observed=cost[history].tolist(),
            best=float(cost.min()),cpu=time.process_time()-tic))


def work(job):
    task,seed,methods,_=job
    failed=[]
    for m in methods:
        if path(task,seed,m).exists():continue
        try:search(task,seed,m)
        except Exception:
            failed.append(m)
            traceback.print_exc()
    return failed


def schedule(workers):
    with q.lock('search'):
        for _ in range(2):
            jobs=[(task,s,ARMS[j:j+5],128) for s in r.SEEDS for task in TASKS
                  for j in range(0,len(ARMS),5)
                  if not all(path(task,s,m).exists() for m in ARMS[j:j+5])]
            if not jobs:break
            q.run_stage(jobs,workers,False,work)
        missed=[(t,s,m) for t in TASKS for s in r.SEEDS for m in ARMS if not path(t,s,m).exists()]
        r.write(r.OUT/'logs'/'search-missing.json',missed)
        print('Missing',len(missed),flush=True)


if __name__=='__main__':
    import sys
    schedule(int(sys.argv[1]) if len(sys.argv)>1 else 2)

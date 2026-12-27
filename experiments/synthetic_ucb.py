"""Paired finite-grid maximization with an unchanged AxisTT training path."""
import run_regime as r
import queue_regime as q
import regime_search as bo
import numpy as np
from scipy.special import ndtr
import argparse,hashlib,time,json
from functools import lru_cache

OUT=r.OUT.parent/'synthetic_ucb'
SHAPES={2:(64,64),3:(16,)*3,4:(8,)*4,6:(4,)*6}


def function(task,seed):
    name,order=task.split('-')
    shape=SHAPES[int(order)]
    rng=np.random.default_rng([17291,seed])
    x=np.indices(shape).reshape(len(shape),-1).T
    axes=()
    def factors():
        return np.array([rng.normal(size=n)[x[:,j]] for j,n in enumerate(shape)])
    a=factors()
    if name=='fixed':
        assert order=='3'
        # Two inverting positions, all remaining levels have positive gain.
        u=np.r_[-3.,np.linspace(.25,1.35,15)]
        v=np.linspace(.25,1.35,16)
        y=u[x[:,0]]*u[x[:,1]]*v[x[:,2]]
    elif name in ('perturb','permute'):
        assert order=='3'
        _,base,_,_=function('invert-3',seed)
        if name=='permute':
            y=np.transpose(base.reshape(shape),rng.permutation(3)).ravel()
        else:
            b=factors()
            y=base+.25*np.prod(b,axis=0)
    elif name=='cascade':
        y=np.prod(1+.6*a,axis=0)
    elif name=='switch':
        y=np.prod(np.where(a>0,1.,-1.)*(.25+abs(a)),axis=0)
    elif name=='double':
        y=np.prod(1+.7*a,axis=0)+np.prod(1+.7*factors(),axis=0)
    elif name=='chain':
        y=np.sum(a[:-1]*a[1:],axis=0)
    elif name=='arms':
        axes=(1,)
        phase=2*np.pi*x[:,1]/shape[1]
        y=a[0]*np.cos(phase)+factors()[0]*np.sin(phase)
    elif name=='rare':
        y=np.prod(np.where(a>1.,1.8,1.)+.1*a,axis=0)
    elif name in ('invert','twin','polarity','gated','sign','modes','skew'):
        # A chain of amplifiers: some settings invert the phase.
        vals=[]
        for j,n in enumerate(shape):
            amp=rng.uniform(.25,1.35,n)
            if j<2:
                neg={'invert':1,'twin':2,'polarity':n//2,'gated':1,
                     'sign':n//2,'modes':n//4,'skew':3}[name]
                mult={'invert':3.,'twin':2.5,'polarity':2.,'gated':5.,
                      'sign':1.,'modes':2.,'skew':1.}[name]
                amp[:neg]=-mult*rng.uniform(.85,1.25,neg)
                if name in ('sign','skew'):amp[:neg]=-rng.uniform(.5,2.4,neg)
            vals.append(rng.permutation(amp)[x[:,j]])
        y=np.prod(vals,axis=0)
    elif name=='ripple':
        axes=tuple(range(len(shape)))
        theta=rng.uniform(0,2*np.pi,len(shape))[:,None]+2*np.pi*x.T/np.array(shape)[:,None]
        y=np.prod(1+.9*np.cos(theta)+.4*np.sin(3*theta),axis=0)
    else:raise KeyError(name)
    return x,y,shape,axes


@lru_cache(maxsize=2)
def data(task,seed):
    x,y,shape,axes=function(task,seed)
    assert len(y)==4096 and np.isfinite(y).all() and np.ptp(y)>0
    perm=np.random.default_rng([39013,seed]).permutation(len(y))
    signature=hashlib.sha256(perm.astype('<i8').tobytes()+y.astype('<f8').tobytes()).hexdigest()
    return x[perm],y[perm],shape,axes,signature


def path(task,seed,arm):
    return OUT/task/f'{seed}_{arm}.json'


def protes(x,y,shape,seed,rng):
    from pttbo.bo import run_protes
    reverse=np.empty(len(y),dtype=int)
    reverse[np.ravel_multi_index(x.T,shape)]=np.arange(len(y))
    available=np.ones(len(y),dtype=bool)
    history=[]
    def oracle(points):
        chosen=[]
        for row in points:
            k=reverse[np.ravel_multi_index(tuple(row),shape)]
            if not available[k]:
                k=rng.choice(np.flatnonzero(available))
                row[:]=x[k]
            available[k]=False
            chosen.append(int(k))
        history.extend(chosen)
        return -y[chosen]
    run_protes(oracle,len(shape),shape[0],128,seed,k=4,k_top=2,X_init=x[:32].copy())
    return history


def simulate(task,seed,arm,*,inputs=data,model_seed=None,periodic=False):
    x,raw,shape,axes,signature=inputs(task,seed)
    y=(raw-raw[:32].mean())/max(raw[:32].std(),1e-10)
    method,_,scale=arm.partition('@')
    beta=float(scale or 1)
    rng=np.random.default_rng([121,seed])
    t0=time.process_time()
    start=seed+3800 if model_seed is None else model_seed
    if periodic and method=='additive':
        model=bo.choose(method,shape,axes,start,x[:32],y[:32])
        model.distance=[np.abs(np.sin(np.pi*np.subtract.outer(np.arange(n),np.arange(n))/n))
                        for n in shape]
        xx=x
    elif periodic:
        if method not in ('gp','gp-ei'):
            raise ValueError('Periodic encoding is only defined for GP controls')
        theta=2*np.pi*x/np.asarray(shape)
        xx=.5+.5*np.column_stack([np.cos(theta),np.sin(theta)])
        model=r.a.GP((2,)*xx.shape[1])
    elif method in ('random','protes'):
        model=None
    elif method=='hamming':
        from pttbo.gp import HammingGP
        model=HammingGP(seed=start,n_restarts=0)
    else:
        kind='tt' if method in ('shuffled','frozen','variance') else method
        model=bo.choose(kind,shape,axes,start,x[:32],y[:32])
    if method=='frozen':
        assert not axes
        prior=[v.detach().clone() for _,v in model.factors()]
    if not periodic:
        xx=r.a.gp_features(x,shape,axes) if method.startswith('gp') or method=='trees' else x
    history=protes(x,y,shape,seed,rng) if method=='protes' else list(range(32))
    for n in range(len(history),128,4):
        ids=np.asarray(history)
        candidates=np.setdiff1d(np.arange(len(y)),ids,assume_unique=True)
        if method=='random':
            history.extend(map(int,rng.choice(candidates,4,replace=False)))
            continue
        train,v,test=xx[ids],y[ids],xx[candidates]
        steps=80 if n==32 else 8
        if method=='hamming':
            mu,sd=model.fit(train,v).predict(test)
            var=sd**2
        elif method=='additive':
            if n%16==0:p=model.fit_params(train,v)
            mu,var=model.moments(train,v,test,p)
        elif method=='ensemble':
            preds=[]
            for j,net in enumerate(model):
                boot=np.random.default_rng([seed,n,j]).integers(n,size=n)
                net.fit(train[boot],v[boot],steps)
                preds.append(net.predict(test)[0])
            mu,var=np.mean(preds,axis=0),np.var(preds,axis=0)
        else:
            if method=='sptt':model.fit(train,v)
            else:model.fit(train,v,steps)
            if method=='frozen':
                with r.a.torch.no_grad():
                    factors=[(a,b) for (a,_),b in zip(model.factors(),prior)]
                    mu,var=[v.numpy() for v in model.moments(r.a.torch.as_tensor(test),factors)]
            else:mu,var=model.predict(test)
        if not np.all(np.isfinite(mu+var)) or np.min(var)<-1e-8:
            raise FloatingPointError((task,seed,arm,n))
        sd=np.sqrt(np.maximum(0,var))
        if method=='shuffled':sd=rng.permutation(sd)
        if method=='gp-ei':
            gap=mu-v.max()
            ratio=gap/np.maximum(sd,1e-15)
            score=gap*ndtr(ratio)+sd*np.exp(-.5*ratio**2)/np.sqrt(2*np.pi)
        elif method=='variance':score=sd
        else:score=mu+beta*sd
        history.extend(map(int,candidates[np.argsort(-score,kind='stable')[:4]]))
    assert history[:32]==list(range(32)) and len(history)==len(set(history))==128
    loss=(raw.max()-np.maximum.accumulate(raw[history]))/np.ptp(raw)
    return dict(seed=seed,task=task,method=arm,mask=signature,history=history,
                regret=loss.tolist(),cpu=time.process_time()-t0)


def work(job):
    task,seed,arms,_=job
    for m in arms:
        p=path(task,seed,m)
        if not p.exists():r.write(p,simulate(task,seed,m))
    return []


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+')
    parser.add_argument('--arms',nargs='+',required=True)
    parser.add_argument('--first',type=int,required=True)
    parser.add_argument('--count',type=int,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    seeds=range(args.first,args.first+args.count)
    jobs=[(t,s,(m,),128) for s in seeds for t in args.tasks for m in args.arms if not path(t,s,m).exists()]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=args.workers,initializer=r.setup) as pool:
        for i,_ in enumerate(pool.map(work,jobs),1):
            if i%50==0:print(i,len(jobs),flush=True)
    missing=[j for j in jobs if not path(j[0],j[1],j[2][0]).exists()]
    if missing:raise RuntimeError(missing)
    print('Complete',len(jobs),flush=True)


if __name__=='__main__':main()

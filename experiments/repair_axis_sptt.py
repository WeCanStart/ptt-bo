"""Replay failed streaming runs using square-root propagation of second moments."""
import re
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import traceback
import run_axis_study as study
import numpy as np


def extend_root(pair, a, v):
    # F.T F is the raw second moment. QR of [F A ; diag(sqrt(extra))]
    # preserves it without cancellation in the diagonal of A.T (F.T F) A.
    mu, f = pair
    diag = np.sum(f*f,axis=1)
    extra = np.einsum('bi,bij->bj',diag,v)
    block = np.zeros((len(a),a.shape[2],a.shape[2]))
    i = np.arange(a.shape[2])
    block[:,i,i] = np.sqrt(extra)
    stack = np.concatenate((f@a,block),axis=1)
    root = np.linalg.qr(stack,mode='r')
    return np.einsum('bi,bij->bj',mu,a),root


def stable_predict(model,x):
    """Keep covariance as F.T @ F, without subtracting nearly equal moments."""
    mu=np.ones((len(x),1))
    f=np.zeros((len(x),1,1))
    for j,(means,variances) in enumerate(zip(model.means,model.variances)):
        a,v=means[x[:,j]],variances[x[:,j]]
        diag=(f*f).sum(axis=1)+mu*mu
        extra=np.einsum('bi,bij->bj',diag,v)
        if np.any(extra<0) or not np.isfinite(extra).all():
            raise FloatingPointError('Invalid SPTT covariance increment')
        block=np.zeros((len(x),a.shape[-1],a.shape[-1]))
        i=np.arange(a.shape[-1])
        block[:,i,i]=np.sqrt(extra)
        f=np.linalg.qr(np.concatenate((f@a,block),axis=1),mode='r')
        mu=np.einsum('bi,bij->bj',mu,a)
    return mu[:,0],f[:,0,0]**2


def stable_fit(self,x,y):
    """Same streaming priors, loop order and coordinate updates as CoordinateTT."""
    import torch
    if not self.stream or not self.gamma or not self.paper_prior:
        raise ValueError('This path is reserved for paper-prior SPTT')
    if not len(x):
        return
    means,variances = self.means,self.variances
    shape0,rate0 = self.shape_parameter,self.rate
    self.means=[p.copy() for p in means]
    self.variances=[p.copy() for p in variances]
    state=self._core_prior()
    steps=self.config.update_steps if self.seen else self.config.steps
    self.seen+=len(x)
    precision=shape0/rate0
    start=(np.ones((len(x),1)),np.ones((len(x),1,1)))
    for _ in range(steps):
        right=[start]
        for j in range(len(self.shape)-1,0,-1):
            idx=x[:,j]
            right.append(extend_root(right[-1],self.means[j][idx].swapaxes(-1,-2),
                                     self.variances[j][idx].swapaxes(-1,-2)))
        left=start
        for j,(rm,rf) in enumerate(reversed(right)):
            prior=means[j].reshape(self.shape[j],-1)
            pp=1/variances[j].reshape(prior.shape)
            features=np.einsum('bi,bj->bij',left[0],rm).reshape(len(x),-1)
            size=features.shape[1]
            ls=left[1].swapaxes(-1,-2)@left[1]
            rs=rf.swapaxes(-1,-2)@rf
            gram=np.einsum('bik,bjl->bijkl',ls,rs).reshape(len(x),size,size)
            grams=np.zeros((self.shape[j],size,size))
            sums=np.zeros_like(prior)
            idx=x[:,j]
            np.add.at(grams,idx,gram)
            np.add.at(sums,idx,features*y[:,None])
            m=self.means[j].reshape(prior.shape)
            v=self.variances[j].reshape(prior.shape)
            self._update_core(j,state,prior,pp,m,v,grams,sums,precision)
            left=extend_root(left,self.means[j][idx],self.variances[j][idx])
        residual=y*y-2*y*left[0][:,0]+left[1][:,0,0]**2
        self.shape_parameter=shape0+len(y)/2
        self.rate=rate0+max(0.,residual.sum())/2
        precision=self.shape_parameter/self.rate
        self.noise_variance=self.rate/(self.shape_parameter-1) if self.shape_parameter>1 else np.inf
    with torch.no_grad():
        for p,s,m,v in zip(self.model.means,self.model.scales,self.means,self.variances):
            if np.min(v)<0 or not np.isfinite(v).all() or not np.isfinite(m).all():
                raise FloatingPointError('Non-finite SPTT QR update')
            p.copy_(torch.from_numpy(m))
            s.copy_(torch.from_numpy(np.sqrt(v)))


def failed():
    bad=set()
    for path in study.OUT.glob('queue*.err'):
        for stage,name,seed in re.findall(r'FAILED ARM (bo|models) ([\w-]+) (\d+) sptt',
                                          path.read_text(errors='replace')):
            if not study.complete(study.path_for(stage,name,int(seed),'sptt')):
                bad.add((stage,name,int(seed)))
    return sorted(bad)


def setup():
    import types
    study.setup()
    make,write=study.prepare_model,study.write_json
    def create(*args):
        model=make(*args)
        if args[0]=='sptt':
            model._fit=types.MethodType(stable_fit,model)
        return model
    def record(path,result):
        write(path,dict(result,second_moments='qr-recovery'))
    study.prepare_model=create
    study.write_json=record


def replay(key):
    stage,name,seed=key
    try:
        study.run(stage,name,seed,subset=['sptt'],verbose=True)
    except Exception:
        traceback.print_exc()
        return False
    return study.complete(study.path_for(*key,'sptt'))


def refresh_missing():
    """Rebuild the queue manifest using completion flags only."""
    absent={}
    for key in study.jobs():
        missing=[m for m in study.methods(*key[:2])
                 if not study.complete(study.path_for(*key,m))]
        if missing:
            absent[str(key)]=missing
    target=study.OUT/'incomplete.json'
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(absent,indent=2))
    tmp.replace(target)
    print('Incomplete groups',len(absent),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    bad=failed()
    print('Pending SPTT',len(bad),flush=True)
    if not bad:
        refresh_missing()
        return
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
        results=list(pool.map(replay,bad))
    print('Remaining SPTT',len(bad)-sum(results),flush=True)
    refresh_missing()
    if not all(results):
        raise SystemExit(1)


if __name__=='__main__':
    main()

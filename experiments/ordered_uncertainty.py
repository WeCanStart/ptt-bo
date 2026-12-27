"""Diagnostic only: score predictive spread on a shared random training sequence."""
from ordered_search import s,r,TASKS,SEEDS,CACHE,inputs
import numpy as np
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
import argparse

MODELS=('tucker','tt','sptt','gp','additive')


def path(t,i,m):
    return CACHE/'spread'/t/f'{i}_{m}.json'


def run(job):
    t,i,m=job
    target=path(*job)
    if target.exists():
        return
    x,raw,shape,axes,key=inputs(t,i)
    y=(raw-raw[:32].mean())/raw[:32].std()
    model=s.bo.choose(m,shape,axes,i,x[:32],y[:32])
    xx=r.a.gp_features(x,shape,axes) if m=='gp' else x
    scores=[]
    # Same 3968 out-of-sample points at both checkpoints, no active selection.
    test=xx[128:]
    truth=y[128:]
    for n in range(32,129,4):
        train,v=xx[:n],y[:n]
        if m=='sptt':
            model.fit(train,v)
        elif m=='additive':
            if n%16==0:p=model.fit_params(train,v)
        else:
            model.fit(train,v,80 if n==32 else 8)
        if n not in (32,128):
            continue
        mu,var=model.moments(train,v,test,p) if m=='additive' else model.predict(test)
        assert np.isfinite(mu+var).all() and var.min()>=-1e-8
        sd=np.sqrt(np.maximum(var,0))
        err=abs(truth-mu)
        index=np.argsort(sd)
        scores.append(dict(task=t,seed=i,model=m,mask=key,n=n,
                           nrmse=np.sqrt(np.mean(err**2))/truth.std(),
                           rho=float(spearmanr(sd,err).statistic) if np.ptp(sd)>0 else None,
                           coverage=np.mean(err<=1.96*sd),
                           scale_ratio=np.sqrt(np.mean(sd**2)/np.mean(err**2)),
                           risk_ratio=err[index[-992:]].mean()/err[index[:992]].mean()))
    r.write(target,scores)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    jobs=[(t,i,m) for i in SEEDS for t in TASKS for m in MODELS if not path(t,i,m).exists()]
    print('Pending',len(jobs),flush=True)
    with ProcessPoolExecutor(args.workers,initializer=r.setup) as pool:
        list(pool.map(run,jobs))
    print('Done',flush=True)

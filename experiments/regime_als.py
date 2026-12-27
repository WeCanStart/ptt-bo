"""Exploratory mean-only TT control with full-data alternating least squares."""
import run_regime as r
import queue_regime as q
import regime_controls as c
from regime_timeseries import discretize
import numpy as np
import time,json


def predict(cores,x):
    left=np.ones((len(x),1))
    for j,w in enumerate(cores):
        left=np.einsum('bi,bij->bj',left,w[x[:,j]])
    return left[:,0]


def sweep(cores,x,y):
    # A proximal term anchors underdetermined slices at the preceding iterate.
    # This is an update for the mean only. It does not update posterior scales.
    right=[np.ones((len(x),1))]
    for j in range(len(cores)-1,0,-1):
        right.append(np.einsum('bij,bj->bi',cores[j][x[:,j]],right[-1]))
    left=np.ones((len(x),1))
    for j,w in enumerate(cores):
        z=(left[:,:,None]*right.pop()[:,None,:]).reshape(len(x),-1)
        for k in range(len(w)):
            ids=np.flatnonzero(x[:,j]==k)
            if not len(ids):continue
            u=z[ids]
            gram=u.T@u
            gram.flat[::len(gram)+1]+=max(1e-8,1e-4*gram.trace()/len(gram))
            step=np.linalg.solve(gram,u.T@(y[ids]-u@w[k].ravel()))
            w[k]+=step.reshape(w[k].shape)
        left=np.einsum('bi,bij->bj',left,w[x[:,j]])
    return left[:,0]


def fit(cores,x,y,iterations=12):
    reverse=[w.swapaxes(1,2) for w in cores[::-1]]
    last=np.linalg.norm(y-predict(cores,x))
    for step in range(1,iterations+1):
        sweep(cores,x,y)
        fitted=sweep(reverse,x[:,::-1],y)
        loss=np.linalg.norm(y-fitted)
        if not np.isfinite(loss) or loss>last+1e-7*max(1.,last):
            raise FloatingPointError((last,loss))
        last=loss
        if step in (1,4,12):yield step,loss/np.sqrt(len(y))


def work(job):
    t,s,arms,limit=job
    d=r.inputs(t,s)
    key=r.code(d)
    loc,scale=d['y'][:64].mean(),d['y'][:64].std()
    for rank in (3,6):
        m=f'als-{rank}'
        path=r.path(t,s,m)
        rec=json.loads(path.read_bytes()) if path.exists() else dict(
            task=t,method=m,seed=s,mask=key,checkpoints={})
        assert rec['mask']==key
        for n in (1024,4096,limit):
            if str(n) in rec['checkpoints']:continue
            x,z,shape,ordered,_,_=discretize(t,d,n)
            y=(d['y'][:n]-loc)/scale
            start=time.process_time()
            model=r.a.make_tt('tt-nosm',shape,ordered,s,([],[],{},0.),rank)
            model.init_fit(x,y)
            cores=[w.detach().numpy().copy() for w in model.model.means]
            trajectory={}
            for step,train_error in fit(cores,x,y):
                scores=r.diagnostics(t,d,predict(cores,z)*scale+loc)
                trajectory[str(step)]=dict(error=scores['error'],train_rmse=train_error*scale)
            rec['checkpoints'][str(n)]=dict(**scores,trajectory=trajectory,cpu=time.process_time()-start)
            r.write(path,rec)
    return []


def summarize():
    import pandas as pd
    import summarize_regime as summary
    rows=[]
    for t in c.RANK_TASKS:
        for n in q.sizes(t)[2:]:
            methods=('als-3','als-6','r3-long','r6-long','gp','trees')
            data={m:[summary.load(r.path(t,s,m)) for s in r.SEEDS] for m in methods}
            if not all(d and str(n) in d['checkpoints'] for m in methods for d in data[m]):continue
            assert all(len({data[m][i]['mask'] for m in methods})==1 for i in range(16))
            scores={m:np.array([d['checkpoints'][str(n)]['error'] for d in data[m]]) for m in methods}
            for rank in (3,6):
                m=f'als-{rank}'
                for j in ('1','4','12'):
                    values=[d['checkpoints'][str(n)]['trajectory'][j] for d in data[m]]
                    summary.compare(rows,t,n,[v['error'] for v in values],
                                    {k:scores[k] for k in (f'r{rank}-long','gp','trees')},
                                    method=m,sweeps=j,train_rmse=np.median([v['train_rmse'] for v in values]))
    summary.write('als',rows)
    if rows:print(pd.DataFrame(rows).query("n>=8192 and sweeps=='12'").to_string(index=False),flush=True)


def main():
    import sys
    if '--report' in sys.argv:
        summarize()
        return
    with q.lock('als'):
        jobs=[(t,s,('als-3','als-6'),q.max_budget(t)) for s in r.SEEDS for t in c.RANK_TASKS]
        for _ in range(2):
            def pending(job):
                task,seed,models,limit=job
                needed={'1024','4096',str(limit)}
                for method in models:
                    p=r.path(task,seed,method)
                    if not p.exists() or not needed<=json.loads(p.read_bytes())['checkpoints'].keys():
                        return True
                return False
            missing=[j for j in jobs if pending(j)]
            if not missing:break
            q.run_stage(missing,1,False,work)
        summarize()
    if '--after' in sys.argv:
        while True:
            try:
                with q.lock('finish'):break
            except OSError:time.sleep(300)
        summarize()


if __name__=='__main__':main()

"""Additional linear controls, overlap and training sensitivity on the same splits."""
import queue_regime as q
import run_regime as r
import numpy as np
import json,time
from regime_timeseries import discretize
from sklearn.linear_model import Ridge

TEMPORAL='metro metro-no-comp metro-analog ff-banks care-A-68 care-A-25 care-B-34 care-B-83 care-C-55 care-C-8'.split()
FOLLOWUP=['lrzip','hsqldb','metro-shift','care-B-transfer']
TASKS=[*r.CODECS,*TEMPORAL,*FOLLOWUP[2:]]
RANKS={'r3-long':(3,320),'r6':(6,80),'r6-long':(6,320)}
REPLAY=('tt','tt-nosm','axis','tucker','qtt','additive','gp','trees')
LOG=(*REPLAY,'ridge','interaction')
RANK_TASKS=('vp9','vp9-adjacent','vp8','opus','lrzip','hsqldb')


def controls(task):
    if task.startswith('vp9'):return ('ridge','interaction')
    if task=='ff-banks':return ('ridge','pca5')
    return ('ridge',)


def matrix(task,m,d):
    if task not in r.CODECS:
        return d['rawx'],d['rawz']
    cols=list(d['cols'])
    def features(x):
        parts=[np.eye(k)[x[:,j]] for j,k in enumerate(d['shape'])]
        if m=='interaction':
            pos=[cols.index(k) for k in ('revision','columnTiling','threads')]
            index=np.ravel_multi_index(x[:,pos].T,d['shape'][pos])
            parts.append(np.eye(56)[index])
        return np.column_stack(parts)
    return features(d['x']),features(d['z'])


def linear(task,seed,arms,limit):
    d=r.inputs(task,seed)
    key=r.code(d)
    if task not in r.CODECS:
        x,z=d['x'],d['z']
        _,ids=np.unique(np.vstack([x,z]),axis=0,return_inverse=True)
        ids=ids.flatten()
        overlap={}
        for n in q.sizes(task):
            matched=np.isin(ids[len(x):],ids[:n])
            overlap[n]=dict(unique=len(np.unique(ids[:n])),overlap=float(matched.mean()))
        r.write(r.OUT/'overlap'/f'{task}_{seed}.json',dict(mask=key,counts=overlap))
    for m in arms:
        p=r.path(task,seed,m)
        if p.exists():continue
        X,Z=matrix(task,m,d)
        ck={}
        for n in q.sizes(task):
            start=time.process_time()
            x,z,y=X[:n],Z,d['y'][:n]
            if m=='pca5':
                center=x.mean(0)
                axes=np.linalg.svd(x-center,full_matrices=False)[2][:5].T
                x,z=(x-center)@axes,(z-center)@axes
            mu=Ridge(alpha=1.).fit(x,y).predict(z)
            ck[n]=dict(**r.diagnostics(task,d,mu),cpu=time.process_time()-start)
        r.write(p,dict(task=task,method=m,seed=seed,mask=key,checkpoints=ck))
    return []


def sensitivity(task,seed,arms,limit):
    d=r.inputs(task,seed)
    key=r.code(d)
    loc,scale=d['y'][:64].mean(),d['y'][:64].std()
    for n in (1024,4096,limit):
        x,z,shape,ordered,_,_=discretize(task,d,n)
        sel=([],[],{},0.)
        y=(d['y'][:n]-loc)/scale
        for rank in (3,6):
            subset=[(m,b) for m,(k,b) in RANKS.items() if k==rank and m in arms]
            needed=[]
            for m,b in subset:
                p=r.path(task,seed,m)
                rec=json.loads(p.read_bytes()) if p.exists() else dict(
                    task=task,method=m,seed=seed,mask=key,checkpoints={})
                assert rec['mask']==key
                if str(n) not in rec['checkpoints']:needed.append((p,b,rec))
            if not needed:continue
            start=time.process_time()
            net=r.a.make_tt('tt-nosm',shape,ordered,seed,sel,rank)
            done=0
            for p,b,rec in needed:
                net.fit(x,y,b-done)
                done=b
                mu=net.predict(z)[0]*scale+loc
                rec['checkpoints'][str(n)]=dict(**r.diagnostics(task,d,mu),cpu=time.process_time()-start,
                                               params=net.count,steps=b,rank=rank)
                r.write(p,rec)
    return []


def replay(task,seed,arms,limit):
    # Old checkpoints have overall errors but no predictions. Reconstruct only
    # the missing per-transition contrasts and verify against recorded scores.
    d=r.inputs(task,seed)
    key=r.code(d)
    loc,scale=d['y'][:64].mean(),d['y'][:64].std()
    for n in (1024,4096):
        x,z,shape,ordered,_,_=discretize(task,d,n)
        y=(d['y'][:n]-loc)/scale
        sel=r.a.choose_bases(shape,[j for j in ordered if shape[j]>=4],x,y,seed)
        gx,gz=[r.a.gp_features(u,shape,ordered) for u in (x,z)]
        for m in arms:
            path=r.OUT/'transitions'/f'{task}_{seed}_{m}_{n}.json'
            if path.exists():continue
            rec=json.loads(r.path(task,seed,m).read_bytes())
            assert rec['mask']==key
            ck=rec['checkpoints'][str(n)]
            if 'transitions' in ck:continue
            if m=='gp':
                mu,_=r.ordinary(gx,y,gz,np.array(ck['theta']))
            elif m=='additive':
                mu=r.Additive(shape,ordered).predict(x,y,z,np.array(ck['theta']))
            elif m=='trees':
                model=r.a.Trees(seed)
                model.fit(gx,y,None)
                mu=model.predict(gz)[0]
            else:
                mu,_=r.predict_tt(m,shape,ordered,seed,sel,3,x,y,z)
            scores=r.diagnostics(task,d,mu*scale+loc)
            np.testing.assert_allclose(scores['error'],ck['error'],rtol=1e-7)
            r.write(path,dict(task=task,seed=seed,method=m,n=n,mask=key,**scores))
    return []


def work(job):
    task,seed,arms,limit=job
    if limit=='log':
        r.run(task,seed,arms,(1024,4096),log_time=True)
        return []
    func=linear if arms[0]=='ridge' else sensitivity if arms[0] in RANKS else replay
    return func(*job)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['linear','extra','log'])
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    with q.lock(args.stage):
        if args.stage=='log':
            while True:
                try:
                    with q.lock('search'):break
                except OSError:time.sleep(60)
            jobs=[(t,s,LOG,'log') for s in r.SEEDS for t in r.CODECS[:3]]
            q.run_stage(jobs,args.workers,False,work)
        elif args.stage=='linear':
            jobs=[(t,s,controls(t),q.max_budget(t)) for s in r.SEEDS for t in TASKS
                  if not all(r.path(t,s,m).exists() for m in controls(t))]
            q.run_stage(jobs,args.workers,False,work,None)
        else:
            jobs=[(t,s,REPLAY,4096) for s in r.SEEDS for t in r.CODECS[:3]]
            jobs+=[(t,s,tuple(RANKS),q.max_budget(t)) for s in r.SEEDS for t in RANK_TASKS]
            q.run_stage(jobs,args.workers,False,work)


if __name__=='__main__':main()

"""Matched real-data recovery. Run individual trajectories and resume by arm."""
import run_axis_study as a
import hashlib
import json
from pathlib import Path
import time,os
import numpy as np
from regime_inputs import inputs,BUDGETS,CODECS
from regime_gp import Additive,ordinary

OUT=a.ROOT.parent/'tmp'/'regime_study'
TT=('tt','spline','tucker','shared','axis','axis-learn','fourier','legendre','qtt','qtt-level',
    'hybrid','tt-nosm','spline-nosm','tucker-nosm','axis-nosm','tucker-nomap',
    'tucker-mean','tucker-joint','ensemble','sptt','linear','cosine','lagrange')
REF=('gp','additive','trees','gp-split')
SEEDS=range(8500,8516)


def setup():
    a.setup()
    import pttbo.axis_tt as mod
    from pttbo.tensor_completion import ordered_basis
    original=mod.basis
    def basis(kind,n,cut=None):
        if kind in ('linear','cosine','lagrange'):
            return ordered_basis(n,min(7,n-1),kind).numpy()
        return original(kind,n,cut)
    mod.basis=basis


def path(task,seed,method):
    return OUT/task/f'{seed}_{method}.json'


def code(d):
    h=hashlib.sha256()
    for k in ('train','test','y','truth'):
        h.update(np.asarray(d[k],dtype='<f8').tobytes())
    return h.hexdigest()


def write(target,rec):
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(rec,allow_nan=False,ensure_ascii=False))
    for j in range(12):
        try:
            tmp.replace(target)
            return
        except PermissionError:
            time.sleep(.1*(j+1))
    raise PermissionError(target)


def diagnostics(task,d,pred):
    y=d['truth']
    if not np.all(np.isfinite(pred)):
        raise FloatingPointError('Nonfinite point prediction')
    err=pred-y
    denom=max(1e-12,float(y.std()))
    rec=dict(rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),
             error=float(np.sqrt(np.mean(err**2))/denom),
             segments={str(s):float(np.sqrt(np.mean(err[d['segment']==s]**2))/denom)
                       for s in np.unique(d['segment'])})
    if task.startswith('vp9'):
        key=d['segment']
        rows=np.lexsort((d['threads'],d['group'],key)).reshape(-1,2)
        assert np.all(d['group'][rows[:,0]]==d['group'][rows[:,1]])
        assert np.all(d['threads'][rows]==[0,3]) and np.all(key[rows[:,0]]==key[rows[:,1]])
        def speed(v):
            # A nonpositive duration gets a penalty, never silently dropped.
            return np.log(np.maximum(v[rows[:,0]],1e-8))-np.log(np.maximum(v[rows[:,1]],1e-8))
        actual,estimated=speed(y),speed(pred)
        rec.update(nonpositive=int(sum(pred<=0)),speed_mae=float(abs(actual-estimated).mean()))
        # Tiling groups can have different sizes on each split.
        pair_key=key[rows[:,0]]
        def changes(v):
            means=np.array([v[pair_key==k].mean() for k in range(14)]).reshape(7,2)
            return np.diff(means[:,1]-means[:,0])
        rec.update(transitions=changes(estimated).tolist(),actual=changes(actual).tolist())
    return rec


def predict_tt(m,shape,ordered,seed,selection,rank,x,y,z):
    if m=='ensemble':
        preds=[]
        for j in range(4):
            ids=np.random.default_rng([seed,90,j]).integers(len(y),size=len(y))
            net=a.make_tt('tucker-mean',shape,ordered,seed+100*j+5,selection,rank)
            net.fit(x[ids],y[ids])
            preds.append(net.predict(z)[0])
        return np.mean(preds,axis=0),{}
    if m in ('linear','cosine','lagrange'):
        sel=([m]*len(shape),*selection[1:])
        model=a.make_tt('axis',shape,ordered,seed,sel,rank)
    else:
        model=a.make_tt(m,shape,ordered,seed,selection,rank)
    model.fit(x,y)
    mu,var=model.predict(z)
    if not np.isfinite(var).all() or np.min(var)<-1e-8:
        raise FloatingPointError('Invalid TT variance')
    return mu,dict(params=model.count,families=model.families)


def run(task,seed,methods,budgets,verbose=False,log_time=False):
    from sklearn.ensemble import ExtraTreesRegressor
    from regime_timeseries import discretize
    d=inputs(task,seed)
    key=code(d)
    response=np.log(d['y']) if log_time else d['y']
    loc=float(response[:64].mean())
    scale=max(1e-10,float(response[:64].std()))
    stream=None
    for n in budgets:
        if n>len(d['y']):
            continue
        x,z,shape,ordered,rawx,rawz=discretize(task,d,n)
        rank=5 if len(shape)<=4 else 3
        y=(response[:n]-loc)/scale
        eligible=tuple(j for j in ordered if shape[j]>=4)
        start=time.process_time()
        sel=a.choose_bases(shape,eligible,x,y,seed)
        select_cpu=time.process_time()-start
        gx,gz=a.gp_features(x,shape,ordered),a.gp_features(z,shape,ordered)
        for m in methods:
            label='log-'+m if log_time else m
            target=path(task,seed,label)
            row=json.loads(target.read_bytes()) if target.exists() else dict(
                task=task,seed=seed,method=label,mask=key,columns=list(map(str,d['cols'])),
                test_size=len(z),checkpoints={})
            assert row['mask']==key
            ck=row['checkpoints']
            if str(n) in ck:
                continue
            start=time.process_time()
            meta={}
            if m in ('gp','gp-raw'):
                xx,zz=(gx,gz) if m=='gp' else (rawx,rawz)
                prev=np.array(ck['1024']['theta']) if n>1024 else None
                mu,p=ordinary(xx,y,zz,prev)
                meta['theta']=p.tolist()
            elif m=='additive':
                model=Additive(shape,ordered)
                p=model.fit_params(x,y) if n<=1024 else np.array(ck['1024']['theta'])
                mu=model.predict(x,y,z,p)
                meta['theta']=p.tolist()
            elif m=='gp-split':
                axis,cut=0,shape[0]
                gains=[(a.stump(x[:,j],y,shape[j]),j) for j in range(len(shape))
                       if j in ordered or shape[j]==2]
                if gains:
                    (cut,_),axis=max(gains,key=lambda p:p[0][1])
                mu=np.empty(len(z))
                for side in (0,1):
                    tr=(x[:,axis]>=cut)==side
                    te=(z[:,axis]>=cut)==side
                    if te.any():
                        if not tr.any():tr=np.ones(len(x),bool)
                        mu[te],_=ordinary(gx[tr],y[tr],gz[te])
                meta['split']=[axis,int(cut)]
            elif m in ('trees','trees-raw'):
                xx,zz=(gx,gz) if m=='trees' else (rawx,rawz)
                model=ExtraTreesRegressor(n_estimators=64,n_jobs=1,random_state=seed)
                mu=model.fit(xx,y).predict(zz)
            elif m in ('ridge','interaction'):
                from regime_controls import matrix
                from sklearn.linear_model import Ridge
                X,Z=matrix(task,m,d)
                mu=Ridge(alpha=1.).fit(X[:n],y).predict(Z)
            elif m=='sptt':
                from types import MethodType
                from repair_axis_sptt import stable_fit,stable_predict
                if stream is None:
                    stream=a.prepare_model('sptt',rank,shape,ordered,seed)
                    stream.config=a.replace(stream.config,steps=30,update_steps=12)
                    if len(shape)>=32:
                        stream._fit=MethodType(stable_fit,stream)
                    for b in BUDGETS:
                        if b>=n:break
                        stream.fit(x[:b],y[:b])
                stream.fit(x,y)
                mu,var=stream.predict(z)
                if not np.isfinite(var).all() or np.min(var)<-1e-8:
                    qr_mu,var=stable_predict(stream,z)
                    if not np.isfinite(var).all() or np.min(var)<0:
                        raise FloatingPointError('Invalid QR SPTT variance')
                    np.testing.assert_allclose(mu,qr_mu,rtol=1e-8,atol=1e-10)
                    meta['variance_method']='covariance-qr'
            else:
                mu,meta=predict_tt(m,shape,ordered,seed,sel,rank,x,y,z)
                if m in ('axis','axis-learn','shared','axis-nosm'):
                    meta['selection_cpu']=select_cpu
            pred=mu*scale+loc
            if log_time:pred=np.exp(pred)
            scores=diagnostics(task,d,pred)
            ck[str(n)]=dict(**scores,**meta,cpu=time.process_time()-start)
            write(target,row)
            if verbose:print(task,seed,n,m,round(scores['error'],5),round(ck[str(n)]['cpu'],2),flush=True)

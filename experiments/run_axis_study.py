"""Independent ablations of geometry, basis selection and predictive spread."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
from dataclasses import replace
from pathlib import Path
import json
import sys
import time
import traceback
import numpy as np
from axis_cases import ONE, FOUR, HIGH, REAL, ANGLES, dataset, dimensions, rank_diagnostic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent/'tmp/axis_ablation'
SIZES = (64, 256, 1024, 4096)
SCENARIOS = ONE+FOUR+HIGH+REAL
BO = ('jump1','smooth1','jump4','tilt45','smooth4','mixed4',
      'jump12','smooth12','mixed12','jump32','smooth32','jump64','smooth64')


def setup():
    global torch, choose_bases, stump, AxisTT, prepare_model, GP, Trees, write_json, read_json
    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(1)
    import run_structure_day as prev
    prev.load_modules()
    from run_structure_day import GP, Trees
    from pttbo.axis_tt import choose_bases, stump, AxisTT
    from run_completion_transfer import prepare_model, write_json, read_json


def path_for(stage, name, seed, method):
    return OUT/stage/f'{name}_{seed}_{method}.json'


def methods(stage, name):
    if stage == 'bo':
        arms = ['tt','tucker','axis','axis-greedy','tucker-greedy','gp','gp-ei','trees','random',
                'sptt']
        if name not in HIGH or len(dimensions(name))==12:
            arms += ['qtt']
        return arms
    if stage == 'models':
        return ['tt','spline','tucker','fourier','legendre','shared','axis','axis-learn',
                'gp','gp-split','sptt','trees']
    if stage == 'uncertainty':
        return ['tucker-mean','tucker-joint','ensemble']
    if stage == 'bits':
        return ['qtt','hybrid']+([] if name in ONE else ['qtt-level'])
    if stage == 'ablations':
        return ['tt-nosm','spline-nosm','tucker-nosm','tucker-nomap','axis-nosm']
    raise KeyError(stage)


def repeats(name, stage):
    if stage=='bo':
        return 16
    if name in FOUR or name in ONE:
        return 24
    return 16


def jobs():
    for i in range(24):
        for stage in ('models','uncertainty','ablations','bits','bo'):
            for name in BO if stage == 'bo' else SCENARIOS:
                if i < repeats(name,stage):
                    yield stage, name, 7300+i


def gp_features(x, shape, axes):
    return np.column_stack([x[:, i]/(size-1) if i in axes else np.eye(size)[x[:, i]]
                            for i,size in enumerate(shape)])


class LocalGP:
    """Choose one axis and threshold by training SSE. No oracle access to the true boundary."""
    def __init__(self, shape, axes, split):
        self.shape, self.axes, self.split = shape, axes, split

    def fit(self, x, y, previous=None):
        axis, cut = 0, self.shape[0]
        if self.split:
            choices = []
            for j in self.axes:
                t, gain = stump(x[:, j], y, self.shape[j])
                choices.append((gain, j, t))
            _, axis, cut = max(choices)
        self.axis, self.cut = axis, cut
        self.models = {}
        z = gp_features(x,self.shape,self.axes)
        for side in (False, True):
            keep = (x[:, axis]>=cut)==side
            if not keep.any():
                continue
            xx, yy = z[keep], y[keep]
            gp = GP((2,)*z.shape[1])
            from scaling_gp import update, kernel
            from scipy.linalg import cholesky, cho_solve
            if previous is not None and not self.split:
                gp.p, info = np.array(previous['parameters']), dict(previous, reused_from=1024)
            else:
                gp.p, info = update(xx[:1024],yy[:1024],gp.p,maxiter=20)
                info['parameters'] = gp.p.tolist()
            gp.lengths = np.exp(gp.p[:-2])
            gp.signal, noise = np.exp(gp.p[-2:])
            gp.u = xx/gp.lengths
            gp.y0,gp.ys = yy.mean(),yy.std()+1e-12
            k = np.empty((len(xx),len(xx)),order='F')
            for i in range(0,len(xx),128):
                k[:,i:i+128] = kernel(gp.u[i:i+128],gp.u,gp.signal).T
            k.flat[::len(xx)+1] += noise+1e-8
            gp.l = cholesky(k,lower=True,overwrite_a=True,check_finite=False)
            gp.alpha = cho_solve((gp.l,True),(yy-gp.y0)/gp.ys)
            self.models[side] = (gp,info)

    def predict(self,x):
        z = gp_features(x,self.shape,self.axes)
        m,v = np.empty(len(x)),np.empty(len(x))
        for side,(gp,_) in self.models.items():
            idx = np.flatnonzero((x[:,self.axis]>=self.cut)==side)
            for i in range(0,len(idx),256):
                j = idx[i:i+256]
                m[j],v[j] = gp.predict(z[j])
        return m,v


def interval_score(cal_err, err, cal_sd, sd):
    scores = abs(cal_err)/np.maximum(cal_sd,1e-10)
    k = min(len(scores)-1,int(np.ceil(.9*(len(scores)+1)))-1)
    radius = np.partition(scores,k)[k]*np.maximum(sd,1e-10)
    excess = np.maximum(abs(err)-radius,0)
    return dict(score=float(np.mean(2*radius+20*excess)), coverage=float((excess==0).mean()),
                width=float(2*radius.mean()))


def diagnostics(pred, truth, ncal, risk, distance):
    e = pred-truth
    a,b = e[:ncal],e[ncal:]
    denom = np.std(truth[ncal:])+1e-12
    a,b = a/denom,b/denom
    res = interval_score(a,b,risk[:ncal],risk[ncal:])
    k = len(b)//10
    top = np.argsort(-risk[ncal:],kind='stable')[:k]
    retained = np.ones(len(b),bool)
    retained[top] = False
    res['retained_rmse'] = float(np.sqrt(np.mean(b[retained]**2)))
    res['captured'] = float(np.sum(b[top]**2)/(b@b+1e-20))
    if distance is not None:
        near = abs(distance)<.075
        if near.any() and (~near).any():
            res['near_rmse'] = float(np.sqrt(np.mean(b[near]**2)))
            res['far_rmse'] = float(np.sqrt(np.mean(b[~near]**2)))
    return res


def make_tt(method, shape, axes, seed, selection, rank):
    kind = method.removesuffix('-nosm').removesuffix('-nomap').removesuffix('-mean').removesuffix('-joint')
    mode = 'mean' if method.endswith('-mean') else 'joint' if method.endswith('-joint') else 'split'
    return AxisTT(shape,axes,seed,kind,rank,selection,mode=mode,
                  smooth=0. if method.endswith('-nosm') else 1.,
                  penalty=0. if method.endswith('-nomap') else .1)


def stationary_check(m,x):
    """Residual of scale stationarity with means and maps held fixed."""
    from pttbo.multiscale_tt import encode
    idx = torch.as_tensor(encode(x,m.plan))
    total = [torch.zeros_like(s) for s in m.model.scales]
    for part in idx.split(256):
        var = m.moments(part, list(m.factors()))[1].sum()
        grads = torch.autograd.grad(var, tuple(m.model.scales))
        for acc,g in zip(total,grads):
            acc.add_(g)
    # sigma^2(t/t0-1)+t sum E[(df/dw)^2]=0. Use d/ds and t=s^2.
    with torch.no_grad():
        residual = torch.cat([(s.square()/p.square()-1+s*g/(2*m.noise_variance)).flatten()
                              for s,p,g in zip(m.model.scales,m.prior_scales,total)])
        return float(residual.abs().median()),float(residual.abs().mean())


def evaluate_arm(stage, name, seed, method, data, selections):
    shape,axes,x,raw,distance,types,key = data
    rank = 5 if len(shape)<=4 else 3
    y0,ys = raw[:64].mean(), max(raw[:64].std(),1e-10)
    y = (raw-y0)/ys
    path = path_for(stage,name,seed,method)
    path.parent.mkdir(parents=True,exist_ok=True)
    row = read_json(path) if path.exists() else dict(method=method,name=name,seed=seed,
             stage=stage,mask=key,shape=list(shape),rank=rank,axis_types=types,checkpoints={})
    assert row['mask']==key
    cache = row['checkpoints']
    if method=='sptt':
        stream = prepare_model('sptt',rank,shape,axes,seed)
        stream.config = replace(stream.config,steps=30,update_steps=12)
    if method=='tucker':
        row['spectrum'] = rank_diagnostic(name,seed)
    for n in SIZES:
        if str(n) in cache:
            if method=='sptt':
                stream.fit(x[:n],y[:n])
            continue
        ncal = min(n//4,256)
        ix = np.r_[4096:4096+ncal,4352:5376]
        z,truth = x[ix], y[ix]
        dtest = None if distance is None else distance[4352:]
        start = time.process_time()
        meta = {}
        model = None
        # A selected family may reproduce an already evaluated fixed design.
        if method in ('shared','axis','axis-learn','axis-nosm'):
            fams = selections[n][int(method=='shared')]
            base = set(fams[i] for i in axes)
            source = None
            if len(base)==1:
                base_kind = next(iter(base))
                if method=='axis-learn':
                    source = {'free':'tt','spline':'tucker'}.get(base_kind)
                elif method=='axis-nosm':
                    source = {'free':'tt-nosm','spline':'spline-nosm'}.get(base_kind)
                elif base_kind!='step':
                    source = 'tt' if base_kind=='free' else base_kind
                elif method=='axis':
                    source = 'shared'
            if source:
                ref = path_for(stage,name,seed,source)
                if complete(ref):
                    result = read_json(ref)
                    assert result['mask']==key
                    rec = dict(result['checkpoints'][str(n)],reused=source,cpu=0.)
                    if method=='axis':
                        rec.update(costs=selections[n][3].tolist(), cuts=selections[n][2])
                    import shutil
                    shutil.copyfile(ref.with_name(ref.stem+f'_{n}.npz'),
                                    path.with_name(path.stem+f'_{n}.npz'))
                    cache[str(n)] = rec
                    write_json(path,row)
                    continue
        if method in ('gp','gp-split'):
            model = LocalGP(shape, axes, method=='gp-split')
            previous = cache['1024']['fits'][0] if n==4096 and method=='gp' else None
            model.fit(x[:n], y[:n], previous)
            meta.update(split=[model.axis,model.cut],fits=[v[1] for v in model.models.values()])
        elif method=='sptt':
            model = stream
            model.fit(x[:n],y[:n])
        elif method=='trees':
            model = Trees(seed)
            model.fit(x[:n], y[:n], None)
        elif method=='ensemble':
            members=[]
            for j in range(4):
                ids=np.random.default_rng([seed,90,j]).integers(n,size=n)
                net=make_tt('tucker-mean',shape,axes,seed+100*j+5,selections[n],rank)
                net.fit(x[ids],y[ids])
                members.append(net.predict(z)[0])
            mu,var = np.mean(members,axis=0),np.var(members,axis=0,ddof=1)
        else:
            model = make_tt(method,shape,axes,seed,selections[n],rank)
            model.fit(x[:n],y[:n])
            meta.update(parameters=model.count, families=model.families)
            if method=='axis':
                meta.update(costs=selections[n][3].tolist(), cuts=selections[n][2])
        meta['cpu'] = time.process_time()-start
        if model is not None:
            mu,var = model.predict(z)
        if not np.all(np.isfinite(mu+var)) or var.min() < -1e-8:
            raise FloatingPointError((name,seed,method,n))
        sd = np.sqrt(np.maximum(var,0.))
        e = mu[ncal:]-truth[ncal:]
        err = np.sqrt(np.mean(e**2))/(truth[ncal:].std()+1e-12)
        meta.update(error=float(err), relative=float(np.linalg.norm(e*ys)/
                    max(1e-10,np.linalg.norm(raw[4352:]))),
                    coverage90=float(np.mean(abs(e)<=1.644854*sd[ncal:])),
                    interval=diagnostics(mu,truth,ncal,sd,dtest))
        if isinstance(model, AxisTT):
            train=model.predict(x[:n])[0]
            meta['train_rmse']=float(np.sqrt(np.mean((train-y[:n])**2)))
            meta['test_rmse']=float(np.sqrt(np.mean(e**2)))
        if method=='tucker':
            meta['stationarity']=stationary_check(model,x[:n])
        if method in ('qtt','tucker') and name in ONE+FOUR and n==1024:
            model.fit(x[:n],y[:n],steps=160)
            extra=model.predict(z[ncal:])[0]
            meta['long_error']=float(np.sqrt(np.mean((extra-truth[ncal:])**2))/truth[ncal:].std())
        arrays = path.with_name(path.stem+f'_{n}.npz')
        np.savez_compressed(arrays,mu=mu,sd=sd,truth=truth if method=='tucker' else np.empty(0))
        cache[str(n)]=meta
        write_json(path,row)


def search(name, seed, method, data):
    shape,axes,x,raw,_,_,key=data
    from scipy.special import ndtr
    rank=5 if len(shape)<=4 else 3
    history=list(range(32))
    y=(raw-raw[:32].mean())/max(raw[:32].std(),1e-10)
    rng=np.random.default_rng([seed,59])
    start=time.process_time()
    model=None
    for n in range(32,128,4):
        ids=np.asarray(history)
        candidates=np.setdiff1d(np.arange(len(x)),ids)
        if method=='random':
            chosen=rng.choice(candidates,4,replace=False)
        else:
            if model is None:
                if method.startswith('gp'):
                    model=GP(shape)
                elif method=='trees':
                    model=Trees(seed)
                elif method=='sptt':
                    model=prepare_model('sptt',rank,shape,axes,seed)
                    model.config=replace(model.config,steps=30,update_steps=12)
                else:
                    sel=choose_bases(shape,axes,x[ids],y[ids],seed)
                    model=make_tt(method.removesuffix('-greedy'),shape,axes,seed,sel,rank)
            if method=='sptt':
                model.fit(x[ids],y[ids])
            else:
                model.fit(x[ids],y[ids],80 if n==32 else 8)
            m,v=model.predict(x[candidates])
            s=np.sqrt(np.maximum(v,0))
            if method=='gp-ei':
                diff=m-y[ids].max()
                r=diff/np.maximum(s,1e-15)
                score=diff*ndtr(r)+s*np.exp(-.5*r*r)/np.sqrt(2*np.pi)
            else:
                score=m if method.endswith('greedy') else m+s
            if not np.isfinite(score).all():
                raise FloatingPointError((method,n))
            chosen=candidates[np.argsort(-score,kind='stable')[:4]]
        history.extend(map(int,chosen))
    assert len(set(history))==128
    loss=(y.max()-np.maximum.accumulate(y[history]))/np.ptp(y)
    write_json(path_for('bo',name,seed,method),dict(stage='bo',name=name,seed=seed,mask=key,
               method=method,history=history,regret=loss.tolist(),cpu=time.process_time()-start))


def complete(path):
    if not path.exists():
        return False
    r=json.loads(path.read_bytes())
    return len(r.get('history',[]))==128 if r['stage']=='bo' else '4096' in r['checkpoints']


def run(stage,name,seed,subset=None,verbose=False):
    data=dataset(name,seed,stage=='bo')
    arms=methods(stage,name) if subset is None else subset
    selections={}
    if stage!='bo':
        shape,axes,x,y,_,_,_=data
        yn=(y-y[:64].mean())/max(y[:64].std(),1e-10)
        selections={n:choose_bases(shape,axes,x[:n],yn[:n],seed) for n in SIZES}
    for method in arms:
        p=path_for(stage,name,seed,method)
        if complete(p):
            continue
        t=time.perf_counter()
        try:
            if stage=='bo':
                search(name,seed,method,data)
            else:
                evaluate_arm(stage,name,seed,method,data,selections)
            if verbose:
                print(stage,name,seed,method,round(time.perf_counter()-t,2),flush=True)
        except Exception:
            print('FAILED ARM',stage,name,seed,method,file=sys.stderr,flush=True)
            traceback.print_exc()
            if verbose:
                raise


if __name__=='__main__':
    setup()
    if '--worker' in sys.argv:
        for line in sys.stdin:
            try:
                run(*json.loads(line))
                print('DONE',flush=True)
            except Exception:
                traceback.print_exc()
                print('FAILED',flush=True)
    else:
        for stage,name,arms in [
              ('models','jump1',['tucker','axis','gp-split','sptt']),
              ('models','jump4',['tucker','axis','gp','gp-split','sptt']),
              ('uncertainty','jump4',None), ('models','mixed4',['axis']),
              ('models','flower',['tucker']), ('models','jump64',['tucker','sptt','axis']),
              ('bits','jump64',['qtt']), ('bo','jump12',['axis','sptt'])]:
            run(stage,name,7200,arms,verbose=True)

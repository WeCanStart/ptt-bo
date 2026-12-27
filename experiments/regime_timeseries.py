"""Discretize continuous axes using the initial observations, then freeze edges."""
import numpy as np
from regime_inputs import CODECS


def discretize(task,d,n):
    if task in CODECS:
        return (d['x'][:n],d['z'],tuple(map(int,d['shape'])),tuple(map(int,d['ordered'])),None,None)
    return (d['x'][:n],d['z'],tuple(map(int,d['shape'])),tuple(map(int,d['ordered'])),
            d['rawx'][:n],d['rawz'])

def metro_shift(raw,grp,times,train,rng):
    """Disjoint samples of switching, stable and previously unseen cells."""
    at=np.flatnonzero(grp>=0)
    switch=np.r_[False,(np.diff(times)==1)&(np.diff(raw[:,6])!=0)]
    changes=at[switch[at]]
    stable=at[~switch[at]]
    control=np.concatenate([rng.choice(stable[grp[stable]==j],(grp[changes]==j).sum(),
                                     replace=False) for j in range(8)])
    rest=np.setdiff1d(stable,control)
    z=raw[np.r_[train,rest]].astype(float)
    for j in range(6):
        edges=np.unique(np.quantile(z[:64,j],np.arange(1,16)/16))
        z[:,j]=np.searchsorted(edges,z[:,j])
    _,ids=np.unique(z.astype(int),axis=0,return_inverse=True)
    ids=ids.flatten()
    novel=~np.isin(ids[len(train):],ids[:len(train)])
    eligible=rng.permutation(np.flatnonzero(novel))
    _,representative=np.unique(ids[len(train):][eligible],return_index=True)
    unseen=rng.permutation(rest[eligible[representative]])[:512]
    assert len(unseen)>=32
    test=np.r_[changes,control,unseen]
    grp[test]=np.repeat([0,1,2],[len(changes),len(control),len(unseen)])
    return test


def temporal(task,seed):
    from regime_inputs import BASE
    rng=np.random.default_rng(seed)
    name='metro' if task.startswith('metro') else task
    transfer=task=='care-B-transfer'
    if transfer:name='care-B-83'
    with np.load(BASE/f'{name}.npz',allow_pickle=False) as src:
        cols,grp,times,values=(src[k] for k in ('cols','grp','times','values'))
        size=8192 if name.startswith('ff') else 16384
        train=rng.choice(np.flatnonzero(grp==-1),size,replace=False)
        if task=='metro-shift':
            test=metro_shift(src['raw'],grp,times,train,rng)
        elif name=='metro':
            test=np.concatenate([rng.choice(np.flatnonzero(grp==j),128,replace=False) for j in range(8)])
        elif name.startswith('ff'):
            test=np.flatnonzero(grp>=0)
        else:
            test=rng.choice(np.flatnonzero(grp==0),1024,replace=False)
        raw=src['raw'][np.r_[train,test]].astype(float)
    if transfer:
        # Asset 2 before July -> asset 14 during the August/September event.
        with np.load(BASE/'care-B-34.npz',allow_pickle=False) as other:
            assert np.array_equal(cols,other['cols'])
            target=np.random.default_rng(seed)
            target.choice(np.flatnonzero(other['grp']==-1),size,replace=False)
            chosen=target.choice(np.flatnonzero(other['grp']==0),1024,replace=False)
            raw[size:]=other['raw'][chosen]
            values[test]=other['values'][chosen]
            times[test]=10**8+other['times'][chosen]
    if name.startswith('care'):
        wanted={'A':32,'B':64,'C':128}[name.split('-')[1]]
        # Retain sensors in metadata order, preferring means and then deviations.
        ids=[j for j,v in enumerate(raw[:64].T)
             if np.isfinite(v).sum()>=60 and np.nanstd(v)>1e-8][:wanted]
        if len(ids)!=wanted:raise ValueError((task,seed,len(ids),wanted))
        raw,cols=raw[:,ids],cols[ids]
    elif task=='metro-no-comp':
        keep=cols!='COMP'
        raw,cols=raw[:,keep],cols[keep]
    elif task=='metro-analog':
        raw,cols=raw[:,:6],cols[:6]
    center=np.nanmedian(raw[:64],axis=0)
    raw=np.where(np.isfinite(raw),raw,center)
    scale=np.std(raw[:64],axis=0)
    scaled=(raw-center)/np.where(scale>1e-8,scale,1.)
    scaled=np.clip(scaled,-12.,12.)
    levels=8 if len(cols)>=32 else 16
    X=np.zeros_like(raw,dtype=int)
    shape=[]
    axes=[]
    for j,c in enumerate(cols):
        if name=='metro' and j>=6:
            X[:,j]=raw[:,j].astype(int)
            shape.append(2)
        else:
            edges=np.unique(np.quantile(raw[:64,j],np.arange(1,levels)/levels))
            X[:,j]=np.searchsorted(edges,raw[:,j])
            shape.append(len(edges)+1)
            axes.append(j)
    assert np.isfinite(scaled).all() and (X>=0).all() and (X<np.array(shape)).all()
    return dict(x=X[:size],z=X[size:],y=values[train],truth=values[test],
                cols=cols,shape=shape,ordered=axes,segment=grp[test],
                rawx=scaled[:size],rawz=scaled[size:],train=times[train],test=times[test])

"""Observed design points only. No Cartesian expansion of invalid settings."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[2]/'tmp'/'regime_sources'
CODECS=('vp9','vp9-pair','vp9-adjacent','vp8','opus','lrzip','hsqldb')
BUDGETS=(64,256,1024,4096,16384)


def software(task):
    if task not in CODECS:raise KeyError(task)
    name={'vp8':'VP8','opus':'Opus','lrzip':'lrzip','hsqldb':'HSQLDB'}.get(task,'VP9')
    d=pd.read_csv(BASE/(name+'.csv'),sep=';')
    if name=='VP8':
        # Invalid executions in newer releases. Use identical support across versions.
        d=d[~((d.rtQuality==1)&(d.twoPass==1))].reset_index(drop=True)
    fields={}
    ordered=[]
    def add(key,vec,order=False):
        if order:
            ordered.append(len(fields))
        fields[key]=pd.factorize(vec,sort=True)[0]
    def group(key,names,order=False):
        sel=d[names]
        assert (sel.sum(axis=1)<=1).all()
        add(key,sel.to_numpy()@np.arange(1,len(names)+1),order)

    add('revision',pd.factorize(d.revision,sort=False)[0],True)
    if name=='lrzip':
        group('compression',list(d.filter(regex='^compression.')))
        add('disableTesting',d.disableCompressibilityTesting)
        for k in ('level','maxWindowSize','processorCount'):
            group(k,list(d.filter(regex='^'+k+'_')),True)
    elif name=='HSQLDB':
        group('mode',['aes','blowfish'])
        group('transaction',['mvlocks','mvcc','locks'])
        for k in ('memoryTables','log','incrementalBackup','defrag'):
            add(k,d[k])
        for k in ('cacheSize','defragLimit','logSize'):
            group(k,list(d.filter(regex='^'+k+'_')),True)
    elif name!='Opus':
        add('twoPass',d.twoPass)
        group('quality',['bestQuality','goodQuality','rtQuality'])
        add('constantBitrate',d.constantBitrate)
        group('alt',['autoAltRef','noAltRef'])
        add('allowResize',d.allowResize)
        if name=='VP9':
            add('columnTiling',d.columnTiling)
            add('rowTiling',d.rowTiling)
        for k in (['threads','tokenParts'] if name=='VP8' else ['threads'])+['arnrMaxFrames','arnrStrength']:
            group(k,list(d.filter(regex='^'+k+'_')),True)
    else:
        for k in ['cbr','cvbr','forcemono']:
            add(k,d[k])
        group('bandwidth',['NB','MB','WB','SWB','FB'],True)
        group('frameSize',['lowest','default','highest'],True)
        for k in ['channels','samplingRate','bitRate','complexity']:
            group(k,list(d.filter(regex='^'+k+'_')),True)
    cols=list(fields)
    x=np.column_stack(list(fields.values()))
    y=d.performance.to_numpy(float)
    assert np.min(x)==0 and len(np.unique(x,axis=0))==len(x)
    return x,y,cols,ordered


def codec(task,seed):
    x,y,cols,ordered=software(task)
    rng=np.random.default_rng(seed)
    if task.startswith('vp9'):
        j=cols.index('threads')
        _,group_id=np.unique(np.delete(x,[0,j],axis=1),axis=0,return_inverse=True)
        assert np.unique(group_id).size==752
        chosen=np.isin(group_id,rng.choice(752,80,replace=False))
        test=np.where(chosen & np.isin(x[:,j],[0,3]))[0]
        train=np.where(~chosen if task!='vp9-pair' else ~np.isin(np.arange(len(y)),test))[0]
        # Keep identical stochastic priorities for both exposure designs.
        priority=rng.random(len(y))
        train=train[np.argsort(priority[train])]
        groups=group_id[test]
        segment=x[test,0]*2+x[test,cols.index('columnTiling')]
        threads=x[test,j]
    else:
        _,gid=np.unique(x[:,1:],axis=0,return_inverse=True)
        revisions=len(np.unique(x[:,0]))
        assert len(y)==revisions*len(np.unique(gid))
        testmask=np.isin(gid,rng.choice(np.unique(gid),int(np.ceil(1024/revisions)),replace=False))
        train=rng.permutation(np.where(~testmask)[0])
        test=np.where(testmask)[0]
        segment=x[test,0]
        groups=gid[test]
        threads=np.zeros(len(test),int)
    limit=8192 if task=='hsqldb' else 16384
    assert len(train)>=limit and len(test)>=1024 and not np.intersect1d(test,train).size
    if task=='vp9-adjacent':
        front=['revision','columnTiling','threads']
        order=[cols.index(k) for k in front+[c for c in cols if c not in front]]
        x=x[:,order]
        cols=[cols[j] for j in order]
        ordered=[i for i,j in enumerate(order) if j in ordered]
    return dict(x=x[train[:limit]],y=y[train[:limit]],z=x[test],truth=y[test],
                shape=x.max(0)+1,ordered=np.array(ordered),cols=np.array(cols),segment=segment,
                group=groups,threads=threads,train=train[:limit],test=test)


def inputs(task,seed):
    if task in CODECS:
        return codec(task,seed)
    from regime_timeseries import temporal
    return temporal(task,seed)

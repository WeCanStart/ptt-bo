"""Convert observed time series to row panels. Only labels for splitting are retained."""
from regime_inputs import BASE
from pathlib import Path
import numpy as np
import pandas as pd
import zipfile,io

CARE={'A':(68,25),'B':(34,83),'C':(55,8)}


def save(name,features,target,groups):
    # groups: -2 excluded, -1 train pool, non-negative predefined holdouts.
    keep=(groups!=-2)&np.isfinite(target)
    raw=features.to_numpy(dtype=np.float32)[keep]
    grp=groups[keep]
    print(name,raw.shape,np.unique(grp,return_counts=True),flush=True)
    np.savez(BASE/(name+'.npz'),raw=raw,values=np.asarray(target,dtype=float)[keep],
             times=np.where(keep)[0],cols=np.asarray(features.columns,dtype=str),grp=grp)


def metro():
    z=zipfile.ZipFile(BASE/'metro.zip')
    df=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('csv'))),
                   index_col=0,parse_dates=['timestamp'])
    t=df.pop('timestamp')
    y=df.pop('Motor_current')
    intervals=[('2020-04-18','2020-04-19'),('2020-05-29 23:30','2020-05-30 06:00'),
               ('2020-06-05 10:00','2020-06-07 14:30'),('2020-07-15 14:30','2020-07-15 19:00')]
    g=np.full(len(y),-1)
    for i,(l,r) in enumerate(intervals):
        start,end=pd.Timestamp(l),pd.Timestamp(r)
        g[(t>=start-pd.Timedelta(days=1))&(t<end+pd.Timedelta(days=1))]=-2
        g[(t>=start)&(t<end)]=i
    # Match the time of day and day of week, with a day of separation.
    for i,(l,r) in enumerate(intervals):
        start,end=pd.Timestamp(l)-pd.Timedelta(days=7),pd.Timestamp(r)-pd.Timedelta(days=7)
        if ((t>=start)&(t<end)&(g==-1)).sum()<128:
            start+=pd.Timedelta(days=21)
            end+=pd.Timedelta(days=21)
        inside=(t>=start)&(t<end)&(g==-1)
        g[(t>=start-pd.Timedelta(days=1))&(t<end+pd.Timedelta(days=1))&(g==-1)]=-2
        g[inside]=i+4
    save('metro',df,y,g)


def finance():
    z=zipfile.ZipFile(BASE/'ff.zip')
    lines=z.read(z.namelist()[0]).decode('latin-1').splitlines()[9:]
    table=pd.read_csv(io.StringIO('\n'.join(lines[:next(i for i,l in enumerate(lines) if not l.strip())])),
                       index_col=0).replace([-99.99,-999],np.nan).dropna()
    y=table.pop('Banks')
    g=np.full(len(y),-1)
    for i,t in enumerate([20080915,20200311]):
        mid=table.index.searchsorted(t)
        g[mid-80:mid+80]=-2
        g[mid-60:mid]=2*i
        g[mid:mid+60]=2*i+1
    # Four additional 196-session controls outside the two event windows.
    for i,t in enumerate([19800101,19900101,20000101,20150101]):
        mid=table.index.searchsorted(t)
        assert np.all(g[mid-20:mid+216]==-1)
        g[mid-20:mid+216]=-2
        g[mid:mid+196]=4+i
    save('ff-banks',table,y,g)


def wind(farm,event):
    info=pd.read_csv(BASE/f'care_{farm}_event_info.csv',sep=';').set_index('event_id').loc[event]
    desc=pd.read_csv(BASE/f'care_{farm}_feature_description.csv',sep=';')
    path=BASE/f'care_{farm}_{event}.csv.gz'
    target={'A':'power_30_avg','B':'power_62_avg','C':'power_2_avg'}[farm]
    # Exclude direct electrical proxies, extrema and all status fields.
    ok=~desc.description.str.contains('power|current|voltage|torque|energy|load|discharge',case=False,na=False)
    ok&=~desc.sensor_name.str.contains('power')
    ok&=~desc.is_counter.astype(str).str.lower().eq('true')
    allowed=set(desc[ok].sensor_name)
    cols=pd.read_csv(path,sep=';',nrows=0).columns
    chosen=[c for suffix in ('avg','std','min','max') for c in cols
            if c.endswith('_'+suffix) and c.rsplit('_',1)[0] in allowed]
    df=pd.read_csv(path,sep=';',usecols=chosen+['time_stamp',target,'train_test'])
    t=pd.to_datetime(df.time_stamp)
    a,b=pd.Timestamp(info.event_start),pd.Timestamp(info.event_end)
    g=np.full(len(t),-2)
    g[(df.train_test=='train')&(t<a-pd.Timedelta(days=1))]=-1
    g[(df.train_test=='prediction')&(t>=a)&(t<=b)]=0
    save(f'care-{farm}-{event}',df[chosen],df[target],g)


if __name__=='__main__':
    finance()
    metro()
    for farm,events in CARE.items():
        for event in events:
            wind(farm,event)

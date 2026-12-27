"""Archive the completed VP9, VP8 and Opus comparisons separately."""
import run_regime as r
import queue_regime as q
import regime_controls as c
import summarize_regime as summary
from finish_regime import plot
import pandas as pd
import time

DEST=r.a.ROOT/'results'/'regime_study'/'codecs'
TASKS=r.CODECS[:5]


def export():
    for key in TASKS:
        while True:
            try:
                with q.lock(key):break
            except OSError:time.sleep(30)
    summary.report()
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ('recovery','groups','transitions'):
        df=pd.read_csv(summary.OUT/(name+'.csv'))
        df=df[df.task.isin(TASKS)&~df.method.str.startswith('log-')]
        if name=='recovery':
            assert len(df)==sum((len(q.methods(t))+len(c.controls(t)))*5 for t in TASKS)
        if name=='transitions':assert len(df)==3*2*6*len(c.LOG)
        df.to_csv(DEST/(name+'.csv'),index=False,float_format='%.9g')
    rows=[]
    for t in TASKS:
        for s in r.SEEDS:
            for m in (*q.methods(t),*c.controls(t)):
                d=summary.load(r.path(t,s,m))
                for n in q.sizes(t):
                    ck=d['checkpoints'][str(n)]
                    row=dict(task=t,n=n,method=m,seed=s,mask=d['mask'],error=ck['error'],
                             rmse=ck['rmse'],mae=ck['mae'],speed_mae=ck.get('speed_mae'),
                             nonpositive=ck.get('nonpositive'))
                    rows.append(row)
    data=pd.DataFrame(rows)
    assert data.groupby(['task','seed'])['mask'].nunique().eq(1).all()
    assert data.groupby(['task','method','n'])['seed'].nunique().eq(16).all()
    data.to_csv(DEST/'paired.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    plot(DEST)
    print(len(data),'records',len(data.task.unique()),'designs',flush=True)


if __name__=='__main__':export()

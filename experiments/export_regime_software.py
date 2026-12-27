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


def training():
    import regime_als
    regime_als.summarize()
    tasks=[t for t in TASKS if t in c.RANK_TASKS]
    rows=[]
    for t in tasks:
        for s in r.SEEDS:
            mask=summary.load(r.path(t,s,'tt-nosm'))['mask']
            for m in ('tt-nosm',*c.RANKS,'als-3','als-6'):
                data=summary.load(r.path(t,s,m))
                assert data['mask']==mask
                for n in q.sizes(t)[2:]:
                    rec=data['checkpoints'][str(n)]
                    row=dict(task=t,n=n,method=m,seed=s,error=rec['error'],mask=mask,cpu=rec['cpu'])
                    for step,entry in rec.get('trajectory',{}).items():
                        row['cycle_'+step]=entry['error']
                    rows.append(row)
    df=pd.DataFrame(rows)
    assert len(df)==4*16*6*3
    df.to_csv(DEST/'training.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for file in ('rank','als'):
        z=pd.read_csv(summary.OUT/(file+'.csv'))
        subset=z[z.task.isin(tasks)]
        assert len(subset)==len(tasks)*3*(4 if file=='rank' else 6)
        subset.to_csv(DEST/(file+'.csv'),index=False,float_format='%.9g')
    plot_training(df)


def plot_training(df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    main=pd.read_csv(DEST/'paired.csv.gz')
    data=pd.concat([df,main[main.method.isin(['gp','trees'])]],ignore_index=True)
    data=data[data.n>=1024]
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.8))
    for ax,t in zip(axes,('vp9','vp8','opus')):
        for m,label,color in [('tt-nosm','Adam  ·  ранг 3, 80 шагов','#8d8d8d'),
                              ('r6-long','Adam  ·  ранг 6, 320 шагов','#256f9f'),
                              ('als-6','ALS  ·  ранг 6, 12 циклов','#059679'),
                              ('gp','ГП','#d0491f'),('trees','ExtraTrees','#252a36')]:
            z=data[(data.task==t)&(data.method==m)].groupby('n').error
            assert (z.count()==16).all()
            y=z.median()
            ax.plot(y.index,y.values,label=label,color=color,marker='o',ms=4,lw=2)
            if m in ('als-6','gp'):
                ax.fill_between(y.index,z.quantile(.25).to_numpy(),z.quantile(.75).to_numpy(),
                                color=color,alpha=.12,lw=0)
        ax.set_title('Opus' if t=='opus' else t.upper(),loc='left',fontweight='bold')
        ax.spines[['top','right']].set_visible(False)
        ax.set_xscale('log',base=2)
        ax.set_yscale('log')
        ax.set_xticks([1024,4096,16384])
        ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
        ax.grid(True,color='#e1e6e9')
        ax.set_axisbelow(True)
        ax.set_xlim(800,21500)
    axes[0].set_ylabel('Нормированная ошибка')
    fig.subplots_adjust(left=.075,right=.975,bottom=.28,top=.78,wspace=.31)
    fig.text(.075,.925,'Точность восстановления времени выполнения',fontsize=16,fontweight='bold')
    fig.text(.075,.866,'Медианы по 16 разбиениям. Полосы показывают 25-й и 75-й процентили для ALS и ГП.',fontsize=10)
    fig.text(.5,.15,'Число наблюдений',ha='center')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.savefig(DEST/'training.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    import sys
    if '--training' in sys.argv:training()
    else:export()

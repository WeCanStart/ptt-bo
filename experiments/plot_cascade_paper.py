"""Redraw all paper figures and software summaries from published histories."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from example_cascade import cascade
from synthetic_ucb import data
from replicate_synthetic_ucb import ARMS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper' / 'cascade'
SYN = ROOT / 'results' / 'synthetic_ucb'
REAL = ROOT / 'results' / 'ucb_transfer'
teal, blue, red, grey, ochre = '#006967','#3556a3','#af402e','#576579','#9f6404'
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#869199','axes.axisbelow': True,
                     'grid.color':'#d9e0e5', 'grid.linestyle':':','pdf.fonttype':42})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(name+'.pdf'), bbox_inches='tight', pad_inches=.04,
                metadata={'CreationDate':None})
    plt.close(fig)


def example():
    fig, (a,b) = plt.subplots(1,2,figsize=(7.1,2.24),gridspec_kw={'width_ratios':[1,1.5]})
    x = cascade(*np.indices((16,16)),15)
    cm = LinearSegmentedColormap.from_list('sign',[red,'#f8f6f1',teal])
    a.imshow(x, norm=TwoSlopeNorm(0,x.min(),x.max()), cmap=cm)
    a.set(xticks=[0,5,10,15],yticks=[0,5,10,15],xlabel='Вторая настройка',ylabel='Первая настройка')
    a.scatter([0],[0],marker='*',s=24,c='white',linewidth=0)
    vals=x[[15,0,15,0],[15,15,0,0]]
    b.barh(range(4),vals,color=[blue,red,red,teal],height=.62)
    b.set(yticks=range(4),yticklabels=['(15, 15)','(0, 15)','(15, 0)','(0, 0)'],
          xlim=(-9.6,16.3),xticks=[-5,0,5,10,15],xlabel='Значение функции')
    b.invert_yaxis()
    b.grid()
    b.axvline(0,color=grey,lw=.8)
    for i,v in enumerate(vals):
        b.text(v+np.sign(v)*.4,i,f'{v:.2f}'.replace('.',','),va='center',ha='left' if v>0 else 'right')
    fig.subplots_adjust(wspace=.48)
    save(fig,'switches')


def controls():
    d=pd.read_csv(SYN/'summary.csv').query("task=='invert-3'").set_index('method')
    fig, axes=plt.subplots(1,2,figsize=(7.4,3.35),gridspec_kw={'width_ratios':[1,1]})
    labels=['TT, μ + 10σ','TT, только μ','TT, μ + σ','TT, только σ','Нач. дисперсии, 10','Нач. дисперсии, 20','Перестановка, 10','Ансамбль TT, 4','Ансамбль TT, 20',
            'ГП, 4','ГП, 10','ГП, улучшение','ГП, аддитивный, 20','ГП, Хэмминг, 20','Деревья, 10','SPTT, 1','PROTES','Случайный поиск']
    order=[*d.index[:7],'ensemble@4','ensemble@20',*d.index[7:13],*d.index[-3:]]
    assert len(set(order))==len(d)==18 and order[12]=='additive@20'
    for k,a in enumerate(axes):
        a.set(yticks=range(9),yticklabels=labels[9*k:9*k+9],xticks=[0,32,64,96,128],
              xlim=(0,153),ylim=(8.6,-.6),xlabel='Попаданий из 128')
        a.grid()
        for i,m in enumerate(order[9*k:9*k+9]):
            v=d.loc[m,'hits']
            c=blue if k else (teal if i==0 else grey)
            a.hlines(i,0,v,color=c,lw=2)
            a.plot(v,i,'o',color=c,ms=5)
            a.text(v+5,i,str(v),va='center',fontsize=9)
    fig.subplots_adjust(wspace=1.02)
    save(fig,'controls')


def curves():
    with np.load(SYN/'replication_histories.npz') as z:
        ids=z['invert-3']
    loss=[]
    for seed,rows in enumerate(ids,20000):
        y=data('invert-3',seed)[1]
        loss.append((y.max()-np.maximum.accumulate(y[rows],axis=1)[:,31::4])/np.ptp(y))
    loss=np.array(loss)
    stats=pd.read_csv(SYN/'replication_curves.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.35,3.26))
    for m,label,c,style,marker in [('tt@10','TT, μ + 10σ',teal,'-','o'),('variance','TT, только σ',ochre,'--','s'),
                                  ('gp@4','ГП, μ + 4σ',blue,'-.','^'),('gp@10','ГП, μ + 10σ',red,':','D')]:
        v=loss[:,ARMS.index(m)]
        s=stats[stats.method==m]
        np.testing.assert_allclose(s.mean_regret,v.mean(0))
        np.testing.assert_allclose(s.success,(v==0).mean(0))
        for ax,z in [(a,v),(b,100.*(v==0))]:
            avg=z.mean(0)
            half=1.96*z.std(0,ddof=1)/np.sqrt(len(z))
            ax.plot(s.n,avg,style,marker=marker,ms=3.7,markevery=4,lw=1.85,label=label,color=c)
            ax.fill_between(s.n,np.maximum(.001,avg-half),avg+half,color=c,alpha=.1,lw=0)
    for ax in (a,b):
        ax.set(xticks=range(32,129,16),xlim=(32,128),xlabel='Число измерений')
        ax.grid(which='major')
    a.set(yscale='log',ylim=(.004, .75),ylabel='Средний регрет',yticks=[.005,.01,.02,.05,.1,.2,.5])
    a.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
    b.set(ylabel='Попадания в максимум, %',ylim=(0,102))
    fig.subplots_adjust(wspace=.39)
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.21),frameon=False,ncol=4,columnspacing=1.0)
    save(fig,'budget')


def transfer():
    with np.load(REAL/'search.npz') as z:
        loss=z['regret']
        rows=z['rows']
        tasks=z['tasks'].tolist()
        methods=z['methods'].tolist()
    assert loss.shape==rows.shape==(5,16,34,128)
    assert np.all(rows[:,:,:,:32]==rows[:,:,0:1,:32]) and np.all(np.diff(np.sort(rows),axis=-1)>0)
    assert np.all(np.diff(loss,axis=-1)<=0) and np.all((0<=loss)&(loss<=1))
    records=[]
    end=loss[:,:,:,-1]
    ref=end[:,:,methods.index('tt-nosm@10')]
    for j,t in enumerate(tasks):
        for k,m in enumerate(methods):
            v=end[j,:,k]
            records.append((t,m,v.mean(),np.median(v),int((v==0).sum()),int((ref[j]<v).sum()),int((ref[j]>v).sum())))
    pd.DataFrame(records,columns=['task','method','mean','median','hits','only_better_tt10','only_worse_tt10']).to_csv(
        REAL/'summary.csv',index=False,float_format='%.10g')
    fig,a=plt.subplots(figsize=(7.05,2.95))
    bars=[('tt-nosm-greedy','TT, только μ',grey),('tt-nosm','TT, μ + σ',ochre),
          ('tt-nosm@10','TT, μ + 10σ',teal),('gp','ГП, μ + σ',blue),('gp@4','ГП, μ + 4σ',red)]
    for k,(m,label,c) in enumerate(bars):
        hits=(end[:,:,methods.index(m)]==0).sum(1)
        bars1=a.bar(np.arange(5)+.165*(k-2),hits,.15,label=label,color=c)
        a.bar_label(bars1,padding=1,fontsize=8)
    assert tasks==['vp9','vp8','opus','lrzip','hsqldb']
    a.set(xticks=range(5),xticklabels=['VP9','VP8','Opus','lrzip','HSQLDB'],ylim=(0,16.8),
          yticks=range(0,17,4),ylabel='Попаданий из 16')
    a.grid()
    a.legend(loc='lower center',bbox_to_anchor=(.5,-.32),ncol=5,fontsize=9,frameon=False,handlelength=1,columnspacing=1)
    save(fig,'transfer')


if __name__=='__main__':
    example()
    controls()
    curves()
    transfer()

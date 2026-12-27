"""One-shot recovery of unfinished tasks and export after the batch queues exit."""
import run_regime as r
import queue_regime as q
import regime_controls as c
import regime_search as bo
import summarize_regime as summary
import subprocess,time,sys,json
from pathlib import Path


def wait():
    for key in ('vp9','metro','search','extra','lrzip','log','linear','summary'):
        print('Waiting for',key,flush=True)
        while True:
            try:
                with q.lock(key):break
            except OSError:time.sleep(300)


def command(file,*args):
    print(time.ctime(),file,*args,flush=True)
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(file+'.py')),*args],check=True)


def resume():
    # Keep one retry bounded. Never re-run a completed arm.
    schedule=list(q.jobs(c.TASKS,r.SEEDS))
    missing=sorted({task for task,seed,arms,n in schedule if q.missing((task,seed,arms,n))})
    if missing:command('queue_regime',*missing,'--name','resume','--workers','4')
    if any(not bo.path(t,s,m).exists() for t in bo.TASKS for s in r.SEEDS for m in bo.ARMS):
        command('regime_search','3')
    if any(not r.path(t,s,m).exists() for t in c.TASKS for s in r.SEEDS for m in c.controls(t)):
        command('regime_controls','linear')
    def needs(task,s,m,budgets):
        d=summary.load(r.path(task,s,m))
        return not d or not all(str(b) in d['checkpoints'] for b in budgets)
    if any(needs(t,s,m,(1024,4096,q.max_budget(t))) for t in c.RANK_TASKS
           for s in r.SEEDS for m in c.RANKS) or any(
               not (r.OUT/'transitions'/f'{t}_{s}_{m}_{b}.json').exists()
               and 'transitions' not in summary.load(r.path(t,s,m))['checkpoints'][str(b)]
               for t in r.CODECS[:3] for s in r.SEEDS for b in (1024,4096) for m in c.REPLAY):
        command('regime_controls','extra')
    if any(needs(t,s,'log-'+m,(1024,4096)) for t in r.CODECS[:3] for s in r.SEEDS for m in c.LOG):
        command('regime_controls','log')


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from matplotlib.ticker import FormatStrFormatter
    for series in ('recovery','search'):
        data=output/(series+'.csv')
        if not data.exists():continue
        df=pd.read_csv(data)
        names=df.task.unique()
        methods=['tt','tt-nosm','tucker','axis','qtt','gp','additive','trees']
        colors=['#1b577d','#2281ba','#009983','#842da1','#cca117','#e44a21','#923d25','#292c32']
        if series=='search':
            methods+=['random','gp-ei']
            colors+=['#999999','#c85583']
        else:
            methods+=['gp-raw','trees-raw']
            colors+=['#e28952','#707780']
        for page,i in enumerate(range(0,len(names),6),1):
            fig,axs=plt.subplots(2,3,figsize=(14,8.1),layout='none')
            legend={}
            for ax,t in zip(axs.flat,names[i:i+6]):
                sub=df[df.task==t]
                ax.set_title(t,loc='left',fontweight='bold',pad=8)
                for m,color in zip(methods,colors):
                    z=sub[sub.method==m].sort_values('n')
                    if len(z)==0:continue
                    line,=ax.plot(z.n,z['median'],color=color,label=m,linewidth=1.8,
                        linestyle='--' if m in ('gp-raw','trees-raw','random','tt-nosm') else '-',
                        marker='o' if series=='recovery' else None,markersize=3)
                    legend[m]=line
                ax.grid(True,color='#e1e6e9',linewidth=.75)
                ax.set_axisbelow(True)
                ax.spines[['right','top']].set_visible(False)
                if series=='recovery':
                    ax.set_xscale('log',base=2)
                    ax.set_yscale('log')
                    ax.set_xticks(np.sort(sub.n.unique()))
                    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
                else:
                    ax.set_xticks([32,56,80,104,128])
                    ax.set_ylim(bottom=0)
            for ax in axs.flat[len(names[i:i+6]):]:ax.axis('off')
            fig.subplots_adjust(left=.07,right=.97,top=.88,bottom=.18,hspace=.35,wspace=.28)
            fig.suptitle('Восстановление по общим наблюдениям' if series=='recovery' else
                         'Поиск минимального времени выполнения',x=.07,y=.97,ha='left',fontsize=17)
            fig.supylabel('Медиана нормированной ошибки' if series=='recovery' else
                          'Медиана нормированного регрета',x=.01,fontsize=11)
            fig.supxlabel('Число наблюдений',y=.101,fontsize=11)
            fig.legend(legend.values(),legend.keys(),loc='lower center',ncol=5,frameon=False)
            fig.savefig(output/f'{series}_{page}.png',dpi=145)
            plt.close(fig)


def finish():
    if '--plot' in sys.argv:
        plot(summary.OUT)
        return
    with q.lock('finish'):
        if '--after' in sys.argv:wait()
        resume()
        ok=summary.report()
        plot(summary.OUT)
        print('Complete',ok,flush=True)
        if not ok:raise SystemExit(1)


if __name__=='__main__':finish()

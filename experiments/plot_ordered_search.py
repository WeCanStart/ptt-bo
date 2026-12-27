"""Paper figure from per-round records and independent software-free test systems."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'ordered_search'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#869199','axes.axisbelow':True,'grid.color':'#d9e0e5',
                     'grid.linestyle':':','pdf.fonttype':42})


def draw():
    phase=pd.read_csv(OUT/'phase_curves.csv')
    rotors=pd.concat([pd.read_csv(OUT/'curves.csv').query("task=='rotors'"),
                      pd.read_csv(OUT/'rotors_curves.csv')]).drop_duplicates()
    series=[('tt','Сглаженный TT','#676c7a',':','s'),
            ('tucker','Tucker–TT','#006967','-','o'),
            ('gp','ГП','#ac492f','--','^'),
            ('periodic-gp','ГП на окружности','#3556a3','-.','D')]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.35,2.95))
    for label,name,color,style,marker in series:
        for ax,df,col in [(a,phase,'hits'),(b,rotors,'regret')]:
            block=df[df.method==label].sort_values('n')
            np.testing.assert_array_equal(block.n,np.arange(32,129,4))
            ax.plot(block.n,block[col],style,label=name,marker=marker,color=color,
                    ms=4,markevery=4,lw=1.8)
            ax.set(xticks=range(32,129,16),xlim=(32,128),xlabel='Число измерений')
            ax.grid(True)
    a.set(yticks=range(0,129,32),ylim=(-2,134),ylabel='Попаданий из 128')
    b.set(ylabel='Средний регрет',ylim=(0,None))
    b.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')))
    fig.subplots_adjust(wspace=.4)
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.24),
               ncol=4,frameon=False,columnspacing=1.25)
    for path in (OUT/'ordered.png',ROOT/'paper'/'cascade'/'ordered.pdf'):
        kwargs={'metadata':{'CreationDate':None}} if path.suffix=='.pdf' else {}
        fig.savefig(path,bbox_inches='tight',pad_inches=.05,dpi=160,**kwargs)
    plt.close(fig)


if __name__=='__main__':
    draw()

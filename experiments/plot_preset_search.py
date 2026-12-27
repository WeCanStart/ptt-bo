"""Paired combiner results from compact audited search histories."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot():
    out=Path(__file__).resolve().parents[1]/'results'/'preset_search'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#869199','axes.axisbelow':True,'grid.color':'#d9e0e5',
        'grid.linestyle':':','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
    colors=['#006967','#3556a3','#ac492f','#75777f']
    series=['tt@10','frozen@10','gp@6','tt@0']
    names=['TT, обученные дисперсии','TT, начальные дисперсии','ГП, β = 6','TT, только среднее']
    for ax,block,n,title in zip(axes,['holdout','gain'],[256,128],
                                ['Один усиленный режим в каждой ветви','Все амплитуды из одного распределения']):
        curves=pd.read_csv(out/(block+'_curves.csv'))
        for m,name,color,style,marker in zip(series,names,colors,['-','--','-.',':'],'os^D'):
            rows=curves[curves.method==m].sort_values('n')
            np.testing.assert_array_equal(rows.n,np.arange(32,129,4))
            ax.plot(rows.n,100*rows.hits/n,style,color=color,label=name,marker=marker,
                    markevery=4,lw=2,ms=4)
        ax.set(xticks=range(32,129,16),xlim=(31,129),ylim=(-2,100),xlabel='Число измерений')
        ax.set_title(title+'\n'+str(n)+' реализаций',fontsize=11,pad=10)
        ax.grid(True)
    axes[0].set_ylabel('Нашли точный максимум, %')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.15),
               ncol=4,frameon=False,columnspacing=1.3,fontsize=9.5)
    for ext in ['png','pdf']:
        fig.savefig(out/('combiner.'+ext),bbox_inches='tight',pad_inches=.1,dpi=150,
                    metadata={'CreationDate':None} if ext=='pdf' else {})
    plt.close(fig)

if __name__=='__main__':
    plot()

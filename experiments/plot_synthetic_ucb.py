"""Visualize a fixed function slice and measured success on independent cascades."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
import numpy as np
import pandas as pd
from synthetic_ucb import function
from analyze_synthetic_ucb import DEST


def plot(replication=False):
    prefix='replication_' if replication else ''
    df=pd.read_csv(DEST/(prefix+'curves.csv'))
    curves=df[df.task=='invert-3']
    plt.rcParams.update({'font.size':10,'text.color':'#122636','axes.labelcolor':'#253c4c',
                         'xtick.color':'#425766','ytick.color':'#425766'})
    fig=plt.figure(figsize=(13.2,5.75))
    fig.text(.055,.923,'Поиск максимума в каскаде из трёх усилителей',fontsize=19,weight='bold')
    fig.text(.055,.862,'Из 4096 настроек можно проверить 128. Первые 32 измерения одинаковы для всех методов.',fontsize=11)
    fig.text(.055,.757,'А    Пример функции при k = 15',weight='bold',fontsize=12)
    fig.text(.479,.757,'Б    Доля запусков, нашедших точный максимум',weight='bold',fontsize=12)
    ax=fig.add_axes([.063,.192,.243,.517])
    z=function('fixed-3',0)[1].reshape(16,16,16)[:,:,15]
    c=LinearSegmentedColormap.from_list('gain',['#a83440','#fcdbb8','#fffcf2','#75c3ba','#077569','#004748'])
    im=ax.imshow(z,origin='lower',norm=TwoSlopeNorm(0,vmin=z.min(),vmax=z.max()),cmap=c,interpolation='nearest')
    ax.scatter([0],[0],s=83,marker='*',c='#ffe677',edgecolors='#222222',linewidth=.4)
    ax.annotate('12,15',xy=(.3,.3),xytext=(3.1,3.8),fontsize=12,weight='bold',
                arrowprops=dict(arrowstyle='->',lw=1.3,color='#122636'))
    ax.set_xticks([0,3,6,9,12,15])
    ax.set_yticks([0,3,6,9,12,15])
    ax.set_xlabel('Второй регулятор, j')
    ax.set_ylabel('Первый регулятор, i')
    cb=fig.colorbar(im,cax=fig.add_axes([.328,.192,.012,.517]),ticks=[-5,0,3,6,9,12])
    cb.outline.set_visible(False)
    cb.set_label('Выходной сигнал')
    for sp in ax.spines.values():sp.set_visible(False)
    bx=fig.add_axes([.488,.192,.476,.517])
    lines=[('tt@10','TT, μ + 10σ','#006f65','-'),('gp@4','ГП, μ + 4σ','#365eb3','-'),
           ('ensemble@4','Ансамбль TT, μ + 4σ','#8e5aa5','-'),
           ('tt','TT, μ + σ','#b95424','--'),('tt@0','TT, только μ','#445765',':')]
    if replication:
        lines[3]=('variance','TT, только σ','#b95424','--')
    for m,label,color,style in lines:
        t=curves[curves.method==m]
        bx.plot(t.n,t.success,label=label,color=color,ls=style,lw=2.8 if m=='tt@10' else 1.9)
    bx.grid(True,color='#e0e6ea',linewidth=.8)
    bx.set_axisbelow(True)
    bx.set_xticks(np.arange(32,129,16))
    bx.set_yticks(np.arange(0,1.01,.2))
    bx.set_ylim(-.014,1.02)
    bx.set_xlim(32,128)
    bx.yaxis.set_major_formatter(mt.PercentFormatter(1))
    bx.set_xlabel('Число измерений')
    bx.spines[['right','top']].set_visible(False)
    bx.spines[['bottom','left']].set_color('#c3cfd5')
    bx.legend(loc='center right',fontsize=9.4,frameon=True,framealpha=.95,edgecolor='#ecf0f3')
    fig.text(.055,.039,'Звезда обозначает максимум. Красные полосы соответствуют одной инверсии знака.',fontsize=9)
    count=512 if replication else 128
    fig.text(.568,.039,f'{count} новых функций. Все кривые построены по общим стартам.',fontsize=9)
    fig.savefig(DEST/(prefix+'cascade.png'),dpi=155)
    plt.close(fig)


if __name__=='__main__':
    plot()
    if (DEST/'replication_curves.csv').exists():plot(True)

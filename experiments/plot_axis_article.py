"""Rebuild the four main figures and training diagnostic from the published CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
from axis_cases import surface

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results'/'axis_study'
OUT = ROOT/'paper'
fit = pd.read_csv(DATA/'fit.csv')
large = pd.read_csv(DATA/'large.csv').rename(columns={'q25':'error_q25','q75':'error_q75'})
allrows = pd.concat([fit,large],ignore_index=True)
assert len(large)==22*11 and len(fit.task.unique())==26
plt.rcParams.update({'font.size':9.2,'axes.titlesize':10,'axes.titleweight':'bold',
   'axes.labelsize':9.3,'axes.spines.top':False,'axes.spines.right':False,
   'axes.edgecolor':'#98a7af','axes.axisbelow':True,'pdf.fonttype':42,
   'xtick.labelsize':8.6,'ytick.labelsize':8.6,'legend.fontsize':9})
navy,sea,rust,purple='#20385e','#02796e','#b34316','#80418f'
fmt=FuncFormatter(lambda x,_:f'{x:g}'.replace('.',','))

def save(fig,key):
    fig.savefig(OUT/f'axis_{key}.pdf',bbox_inches='tight',pad_inches=.05,
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def grid(ax):
    ax.grid(True,ls='--',linewidth=.5,color='#c5d0d5')
    ax.yaxis.set_major_formatter(fmt)

def legend(fig,ax,n):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=n,loc='lower center',bbox_to_anchor=(.5,-.05),
               frameon=False,columnspacing=1.6)

fig,aa=plt.subplots(1,3,figsize=(6.55,1.98))
fig.subplots_adjust(wspace=.29,left=.065,right=.985,top=.81,bottom=.2)
j,i=np.indices((64,64))
x=np.column_stack([i.ravel(),j.ravel(),np.full((4096,2),32)])
vals=[surface(name,7300,x)[0].reshape(i.shape) for name in ('smooth4','jump4','tilt45')]
for a,z,title in zip(aa,vals,['Одна зависимость','Порог по первой оси','Наклонная граница']):
    im=a.imshow(z,origin='lower',extent=(0,1,0,1),cmap='viridis',
                vmin=np.min(vals),vmax=np.max(vals),interpolation='nearest',aspect='auto')
    a.set_title(title,fontsize=9.6)
    a.set_xticks([0,.5,1],['0','0,5','1'])
    a.set_yticks([0,.5,1],['0','0,5','1'])
    a.tick_params(length=2)
aa[0].set_ylabel('Вторая ось')
aa[1].axvline(.5,ls='--',color='white',lw=1.1)
aa[2].plot([0,1],[1,0],'--',color='white',lw=1.1)
fig.colorbar(im,ax=aa,pad=.022,aspect=13,format=fmt)
fig.text(.47,-.035,'Первая ось',ha='center')
save(fig,'intro')

fig,aa=plt.subplots(1,2,figsize=(6.6,2.52))
fig.subplots_adjust(wspace=.31,bottom=.29)
tasks=['jump4','tilt15','tilt30','tilt45']
ranks=pd.read_csv(DATA/'ranks.csv')
for ax in aa:
    grid(ax)
    ax.set_xticks(range(4),['0°','15°','30°','45°'])
for m,label,col,style,dx in [('gp','Гауссовский процесс',navy,'s--',-.045),
                             ('tucker','Tucker–TT',sea,'o-',.045)]:
    z=fit[(fit.budget==1024)&(fit.method==m)].set_index('task').loc[tasks]
    aa[0].errorbar(np.arange(4)+dx,z.error,[z.error-z.error_q25,z.error_q75-z.error],
                   fmt=style,ms=4,color=col,label=label,capsize=3)
aa[0].set_title('Ошибка восстановления')
v=ranks.groupby('task').rank99.quantile([.25,.5,.75]).unstack().loc[tasks].values.T
aa[1].errorbar(np.arange(4),v[1],[v[1]-v[0],v[2]-v[1]],fmt='D-',ms=4,capsize=3,color=rust)
aa[1].axhline(5,ls=':',lw=1.4,color=navy)
aa[1].text(2.95,5.7,'ранг модели',ha='right',color=navy,fontsize=8)
aa[1].set_title('Число компонент для 99 %')
aa[1].set_yticks([0,5,10,15,20])
aa[1].set_ylim(0,22)
legend(fig,aa[0],2)
save(fig,'angle')

fig,aa=plt.subplots(1,2,figsize=(6.6,2.84),sharey=True)
fig.subplots_adjust(wspace=.13,bottom=.32)
for ax,n in zip(aa,[1024,16384]):
    ax.set_yscale('log')
    grid(ax)
    ax.yaxis.set_major_locator(FixedLocator([.01,.03,.1,.3,1]))
    ax.minorticks_off()
    ax.set_xticks(range(4),['4','12','32','64'])
    ax.set_xlabel('Число осей')
    ax.set_title(f'{n:,} наблюдений'.replace(',',' '))
    for j,(m,label,col,style) in enumerate([('shared','Общий базис',navy,'s--'),
            ('axis','По осям',rust,'^:'),('axis-learn','По осям с поправкой',sea,'o-')]):
        q=allrows[(allrows.budget==n)&(allrows.method==m)].set_index('task').loc[
            ['mixed4','mixed12','mixed32','mixed64']]
        ax.errorbar(np.arange(4)+.065*(j-1),q.error,[q.error-q.error_q25,q.error_q75-q.error],
                    fmt=style,ms=4,capsize=2,color=col,label=label)
aa[0].set_ylabel('Ошибка')
legend(fig,aa[0],3)
save(fig,'basis')

fig,aa=plt.subplots(2,3,figsize=(6.65,4.35))
fig.subplots_adjust(wspace=.38,hspace=.57,bottom=.21)
for k,(ax,name,title) in enumerate(zip(aa.flat,['swnir-spectra','indian-pines','carphone','amino','flow','flower'],
                      ['SW-NIR','Indian Pines','Carphone','Amino Acid','Flow Injection','Flower'])):
    grid(ax)
    ax.set_title(title)
    ax.set_xticks(range(5),['64','256','1 024','4 096','16 384'])
    ax.tick_params(axis='x',labelsize=7.6,rotation=30,pad=1)
    if k%3==0:
        ax.set_ylabel('Ошибка')
    for m,label,col,style in [('gp','Гауссовский процесс',navy,'s--'),('tucker','Tucker–TT',sea,'o-')]:
        z=allrows[(allrows.task==name)&(allrows.method==m)].sort_values('budget')
        ax.plot(range(5),z.error,style,ms=3,color=col,label=label)
        ax.fill_between(np.arange(5),z.error_q25.to_numpy(),z.error_q75.to_numpy(),alpha=.15,color=col)
    ax.set_ylim(bottom=0)
fig.text(.51,.058,'Число наблюдений',ha='center')
legend(fig,aa.flat[0],2)
save(fig,'real')

train=pd.read_csv(DATA/'training_length.csv')
fig,aa=plt.subplots(1,3,figsize=(6.65,2.45))
fig.subplots_adjust(wspace=.42,bottom=.29)
for ax,name,title in zip(aa,['jump1','mixed4','jump64'],['Скачок, 1 ось','Смесь, 4 оси','Скачок, 64 оси']):
    grid(ax)
    ax.set_title(title)
    z=train[(train.task==name)&(train.method=='qtt')].sort_values('steps')
    ax.plot(z.steps,z.train,'s--',color=navy,ms=4,label='Обучение')
    ax.plot(z.steps,z.test,'o-',color=rust,ms=4,label='Скрытые точки')
    ax.set_xticks([80,480,960])
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Шаги Adam')
aa[0].set_ylabel('Ошибка')
legend(fig,aa[0],2)
save(fig,'steps')

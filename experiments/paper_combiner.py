"""Rebuild manuscript tables from the published summaries; no new model fits."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper'/'cascade'
def data(path):
    with (ROOT/'results'/(path+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def overview():
    """Matched TT ablations only. Do not mix in the 512-case replication."""
    groups=[
        ('Каскад усилителей',128,[r for r in data('synthetic_ucb/summary') if r['task']=='invert-3']),
        ('Сумматор с усилением',256,data('preset_search/holdout')),
        ('Сумматор без выделенного режима',128,data('preset_search/gain'))]
    fig,ax=plt.subplots(figsize=(7.1,2.4))
    for j,(method,label,color,marker) in enumerate([
            ('tt@0','Только среднее','#6a7480','s'),
            ('frozen@10','Начальные дисперсии','#aa471f','^'),
            ('tt@10','Обученные дисперсии','#006965','o')]):
        v=[]
        for _,n,rows in groups:
            row,=[r for r in rows if r['method']==method]
            assert int(row.get('n',row.get('repeats')))==n
            v.append(100*int(row['hits'])/n)
        ax.scatter(v,[2,1,0],label=label,c=color,marker=marker,s=52,zorder=3)
    ax.set_yticks([2,1,0],['Каскад усилителей (128)','Сумматор с усиленным режимом (256)',
                           'Без выделенного режима (128)'])
    ax.set(xlim=(-2,102),ylim=(-.45,2.45),xticks=np.arange(0,101,20),
           xlabel='Найден точный максимум, % реализаций')
    ax.grid(which='major',axis='both',color='#bdcbd6',ls=':',lw=.8)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='lower right',bbox_to_anchor=(1.03,1.015),ncol=3,fontsize=9.6,
              frameon=False,handletextpad=.1,columnspacing=1.35)
    fig.savefig(OUT/'overview.pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(fig)

def example():
    a=np.linspace(0,1.5,151)
    fig,ax=plt.subplots(figsize=(6.3,2.32))
    for u,v,col,ls in [(4,4,'#006967','-'),(1,1,'#3556a3','--'),(4,1,'#ac492f','-.')]:
        ax.plot(a,2*u*v*np.cos(a)-.55*(u*u+v*v),color=col,ls=ls,lw=2,
                label=f'({u}, {v})')
    ax.set(xlabel='Модуль разности фаз, рад',ylabel='Полезность',xlim=(0,1.5),
           xticks=np.arange(0,1.51,.3),yticks=np.arange(-15,16,5))
    ax.set_xticklabels(['0','0,3','0,6','0,9','1,2','1,5'])
    ax.spines[['top','right']].set_visible(False)
    ax.grid(which='major',axis='both',color='#bdcbd6',ls=':',lw=.8)
    ax.set_axisbelow(True)
    ax.legend(loc='center left',bbox_to_anchor=(1,.5),title='Амплитуды',frameon=False)
    fig.savefig(OUT/'signal.pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(fig)

def table(header,rows,subtitle,small='small'):
    assert all(len(r)==len(header) for r in rows)
    return '\n'.join([r'\par\medskip\noindent\textbf{'+subtitle+r'}\par\smallskip',
        '{\\'+small+r'\noindent\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+'r'*(len(header)-1)+r'@{}}',
        r'\toprule',' & '.join(header)+r'\\',r'\midrule',
        *[' & '.join(row)+r'\\' for row in rows],r'\bottomrule\end{tabular*}\par}'])

def short(row):
    return row['hits']+' / '+format(float(row['regret']),'.3f').replace('.',',')

def matrix(path,tasks,labels,cols,subtitle):
    d={(v['task'],v['method']):v for v in data(path)}
    rows=[[label]+[short(d[t,m]) for t in tasks] for m,label in labels]
    assert len(d)==len(tasks)*len(labels)
    return table(['Метод']+cols,rows,subtitle,'footnotesize')

def run():
    overview()
    example()
    (OUT/'combiner.pdf').write_bytes((ROOT/'results'/'preset_search'/'combiner.pdf').read_bytes())
    screen=data('preset_search/screen')
    d={(v['task'],v['method']):v['hits'] for v in screen}
    early=['tt@0','tt@4','tt@10','frozen@10','gp','gp@4','gp-ei']
    tasks=['line','thrust','bridge','combiner','balance','polar']
    names=['Линия','Двигатели','Цепь','Сумматор','Балансировка','Поляризация']
    out=[table(['Задача','TT 0','TT 4','TT 10','Нач. 10','ГП 1','ГП 4','ГП EI'],
        [[n]+[d[t,m] for m in early] for t,n in zip(tasks,names)],
        'Отбор задачи. Точные попадания из 12')]
    tune={v['method']:v for v in data('preset_search/tune')}
    out.append(table(['Вес','TT','TT, начальные дисперсии','ГП'],
        [[str(w)]+[short(tune[m+('@'+str(w) if w>1 else '')]) for m in ['tt','frozen','gp']]
         for w in [1,2,4,6,10,16,25]],'Настройка сумматора. Попадания из 32 / средний регрет'))
    out.append('При выборе по среднему получено '+short(tune['tt@0'])+
        ', при ожидаемом улучшении у ГП '+short(tune['gp-ei'])+'.')
    for section in ['holdout','gain']:
        stats=data('preset_search/'+section)
        tests={v['vs']:v for v in data('preset_search/'+section+'_tests')}
        labels=['TT 10','TT 0','Нач. 10','ГП 6','ГП EI','Перест.','ГП 4']
        def decimal(x,n=4):
            return f'{float(x):.{n}f}'.replace('.',',')
        rows=[]
        for z,label in zip(stats,labels):
            q=tests.get(z['method'])
            result=['---']*3
            if q:
                p=float(q['holm'])
                result=[q['wins']+' / '+q['losses'],'['+decimal(100*float(q['low']),1)+' до '+
                        decimal(100*float(q['high']),1)+']',
                        decimal(p,5) if p>=.00001 else r'$<10^{-5}$']
            rows.append([label,z['hits'],decimal(z['regret']),decimal(z['auc']),
                         z['found_pair']+' / '+z['hit_unseen'],*result])
        out.append(table(['Метод','Успехи',r'$R_{128}$',r'$\bar R$','П / М','В / Пор.','Интервал, п.п.',r'$p$'],
            rows,'С усиленным режимом, 256 реализаций' if section=='holdout' else
            'Без выделенного режима, 128 реализаций','footnotesize'))
    (OUT/'selection.tex').write_text('\n'.join(out)+'\n',encoding='utf-8')
    labels=['TT 10','TT 0','TT 1',r'TT, только $\sigma$','Нач. 10','Нач. 20','Перест. 10',
            'ГП 4','ГП 10','ГП EI','Аддитивный ГП 20','ГП Хэмминга 20','ExtraTrees 10',
            'Ансамбль TT 4','Ансамбль TT 20','SPTT 1','PROTES','Случайный поиск']
    methods=[z['method'] for z in data('synthetic_ucb/summary') if z['task']=='invert-3']
    assert methods==['tt@10','tt@0','tt','variance','frozen@10','frozen@20','shuffled@10',
                     'gp@4','gp@10','gp-ei','additive@20','hamming@20','trees@10','ensemble@4',
                     'ensemble@20','sptt','protes','random']
    out=[matrix('synthetic_ucb/summary',['invert-3','fixed-3','permute-3','perturb-3'],
          list(zip(methods,labels)),['Серия, 128','Фикс., 64','Оси, 32','Сумма, 32'],'Каскад и три проверки чувствительности')]
    out.append(matrix('ordered_search/summary',['arm','phase','heat','schedule','rotors'],
        [('tucker','Tucker--TT'),('tucker@0','Tucker--TT 0'),('gp','ГП'),('gp-ei','ГП EI'),
         ('additive','Аддитивный ГП'),('trees','ExtraTrees'),('tt','TT'),('tt@0','TT 0'),
         ('sptt','SPTT'),('random','Случайный')],
        ['Рычаг','Фазы','Нагрев','Нагрузка','Роторы'],'Упорядоченные настройки. По 24 реализации на задачу'))
    ph={z['method']:z for z in data('ordered_search/phase_summary')}
    ro={z['method']:z for z in data('ordered_search/rotors_summary')}
    out.append(table(['Метод','Фазы, 128','Роторы, 24'],
        [[l,short(ph[m]) if m in ph else '---',short(ro[m]) if m in ro else '---']
         for m,l in [('tt','TT'),('tt@0','TT 0'),('tt-nosm','TT без сглаживания'),('tucker','Tucker--TT'),
                     ('sptt','SPTT'),('gp','ГП'),('gp-ei','ГП EI'),('additive','Аддитивный ГП'),
                     ('trees','ExtraTrees'),('periodic-gp','ГП на окружности'),('periodic-gp-ei','ГП на окружности, EI'),
                     ('periodic-additive','Аддитивный ГП на окружности')]],
        'Новые примеры согласования фаз и повтор на тех же роторах','footnotesize'))
    (OUT/'families.tex').write_text('\n'.join(out)+'\n',encoding='utf-8')
    rows=data('ucb_transfer/summary')
    results={(z['task'],z['method']):z for z in rows}
    keys=list(dict.fromkeys(z['method'] for z in rows))
    assert len(keys)==34 and len(results)==170
    def cell(z):
        return z['hits']+' / '+format(1000*float(z['mean']),'.3f').replace('.',',')
    tab=table(['Метод','VP9','VP8','Opus','lrzip','HSQLDB'],
        [[r'\texttt{'+m+'}']+[cell(results[t,m]) for t in ['vp9','vp8','opus','lrzip','hsqldb']]
         for m in keys],'Попадания из 16 / средний регрет, умноженный на 1000','footnotesize')
    (OUT/'programs.tex').write_text(tab+'\n',encoding='utf-8')
    d={(v['task'],v['model'],v['n']):v for v in data('ordered_search/spread')}
    def values(t,m,n):
        z=d[t,m,n]
        return [f"{float(z[k]):.3f}".replace('.',',') for k in ('nrmse','rho')]+[
            f"{100*float(z['coverage']):.1f}".replace('.',',')]
    lines=[]
    for t,name in zip(['arm','phase','heat','schedule'],['Манипулятор','Фазы','Нагрев','Нагрузка']):
        for m,label in zip(['tt','tucker','gp','sptt','additive'],['TT','Tucker--TT','ГП','SPTT','Адд. ГП']):
            lines.append([name if m=='tt' else '',label,*values(t,m,'32'),*values(t,m,'128')])
    tab=table(['Задача','Модель',r'$E_{32}$',r'$\rho_{32}$',r'$C_{32}$',r'$E_{128}$',r'$\rho_{128}$',r'$C_{128}$'],
              lines,'Прогноз на общих скрытых точках после 32 и 128 измерений','footnotesize')
    (OUT/'spread.tex').write_text(tab+'\n',encoding='utf-8')

if __name__=='__main__':
    run()

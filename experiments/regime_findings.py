"""Paired hypotheses, kept separate from exploratory rankings across all TT methods."""
import run_regime as r
import queue_regime as q
import regime_controls as c
import regime_search as bo
import summarize_regime as summary
import pandas as pd
import numpy as np
import sys,time

OUT=summary.OUT


def paired(rows,case,n,left,right,a,b,metric='NRMSE'):
    a,b=np.array(a),np.array(b)
    assert a.shape==b.shape==(16,) and np.all(np.isfinite(a+b))
    diff=a-b
    rows.append(dict(case=case,n=n,metric=metric,left=left,right=right,
                     left_median=np.median(a),right_median=np.median(b),
                     delta=np.median(diff),q25=np.percentile(diff,25),q75=np.percentile(diff,75),
                     wins=int(sum(diff<0)),ties=int(sum(diff==0)),losses=int(sum(diff>0))))


def compare(task_a,task_b,method_a,method_b,rows,budgets,*,match='mask',segment=None):
    panels=[]
    for task,m in ((task_a,method_a),(task_b,method_b)):
        data=[summary.load(r.path(task,s,m)) for s in r.SEEDS]
        if not all(data):return
        panels.append(data)
    if match=='mask':
        assert all(u['mask']==v['mask'] for u,v in zip(*panels))
    for n in budgets:
        if not all(str(n) in d['checkpoints'] for panel in panels for d in panel):continue
        def value(d):
            ck=d['checkpoints'][str(n)]
            return ck['error'] if segment is None else ck['segments'][str(segment)]
        case=task_a if task_a==task_b else task_a+' vs '+task_b
        if segment is not None:case+=f' [{segment}]'
        paired(rows,case,n,method_a,method_b,*[[value(d) for d in panel] for panel in panels])


def hypotheses():
    rows=[]
    for t in c.TASKS:
        budgets=q.sizes(t)
        pairs=[('tt-nosm','tt'),('tucker','tt'),('tucker','tucker-mean'),
               ('tucker-joint','tucker'),('axis','shared'),('axis-learn','axis'),
               ('qtt','tt-nosm'),('qtt-level','qtt'),('hybrid','spline')]
        pairs += [(m,base) for m in ('tt-nosm','tucker','axis','qtt')
                  for base in ('gp','additive','trees','gp-split','ridge')]
        if t not in r.CODECS:
            pairs.extend([('gp-raw','gp'),('trees-raw','trees'),('tucker','gp-raw'),('tucker','trees-raw')])
        if t=='ff-banks':pairs.append(('pca5','ridge'))
        for m,k in pairs:compare(t,t,m,k,rows,budgets)
        if t in c.RANK_TASKS:
            for m,k in [('r3-long','tt-nosm'),('r6','tt-nosm'),('r6-long','r3-long'),('r6-long','r6'),
                        ('r6-long','gp'),('r6-long','trees')]:
                compare(t,t,m,k,rows,budgets[2:])
        if t.startswith('vp9'):
            for m in c.LOG:compare(t,t,'log-'+m,m,rows,(1024,4096))
        if t=='metro-shift':
            for j in range(3):
                for m in ('tt-nosm','tucker','qtt'):
                    for base in ('gp','trees','gp-raw','trees-raw'):
                        compare(t,t,m,base,rows,budgets,segment=j)
    for left,right in [('vp9-adjacent','vp9'),('vp9-pair','vp9'),('metro-no-comp','metro'),
                       ('metro-analog','metro'),('care-B-transfer','care-B-34')]:
        changes_train=left in ('vp9-pair','care-B-transfer')
        if changes_train:
            for s in r.SEEDS:
                x,y=r.inputs(left,s),r.inputs(right,s)
                np.testing.assert_array_equal(x['truth'],y['truth'])
                np.testing.assert_array_equal(x['test']%10**8,y['test'])
        for m in (*r.TT,*r.REF):
            compare(left,right,m,m,rows,q.sizes(left),match='test' if changes_train else 'mask')
    for t in bo.TASKS:
        panels=[{m:summary.load(bo.path(t,s,m)) for m in bo.ARMS} for s in r.SEEDS]
        if not all(all(d.values()) for d in panels):continue
        for d in panels:
            assert len({v['mask'] for v in d.values()})==1
            assert len({tuple(v['rows'][:32]) for v in d.values()})==1
        for m in ('axis','tucker','tt-nosm'):
            for k in (m+'-greedy','gp','gp-ei','trees','random','additive'):
                for n in (64,128):
                    paired(rows,t,n,m,k,*[[d[j]['regret'][n-1] for d in panels] for j in (m,k)],metric='regret')
                paired(rows,t,128,m,k,*[[np.mean(d[j]['regret'][35::4]) for d in panels]
                                      for j in (m,k)],metric='mean_regret')
    summary.write('paired_checks',rows)
    return pd.DataFrame(rows)


def md(df,where):
    subset=df.loc[where]
    if subset.empty:return ['Полного сравнения по 16 повторам пока нет.','']
    lines=['| Данные | n | Метод | Ориентир | Медианы | Разность | В / Р / П |',
           '|---|---:|---|---|---:|---:|---:|']
    for z in subset.itertuples():
        lines.append(f'| {z.case} | {z.n} | {z.left} | {z.right} | {z.left_median:.4g} / '
                     f'{z.right_median:.4g} | {z.delta:+.4g} | {z.wins} / {z.ties} / {z.losses} |')
    return lines+['']


def main():
    if '--after' in sys.argv:
        while True:
            try:
                with q.lock('finish'):break
            except OSError:time.sleep(300)
    df=hypotheses()
    status=pd.read_csv(OUT/'status.csv')
    lines=['# Проверки на реальных данных','',
           'Каждая строка охватывает 16 повторов. Меньшее значение лучше. Отрицательная разность '
           'означает преимущество первого метода по медиане парных разностей. В / Р / П — число '
           'выигрышей, равенств и проигрышей первого метода. При сравнении разных условий сначала '
           'указаны данные для первого столбца. Повторные разбиения одних записей зависимы.','',
           '## Полнота','']
    for k,g in status.groupby('study'):
        lines.append(f'- {k} — {g.ready.sum()} из {g.expected.sum()} контрольных точек')
    lines+=['','## Восстановление на максимальном бюджете','',
            'Ошибка нормирована на стандартное отклонение скрытых значений. Для сравнения во всех '
            'задачах показаны одни и те же варианты TT. Выбор лучшего из 23 вариантов по тесту '
            'завысил бы ожидаемое качество переноса.','']
    large=(df.n>=8192)&(df.metric=='NRMSE')
    lines+=md(df,large&df.case.isin(c.TASKS)&df.left.isin(['tt-nosm','tucker'])&df.right.isin(['gp','trees']))
    lines+=['## Точность при 64 наблюдениях','','Тот же набор методов на минимальном бюджете.','']
    lines+=md(df,(df.n==64)&(df.metric=='NRMSE')&df.case.isin(c.TASKS)&df.left.isin(['tt-nosm','tucker'])&df.right.isin(['gp','trees']))
    lines+=['## Помогают ли больший ранг и более долгое обучение?','',
            'r3-long и r6-long — 320 шагов, tt-nosm и r6 — 80 шагов. Сглаживание отключено.','']
    lines+=md(df,large&df.left.isin(['r3-long','r6','r6-long']))
    lines+=['## Порядок ядер, доступные признаки и перенос','']
    lines+=md(df,large&df.case.str.contains(' vs ')&df.left.isin(['tt','tt-nosm','tucker','gp','trees']))
    lines+=['## Компрессор на новых ячейках','',
            'Группа 2 содержит только новые комбинации индексов. Группы 0 и 1 соответствуют '
            'смене COMP и контрольным моментам.','']
    lines+=md(df,large&df.case.str.startswith('metro-shift ['))
    lines+=['## Исходные и дискретизированные входы','',
            'Здесь исходные показания после масштабирования сравниваются с индексами интервалов.','']
    lines+=md(df,large&df.left.isin(['gp-raw','trees-raw']))
    lines+=['## Вклад дисперсии в поиск','',
            'Критерий — регрет после 128 измерений. Сравниваем выбор по среднему плюс стандартное '
            'отклонение и по одному среднему при той же модели.','']
    lines+=md(df,(df.metric=='regret')&(df.n==128)&df.right.str.endswith('-greedy'))
    lines+=['## Насколько быстро улучшается решение?','',
            'Средний регрет по 24 раундам после общего старта отличает ранние находки от поздних.','']
    lines+=md(df,(df.metric=='mean_regret')&df.right.str.endswith('-greedy'))
    lines+=['## Сравнение поиска с внешними методами','']
    lines+=md(df,(df.metric=='regret')&(df.n==128)&~df.right.str.endswith('-greedy'))
    lines+=['[Все парные проверки](paired_checks.csv) · [Сводка восстановления](recovery.csv) · '
            '[Готовность](status.csv)','']
    (OUT/'findings.md').write_text('\n'.join(lines),encoding='utf-8')
    print(len(df),'paired checks',flush=True)


if __name__=='__main__':main()

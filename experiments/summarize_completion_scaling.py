"""Report only full paired panels. Missing hypotheses count towards the Holm family."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from run_completion_scaling import (BASE, GPS, NAMES, REAL_SEEDS, BUDGETS, OUT,
                                    path_for, read_json, write_json, np, signature, extend, old)
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = ('SW-NIR', 'Flow Injection', 'Amino Acid', 'Carphone', 'Indian Pines')
METHODS = (*BASE, *GPS)
LEGEND = ('TT', 'TT со сплайнами', 'TT без штрафа', 'Главные эффекты',
          'GP с обновлением', 'GP с фиксацией', 'GP FITC')


def paired_plot(output, pairs):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.3), layout='constrained')
    for ax, name, label in zip(axes.flat, NAMES, LABELS):
        pp = [r for r in pairs if r['dataset'] == name]
        x = [r['budget'] for r in pp]
        ax.axhline(1, color='#354758', lw=1.2, ls='--')
        ax.axvspan(4096, 16384, color='#798995', alpha=.09)
        ax.fill_between(x, [r['low'] for r in pp], [r['high'] for r in pp],
                        color='#168481', alpha=.16, lw=0)
        ax.plot(x, [r['ratio'] for r in pp], color='#046d69', lw=2)
        for r in pp:
            ax.scatter(r['budget'], r['ratio'], s=28, ec='#046d69', zorder=3,
                       fc='#046d69' if r['holm'] < .05 else 'white')
        ax.set_xscale('log', base=2)
        ax.set_yscale('log', base=2)
        ax.set_xticks([32, 128, 512, 2048, 8192, 16384],
                      ['32', '128', '512', '2048', '8192', '16384'], fontsize=8)
        lo, hi = ax.get_ylim()
        ticks = [t for t in (.25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 6, 8, 10)
                 if lo < t < hi]
        if len(ticks) > 7:
            ticks = [t for t in ticks if t not in (.75, 1.25, 1.5, 3, 6)]
        ax.set_yticks(ticks, [f'{t:g}'.replace('.', ',') for t in ticks])
        ax.minorticks_off()
        ax.set_title(label, loc='left', fontweight='bold', color='#203748')
        ax.grid(alpha=.22)
        ax.spines[['right','top']].set_visible(False)
    ax = axes.flat[-1]
    ax.axis('off')
    ax.text(.02, .92, 'Ниже 1 — точнее TT\nВыше 1 — точнее GP', va='top',
            color='#046d69', fontsize=15, fontweight='bold')
    ax.text(.02, .62, 'Геометрическое среднее по 16 маскам.\nПолоса показывает 95% интервал.\nЗакрашенная точка означает p < 0,05\nпосле поправки Холма.\n\nПосле 4096 ядро GP оцениваем\nпо блокам. Для прогноза используем\nвсе наблюдения.', va='top', linespacing=1.45)
    fig.suptitle('Отношение ошибок сглаженного TT и GP с обновлением ядра',
                 color='#203748', fontweight='bold', fontsize=16)
    fig.supxlabel('Число наблюдений', fontsize=11)
    fig.savefig(output/'comparison.png', dpi=150)
    plt.close(fig)


def control(output, files):
    entries = []
    for name in NAMES:
        paths = [path_for(name, seed, 'gp-long') for seed in REAL_SEEDS[:4]]
        if not all(path.exists() for path in paths):
            continue
        files.extend(paths)
        for n in ('4096', '8192', '16384'):
            checks = [read_json(path) for path in paths]
            if not all(n in r['checkpoints'] for r in checks):
                continue
            errors = {}
            for m in ['tt', 'gp-update', 'gp-long']:
                rows = [read_json(path_for(name, seed, m)) for seed in REAL_SEEDS[:4]]
                assert [r['mask'] for r in rows] == [r['mask'] for r in checks]
                errors[m] = np.array([r['checkpoints'][n]['relative'] for r in rows])
            entries.append(dict(dataset=name, budget=n,
                **{m: float(np.median(v)) for m, v in errors.items()},
                tt_wins=int(sum(errors['tt'] < errors['gp-long'])),
                converged_4096=sum(r['checkpoints']['4096']['status'] == 0 for r in checks)))
    if entries:
        with (output/'control.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=entries[0].keys())
            writer.writeheader()
            writer.writerows(entries)


def report_md(output, pairs, stats, stable, missing, limits):
    n = max(k for k in BUDGETS if sum(r['budget'] == k for r in pairs) == len(NAMES))
    medians = {(r['dataset'], r['method']): r for r in stats if r['budget'] == n}
    lines = ['# Восстановление при росте числа измерений', '',
             f'Последний общий бюджет для всех пяти тензоров и 16 масок — **{n}** измерений. '
             'Для каждого разбиения у методов совпадают наблюдения и 1024 контрольных значения.', '',
             '| Тензор | Ошибка TT | Ошибка GP | TT / GP, 95% интервал | Победы TT | p Холма | Время TT / GP, с |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, label in zip(NAMES, LABELS):
        t, g = (medians[name, m] for m in ['tt', 'gp-update'])
        r = next(v for v in pairs if v['budget'] == n and v['dataset'] == name)
        lines.append(f"| {label} | {t['relative']:.5f} | {g['relative']:.5f} | "
                     f"{r['ratio']:.3f} [{r['low']:.3f}–{r['high']:.3f}] | {r['wins']}/16 | "
                     f"{r['holm']:.4f} | {t['fit_cpu']:.2f} / {g['fit_cpu']:.2f} |".replace('.', ','))
    lines += ['', 'Ошибки и накопленное процессорное время обучения приведены как медианы. '
              'Отношение вычислено отдельно для каждой пары, затем усреднено геометрически. '
              'Значение ниже единицы означает меньшую ошибку TT. Для 50 двусторонних знаковых тестов '
              'применена поправка Холма. Интервалы поточечные. Разбиения характеризуют разброс '
              'на этих тензорах, а перенос на новые данные требует отдельной проверки.', '']
    if missing:
        lines += ['Серия ещё идёт. В таблицу входят только бюджеты с полными парами. '
                  'Момент устойчивого преимущества определяем после завершения всей серии.', '']
    else:
        starts = [f'{label} с {stable[name]}' for name, label in zip(NAMES, LABELS) if stable[name]]
        lines += ['Устойчивое преимущество TT по заранее заданному критерию отмечено для '
                  + ', '.join(starts) + ' измерений.' if starts else 'Критерий устойчивого преимущества не выполнен.', '']
    lines += [f'При обновлении ядра GP лимит восьми итераций достигнут в {limits[0]} из {limits[1]} '
              'завершённых обновлений. После 4096 наблюдений параметры оцениваем по блокам. '
              'Для прогноза основной GP использует все наблюдения. Время зависит от реализации и режима обновления.', '',
              '![Отношение ошибок](comparison.png)', '',
              '[Все семь методов](errors.png) · [Медианы](medians.csv) · [Парные сравнения](paired.csv) · '
              '[Постановка и команды](../../docs/completion_scaling.md)']
    if (output/'control.csv').exists():
        lines += ['', '[Дополнительная проверка GP](control.csv) охватывает первые четыре маски каждого '
                  'представленного набора. Это отдельное сравнение с более долгой настройкой на 4096.']
    if (output/'runs.zip').exists():
        lines += ['', '[Архив результатов](runs.zip)']
    (output/'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def summarize(output, final):
    output.mkdir(exist_ok=True, parents=True)
    stats, pairs, missing, files = [], [], [], []
    limits = [0, 0]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for idx, (name, label) in enumerate(zip(NAMES, LABELS)):
        ax = axes.flat[idx]
        rows = {}
        for seed in REAL_SEEDS:
            hashes = set()
            for method in METHODS:
                path = path_for(name, seed, method)
                files.append(path)
                row = read_json(path)
                assert (row['name'], row['seed'], row['method']) == (name, seed, method)
                hashes.add(row['mask'])
                rows[seed, method] = row['checkpoints']
                if method == 'gp-update':
                    for v in row['checkpoints'].values():
                        if 'status' in v:
                            limits[0] += int(v['iterations'] == 8)
                            limits[1] += 1
            ref = old(name, seed, 'tt')
            assert hashes == {signature(extend(ref), ref['test'])}
        for n in BUDGETS:
            errors = {}
            for m in METHODS:
                records = [rows[s, m][str(n)] for s in REAL_SEEDS if str(n) in rows[s, m]]
                if len(records) != len(REAL_SEEDS):
                    missing.append([name, n, m, len(records)])
                    continue
                errors[m] = np.array([a['relative'] for a in records])
                assert np.all(np.isfinite(errors[m])) and np.all(errors[m] > 0)
                medians = {k: float(np.median([a[k] for a in records])) for k in
                           ('relative', 'fit_cpu', 'fit_wall', 'predict_wall', 'peak')}
                stats.append(dict(dataset=name, method=m, budget=n, **medians))
            if 'gp-update' not in errors or 'tt' not in errors:
                continue
            log = np.log(errors['tt']/errors['gp-update'])
            wins, losses = int(sum(log < 0)), int(sum(log > 0))
            rng = np.random.default_rng([42, idx, n])
            ci = np.exp(np.percentile(rng.choice(log, (10000, len(log))).mean(1), [2.5, 97.5]))
            pairs.append(dict(dataset=name, budget=n, wins=wins, losses=losses,
                              ratio=float(np.exp(log.mean())), low=float(ci[0]), high=float(ci[1]),
                              p=binomtest(wins, wins+losses).pvalue if wins+losses else 1.))
        for i, method in enumerate(METHODS):
            points = [r for r in stats if r['dataset']==name and r['method']==method]
            ax.plot([r['budget'] for r in points], [r['relative'] for r in points],
                    '.-' if i in (0, 4) else '.--', label=LEGEND[i], lw=2.2 if i in (0,4) else 1.2)
        ax.set(xscale='log', yscale='log', title=label, xlabel='Число наблюдений',
               ylabel='Медианная относительная ошибка')
        ax.set_xticks(BUDGETS[::2]+(16384,), [str(i) for i in BUDGETS[::2]+(16384,)], fontsize=8)
        ax.axvspan(4096, 16384, color='0.5', alpha=.09)
        ax.grid(True, which='both', alpha=.22)
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc='center left', frameon=False)
    fig.suptitle('Восстановление по 16 общим маскам. В серой зоне GP обновляет ядро по блокам')
    fig.savefig(output/'errors.png', dpi=155)
    plt.close(fig)
    bound = 0.
    for i, r in enumerate(sorted(pairs, key=lambda a: a['p'])):
        bound = max(bound, min(1., (len(NAMES)*len(BUDGETS)-i)*r['p']))
        r['holm'] = bound
    paired_plot(output, pairs)
    control(output, files)
    stable = {}
    for name in NAMES:
        streak = []
        for n in reversed(BUDGETS):
            if not any(r['dataset']==name and r['budget']==n and r['high']<1 and r['holm']<.05
                       for r in pairs):
                break
            streak.append(n)
        stable[name] = streak[-1] if len(streak)>=2 else None
    write_json(output/'summary.json', dict(missing=missing, sustained_from=stable, paired=pairs))
    for file, data in [('medians.csv', stats), ('paired.csv', pairs)]:
        with (output/file).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    if final:
        if missing:
            raise RuntimeError(f'Cannot mark incomplete panels as final: {missing}')
        with ZipFile(output/'runs.zip', 'w', compression=ZIP_DEFLATED) as z:
            for path in files + sorted((OUT/'kernels').glob('*.json')):
                z.write(path, path.relative_to(OUT))
    report_md(output, pairs, stats, stable, missing, limits)
    print(len(stats), 'full panels;', len(pairs), 'paired TT/GP comparisons;', len(missing), 'incomplete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT/'report')
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    summarize(args.output, args.final)

"""Rebuild tables and curves from the archived current discrete-TT experiments."""

import csv
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'results'
OUTPUT = ROOT / 'comparison_audit'
DATASETS = {
    'flow': 'Flow Injection', 'amino': 'Amino Acid', 'swnir-spectra': 'SW-NIR',
    'carphone': 'Carphone', 'indian-pines': 'Indian Pines',
    'qubo-0': 'QUBO-0', 'nas101': 'NAS-Bench-101',
}
TRANSFER_METHODS = {
    'tt': 'Сглаженный TT', 'tt-no-penalty': 'TT без штрафа', 'tt-mean': 'TT, только среднее',
    'sptt': 'SPTT', 'linked': 'Связанный SPTT', 'basis': 'Базисный TT',
    'gp': 'GP', 'cp': 'CP', 'tucker': 'Tucker', 'effects': 'Главные эффекты',
}
BO_METHODS = {
    'vi+additive+post0.15+decouple:ei': 'TT-EI', 'sptt:ei': 'SPTT-EI',
    'turbo': 'TuRBO', 'bt-logei': 'LogEI', 'gp-hamming:ts': 'Hamming-GP-TS',
    'protes': 'PROTES', 'random': 'Random',
}
SMOOTH_TT = 'vi+additive+post0.15+sm1+decouple'


def load(name):
    return json.loads((ROOT / name).read_bytes())


def zip_runs(path, directory):
    with zipfile.ZipFile(ROOT / path) as archive:
        for name in archive.namelist():
            if name.startswith(directory + '/') and name.endswith('.json') and name.rsplit('/', 1)[-1] != 'manifest.json':
                yield json.loads(archive.read(name))


def common_bo():
    runs = list(zip_runs('basis_penalty/runs.zip', 'basis_penalty_bo'))
    runs.extend(zip_runs('bo_sptt_matched/runs.zip', 'same_starts'))
    output = {}
    for problem in ('qubo-0', 'nas101'):
        selected = [run for run in runs if run['problem'] == problem]
        curves = {}
        for seed in range(450, 456):
            by_method = {run['method']: run for run in selected if run['seed'] == seed}
            if set(by_method) != BO_METHODS.keys():
                raise ValueError(f'Unexpected methods in {problem}/{seed}: {list(by_method)}')
            reference = by_method['random']
            for method, run in by_method.items():
                if (run['n_init'] != 12 or len(run['y']) != 32
                        or run['history'][:12] != reference['history'][:12]
                        or run['y'][:12] != reference['y'][:12]
                        or run['minimum'] != reference['minimum']):
                    raise ValueError(f'Nonmatching BO run: {problem}/{seed}/{method}')
                regret = np.maximum(0, np.minimum.accumulate(run['y'])[11:] - run['minimum'])
                curves.setdefault(method, []).append(regret)
        output[problem] = {method: np.array(values) for method, values in curves.items()}
    return output


def fmt(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.5g}'
    return str(value)


def markdown_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(map(fmt, row)) + ' |' for row in rows)
    return '\n'.join(lines)


def plot_transfer(real):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, grid = plt.subplots(2, 3, figsize=(13.2, 7.3), sharex=True, sharey=True, layout='constrained')
    methods = ('tt', 'tt-no-penalty', 'sptt', 'linked', 'gp', 'basis', 'effects')
    markers = ('o', '+', 's', 'v', 'd', '^', 'x')
    colors = ('#00695c', '#9c3015', '#686d79', '#9e5e85', '#224a9e', '#e08619', '#817300')
    for ax, (dataset, results) in zip(grid.flat, real.items()):
        for method, marker, color in zip(methods, markers, colors):
            items = results[method]
            budgets = sorted(items, key=int)
            q1, median, q3 = np.array([items[b]['relative'] for b in budgets]).T
            x = [int(b) for b in budgets]
            ax.plot(x, median, marker=marker, markersize=4, color=color, label=TRANSFER_METHODS[method])
            if method in ('tt', 'gp'):
                ax.fill_between(x, q1, q3, color=color, alpha=.12, linewidth=0)
        ax.axvline(128, color='#909599', lw=1, ls=':')
        ax.set_title(DATASETS[dataset])
        ax.set(xscale='log', yscale='log', xticks=(32, 128, 320, 1000),
               xticklabels=('32', '128', '320', '1000'))
        ax.grid(axis='y', alpha=.18)
    last = grid.flat[-1]
    last.set_axis_off()
    handles, labels = grid.flat[0].get_legend_handles_labels()
    last.legend(handles, labels, frameon=False, loc='center')
    fig.suptitle('Восстановление на общих масках · 16 разбиений на тензор', fontsize=15)
    fig.supxlabel('Раскрытые значения')
    fig.supylabel('Медианная относительная ошибка')
    fig.savefig(OUTPUT / 'completion_curves.png', dpi=150)
    plt.close(fig)


def plot_bo(bo):
    fig, grid = plt.subplots(1, 2, figsize=(11, 4.7), layout='constrained')
    colors = ('#00695c', '#686d79', '#a82522', '#224a9e', '#817300', '#9e5e85', '#d08020')
    styles = ('-', '--', '-.', '-', '--', '-.', ':')
    x = np.arange(12, 33)
    for ax, (problem, results) in zip(grid, bo.items()):
        for (method, label), color, style in zip(BO_METHODS.items(), colors, styles):
            q1, median, q3 = np.quantile(results[method], (.25, .5, .75), axis=0)
            ax.step(x, median, where='post', label=label, color=color, linestyle=style,
                    lw=2 if method.startswith('vi+') else 1.4)
            if method.startswith('vi+'):
                ax.fill_between(x, q1, q3, step='post', color=color, alpha=.13, linewidth=0)
        ax.set(title=DATASETS[problem], xticks=(12, 16, 20, 24, 28, 32), ylim=(0, None))
        ax.grid(axis='y', alpha=.22)
    fig.suptitle('Поиск экстремума · семь методов на шести общих стартах', fontsize=14)
    fig.supylabel('Медианный простой регрет')
    fig.supxlabel('Запросы цели, включая старт из 12')
    grid[-1].legend(frameon=False, loc='upper right', fontsize=9)
    fig.savefig(OUTPUT / 'bo_curves.png', dpi=150)
    plt.close(fig)


def plot_active():
    suites = load('active_tensor_completion/completion_summary.json')['suites']
    first = (
        (SMOOTH_TT, 'space-var', 'TT · дисперсия × расстояние'),
        (SMOOTH_TT, 'random', 'TT · случайно'),
        ('gp-mixed', 'integrated', 'GP · снижение дисперсии'),
        ('sptt', 'variance', 'SPTT · максимум дисперсии'),
    )
    sw = [
        {'method': r['model'], 'policy': r['policy'], 'budget': int(b), 'relative': v['relative']}
        for r in load('swnir_transfer/summary.json')['tables']['main']
        for b, v in r['checkpoints'].items()
    ]
    cohorts = (
        ('Flow Injection · 16', suites['flow_locked']['rows'] + suites['flow_mixed_gp']['rows'], first),
        ('Amino Acid · 12', suites['amino_transfer']['rows'] + suites['amino_mixed_gp']['rows'], first),
        ('SW-NIR · 16', sw, (*first[:2], ('gp-mixed', 'space-var', 'GP · дисперсия × расстояние'),
                           ('sptt', 'space-var', 'SPTT · дисперсия × расстояние'))),
    )
    fig, grid = plt.subplots(1, 3, figsize=(13, 4.65), sharey=True, layout='constrained')
    styles = ('-o', '--o', '-d', ':s')
    colors = ('#00695c', '#287d80', '#224a9e', '#686d79')
    for ax, (title, rows, series) in zip(grid, cohorts):
        for (method, policy, label), style, color in zip(series, styles, colors):
            curve = sorted((r['budget'], r['relative']) for r in rows
                           if (r['method'], r['policy']) == (method, policy))
            if len(curve) != 4:
                raise ValueError(f'Unexpected active curve: {title}/{method}/{policy}')
            x, y = zip(*curve)
            ax.plot(x, y, style, color=color, markersize=4, label=label)
        ax.set(title=title, xticks=(64, 128, 224, 320))
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, -.11), fontsize=8)
    fig.suptitle('Активное дополнение · общие старты, разные траектории', fontsize=14)
    fig.supxlabel('Раскрытые значения, включая старт из 64')
    fig.supylabel('Медианная относительная ошибка')
    fig.savefig(OUTPUT / 'active_curves.png', dpi=150)
    plt.close(fig)


def write_core_tables(transfer, bo):
    text = [
        '# Числа для общих масок и стартов',
        'В таблицах медианы. Меньшее значение лучше. Условия и остальные когорты '
        'перечислены в [указателе](README.md). Группы и бюджеты сохраняют исходную постановку.',
        '## Фиксированное дополнение',
        'Относительная ошибка на идентичных наблюдениях. 16 масок на реальный набор и 4 '
        'проверочных экземпляра на семейство синтетики. TTC-TV приведён отдельной парной таблицей. '
        'GP переоценивает параметры ядра до 320, затем условный прогноз пересчитывается с зафиксированным ядром.',
    ]
    for group, budgets in (('real', (128, 320, 1000)), ('synthetic', (128, 320))):
        for budget in budgets:
            text.append(f'### {"Реальные тензоры" if group == "real" else "Синтетика"} · {budget} наблюдений')
            rows = [
                (DATASETS.get(dataset, dataset), *(results[m][str(budget)]['relative'][1] for m in TRANSFER_METHODS))
                for dataset, results in transfer[group].items()
            ]
            text.append(markdown_table(('Набор', *TRANSFER_METHODS.values()), rows))
    text.extend((
        '### TTC-TV · общие завершённые маски',
        'Сравнение на подмножестве тех же масок. Медиана TT и TTC-TV рассчитана на завершённых парах. '
        'В графе тайм-аутов учитываются все прерванные вызовы.',
    ))
    rows = [
        (DATASETS.get(dataset, dataset), budget, record['n_success'], len(record['timeouts']),
         record['tt_median_matched'], (record['ttc_quartiles'] or [None] * 3)[1])
        for group in ('ttc_real', 'ttc_synthetic') for dataset, budgets in transfer[group].items()
        for budget, record in budgets.items()
    ]
    text.append(markdown_table(('Набор', 'Бюджет', 'Завершено', 'Тайм-ауты', 'TT', 'TTC-TV'), rows))
    text.append('## Поиск экстремума · 32 запроса, 12 общих стартовых точек')
    text.append(markdown_table(
        ('Метод', 'QUBO-0', 'NAS-Bench-101'),
        ((label, *(float(np.median(bo[p][method][:, -1])) for p in bo))
         for method, label in BO_METHODS.items()),
    ))
    text.append('На каждом наборе шесть общих стартов. У SPTT есть [отдельное подтверждение на 24 новых стартах]'
                '(../bo_sptt_matched/README.md). [График по шагам](bo_curves.png).')
    text.append('## Поиск гиперпараметров · один TT, разные способы поиска')
    text.append('Медианный итоговый test log loss после 48 оценок, 12 парных разбиений на набор. '
                'GP и другие суррогаты в этих двух опытах не запускались.')
    hpo = load('tt_real_quality/summary.json')['hpo']
    text.append(markdown_table(
        ('Способ поиска', 'Digits', 'Wine'),
        ((method, *(hpo[p]['policies'][method]['primary_error'] for p in ('digits', 'wine')))
         for method in hpo['digits']['policies']),
    ))
    text.append('## Исторический BO · все сохранённые методы')
    text.append('Когорты имеют собственные старты. Для компактности здесь последний сохранённый бюджет '
                'каждого метода. Все промежуточные точки и время доступны в [CSV](checkpoints.csv).')
    for suite, records in load('active_tensor_completion/bo_summary.json')['suites'].items():
        last = {}
        for r in sorted(records, key=lambda x: x['budget']):
            last[r['problem'], r['method']] = r
        text.extend((f'### {suite}', markdown_table(
            ('Набор', 'Метод', 'Запросы', 'Повторы', 'Регрет'),
            ((p, method, r['budget'], r['n'], r['median_regret']) for (p, method), r in sorted(last.items())),
        )))
    (OUTPUT / 'tables.md').write_text('\n\n'.join(text) + '\n', encoding='utf-8')


def checkpoint_rows(transfer, bo):
    for group in ('real', 'synthetic'):
        for dataset, methods in transfer[group].items():
            for method, checkpoints in methods.items():
                for budget, r in checkpoints.items():
                    yield ('completion_transfer', group, dataset, method, '', budget, 16 if group == 'real' else 4,
                           'relative_error', r['relative'][1], r['fit_cpu'][1], 'fit_cpu')
    for group in ('ttc_real', 'ttc_synthetic'):
        for dataset, checkpoints in transfer[group].items():
            for budget, r in checkpoints.items():
                values = (r['ttc_quartiles'] or [None] * 3, r['wall_quartiles'] or [None] * 3)
                yield ('completion_transfer', group, dataset, 'TTC-TV', '', budget, r['n_success'],
                       'relative_error', values[0][1], values[1][1], 'fit_wall')
                yield ('completion_transfer', group, dataset, 'TT (matched)', '', budget, r['n_success'],
                       'relative_error', r['tt_median_matched'], None, '')
    with zipfile.ZipFile(ROOT / 'active_tensor_completion/runs.zip') as archive:
        datasets = {
            n.removeprefix('active_tt_').split('/')[0]: json.loads(archive.read(n))['dataset']
            for n in archive.namelist() if n.startswith('active_tt_') and n.endswith('/manifest.json')
        }
    for suite, group in load('active_tensor_completion/completion_summary.json')['suites'].items():
        for r in group['rows']:
            yield ('active_tensor_completion', suite, datasets[suite], r['method'], r['policy'], r['budget'], r['n'],
                   'relative_error', r['relative'], r['median_seconds_total'], 'total_wall')
    for suite, records in load('active_tensor_completion/bo_summary.json')['suites'].items():
        for r in records:
            yield ('active_tensor_completion', f'bo/{suite}', r['problem'], r['method'], '', r['budget'], r['n'],
                   'simple_regret', r['median_regret'], r['median_seconds'], 'median_seconds')
    swnir = load('swnir_transfer/summary.json')
    for scope, tables in (('spectra', swnir['tables']), ('raw_pilot', swnir['raw_array_pilot']['tables'])):
        for suite, rows in tables.items():
            for r in rows:
                for budget, data in r['checkpoints'].items():
                    yield ('swnir_transfer', f'{scope}/{suite}', 'swnir-spectra' if scope == 'spectra' else 'swnir',
                           r['model'], r['policy'], budget, r['n'], 'relative_error', data['relative'],
                           data['median_seconds'], 'median_seconds')
    for dataset, results in bo.items():
        for method, curves in results.items():
            for budget, point in enumerate(np.median(curves, axis=0), start=12):
                yield ('matched_bo', 'six_shared_starts', dataset, method, '', budget, len(curves),
                       'simple_regret', point, None, '')
    for cohort, records in load('bo_sptt_matched/summary.json').items():
        for r in records:
            for method in ('tt', 'sptt'):
                yield ('bo_sptt_matched', cohort, r['problem'], method, 'ei', 32, r['n'],
                       'simple_regret', r[method], None, '')
    followup = load('completion_followup/summary.json')
    for cohort, group in followup.items():
        if isinstance(group, dict) and 'table' in group:
            scope, dataset = cohort.split('_', 1)
            for method, r in group['table'].items():
                yield ('completion_followup', scope, dataset, method, '', 320, r['n'],
                       'relative_error', r['relative'], r['seconds'], 'median_seconds')
        if cohort in ('stream_b1', 'stream_b8', 'stream_b32'):
            for method, r in group.items():
                yield ('completion_followup', cohort, 'swnir-spectra', method, '', 320, 4,
                       'relative_error', r['relative'], r['fit_seconds'], 'fit_wall')
        if cohort in ('ttc_flow', 'ttc_swnir', 'ttc_amino'):
            for method, r in group.items():
                if method.startswith('lambda='):
                    yield ('completion_followup', 'TTC-TV', cohort.split('_', 1)[1], method, '', 320,
                           r['versus_tt']['n'], 'relative_error', r['median'], r['seconds'], 'median_seconds')
    basis = load('basis_penalty/summary.json')
    for dataset, group in basis['tensor'].items():
        for method, checkpoints in group['medians'].items():
            for budget, value in checkpoints.items():
                yield ('basis_penalty', 'common_masks', dataset, method, '', budget, 12,
                       'relative_error', value, None, '')
    for dataset, cohorts in basis['ttc'].items():
        for cohort, group in cohorts.items():
            methods = {'previous_ttc': 'TTC-TV original', 'ttc': 'TTC-TV changed', 'tt': 'TT', 'basis': 'Basis TT'}
            for key, method in methods.items():
                if key in group:
                    yield ('basis_penalty', f'TTC-TV/{cohort}', dataset, method, '', 320, len(group['seeds']),
                           'relative_error', np.median(group[key]), None, '')
    for cohort, datasets in load('tt_real_quality/summary.json').items():
        for dataset, group in datasets.items():
            for policy, r in group['policies'].items():
                yield ('tt_real_quality', cohort, dataset, 'TT', policy, 48 if cohort == 'hpo' else 320, group['n'],
                       'test_log_loss' if cohort == 'hpo' else 'relative_error',
                       r['primary_error'], r['cpu_seconds'], 'total_cpu')
    for task, metric in (('bo', 'simple_regret'), ('completion', 'relative_error')):
        summary = load(f'tt_acquisition_study/{task}.json')
        settings = summary['settings']
        for dataset, group in summary['summary'].items():
            for policy, r in group['policies'].items():
                yield ('tt_acquisition_study', task, dataset, 'TT', policy, settings['budget'], len(settings['seeds']),
                       metric, r['median_error'], r['total_cpu_seconds'], 'total_cpu')


def main():
    OUTPUT.mkdir(exist_ok=True)
    transfer = load('completion_transfer/summary.json')
    bo = common_bo()
    write_core_tables(transfer, bo)
    with (OUTPUT / 'checkpoints.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('archive', 'cohort', 'dataset', 'method', 'policy', 'budget', 'n',
                         'metric', 'median', 'seconds', 'seconds_type'))
        writer.writerows(checkpoint_rows(transfer, bo))
    plot_transfer(transfer['real'])
    plot_bo(bo)
    plot_active()


if __name__ == '__main__':
    main()

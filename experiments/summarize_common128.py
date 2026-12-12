"""Rebuild common-budget tables, paired checks and per-observation results."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from run_common_completion import ACTIVE, BUDGET, CPU_LIMIT, EVAL, POINTS, REAL, SPECTRA, START, TUNE
from run_completion_transfer import FAMILIES, write_json
from run_common_search import BO_CASES, HPO_DATASETS, COMMON_METHODS


FIXED = ('tt', 'tt-no-penalty', 'tt-mean', 'sptt', 'linked', 'basis', 'gp', 'cp', 'tucker',
         'effects', 'constant', 'ttc-tv')
TITLES = {
    'flow': 'Flow Injection', 'amino': 'Amino Acid', 'swnir-spectra': 'SW-NIR',
    'indian-pines': 'Indian Pines', 'nas101': 'NAS-Bench-101', 'alog': 'ALOG',
    'carphone': 'Carphone', 'wine': 'Wine', 'digits': 'Digits', 'pendulum': 'Pendulum',
    'additive': 'Аддитивная функция', 'interactions': 'Функция с взаимодействиями',
    'qubo-0': 'QUBO-0', 'qubo-1': 'QUBO-1', 'qubo-perm-0': 'QUBO-0, перестановка',
    'qubo-perm-1': 'QUBO-1, перестановка',
}
LABELS = {'tt': 'TT', 'tt-no-penalty': 'TT без штрафа', 'ttc-tv': 'TTC-TV', 'linked': 'Связанный SPTT',
          'sptt': 'SPTT', 'gp': 'GP', 'basis': 'Базисный TT', 'effects': 'Главные эффекты',
          'tt-random': 'TT случайный', 'tt-distance': 'TT расстояние',
          'bt-logei': 'LogEI', 'bt-lognei': 'qLogNEI', 'gp-hamming-ts': 'GP Хэмминг TS',
          'gp-ard-ei': 'GP ARD EI', 'hebo-adam': 'HEBO эволюционный', 'hebo-grid': 'HEBO MACE по сетке',
          'saasbo': 'SAASBO', 'tt-ei': 'TT-EI', 'tt-window64': 'TT, окно 64',
          'post': 'POST', 'bass': 'BASS-Tucker',
          'tt-ucb': 'TT-cross UCB', 'sptt-ei': 'SPTT-EI', 'random': 'Случайный',
          'turbo': 'TuRBO', 'pool-ucb': 'UCB, 128 кандидатов', 'tt-mean': 'TT, среднее',
          'random-prefix-ucb': 'UCB, префиксы', 'gp-integrated': 'GP, интегральный',
          'sptt-variance': 'SPTT, дисперсия', 'cmaes': 'CMA-ES', 'protes': 'PROTES'}
N = len(EVAL)


def expected():
    for dataset in (*FAMILIES, *REAL):
        yield 'fixed', dataset, FIXED
        yield 'active', dataset, tuple(ACTIVE)
        if dataset in (*SPECTRA, 'carphone', 'indian-pines'):
            yield 'block', dataset, FIXED
        if dataset in SPECTRA:
            yield 'series', dataset, FIXED
            yield 'calibration', dataset, ('tt', 'gp', 'sptt')
        if dataset in REAL:
            yield 'replay', dataset, ('tt', 'gp', 'sptt')
    for batch in (1, 8, 32):
        yield f'stream-{batch}', 'swnir-spectra', ('tt', 'tt-window64', 'sptt', 'post', 'bass')
    for dataset in BO_CASES:
        yield 'bo', dataset, COMMON_METHODS
    for dataset in HPO_DATASETS:
        yield 'hpo', dataset, COMMON_METHODS


def load_runs(source):
    results = defaultdict(dict)
    reference = {}
    fixed_indices = {}
    shared_targets = {}
    selections = json.loads((source/'completion-frozen.json').read_bytes())['selected']
    selections['ttc-tv'] = json.loads((source/'ttc-frozen.json').read_bytes())['selected']
    selections['tt-window64'] = selections['tt']
    selections.update(post=['post', 3], bass=['bass', 3])
    locked_search = {}
    for path in (source/'search-frozen').glob('*.json'):
        lock = json.loads(path.read_bytes())
        plan = (source/'search-tuning-plans'/path.name).read_bytes()
        if hashlib.sha256(plan).hexdigest() != lock['tuning_sha256'] or json.loads(plan)['seeds'] != list(TUNE):
            raise ValueError(f'Invalid synthetic selection manifest {path}')
        locked_search[path.stem] = lock['parameter']
    for folder in ('completion', 'evaluate-search'):
        for path in (source/folder).glob('*.json'):
            row = json.loads(path.read_bytes())
            mode = row.get('mode', 'hpo' if row['dataset'] in HPO_DATASETS else 'bo')
            name, method, seed = row['dataset'], row['method'], row['seed']
            if seed not in EVAL:
                raise ValueError(f'Unexpected seed {path}')
            key = (mode, name, method)
            if seed in results[key]:
                raise ValueError(f'Duplicate {key}/{seed}')
            if 'initial' in row:
                panel = (row['initial'], row.get('test_sha256'), row.get('split'))
                if reference.setdefault((mode, name, seed), panel) != panel:
                    raise ValueError(f'Different start or test in {path}')
            history = row.get('history', [])
            if len(history) > BUDGET or len(set(history)) != len(history):
                raise ValueError(f'Invalid queries in {path}')
            if row['status'] == 'ok' and history[:32] != row['initial']:
                raise ValueError(f'History differs from the start in {path}')
            if row['status'] == 'ok':
                if len(history) + row.get('calibration_count', 0) != BUDGET or len(row['initial']) != START:
                    raise ValueError(f'Wrong observation budget in {path}')
                if mode in ('bo', 'hpo'):
                    if locked_search[method] != row['parameter'] or len(row['values']) != BUDGET:
                        raise ValueError(f'Inconsistent search settings in {path}')
                    if mode == 'hpo':
                        split = row['split']
                        indices = split['train'] + split['validation'] + split['test']
                        if len(set(indices)) != len(indices) or len(indices) != {'wine': 178, 'digits': 1797}[name]:
                            raise ValueError(f'Invalid train/validation/test split in {path}')
                    known = shared_targets.setdefault((name, seed), {})
                    for idx, value in zip(history, row['values']):
                        if abs(known.setdefault(idx, value) - value) > 1e-10:
                            raise ValueError(f'Inconsistent objective in {path} at {idx}')
                    best = np.minimum.accumulate(row['values'])[START-1:]
                    if mode == 'bo':
                        best = np.maximum(0., best - row['optimum'])
                    recorded = [row['curve'][str(i)]['error'] for i in range(START, BUDGET+1)]
                    if not np.allclose(best, recorded, atol=1e-12, rtol=0.):
                        raise ValueError(f'Incorrect best-so-far curve in {path}')
                else:
                    model = ACTIVE[method][0] if mode == 'active' else method
                    if selections[model] != row['arm']:
                        raise ValueError(f'Unfrozen completion arm in {path}')
                    if mode not in ('active', 'calibration'):
                        group = 'fixed' if mode.startswith('stream-') else mode
                        key_mask = (group, name, seed)
                        if fixed_indices.setdefault(key_mask, history) != history:
                            raise ValueError(f'Mismatched observation mask in {path}')
                if cost_at(checkpoints(row)['128']) > CPU_LIMIT:
                    raise ValueError(f'CPU limit exceeded in {path}')
            results[key][seed] = row
    for name in REAL:
        for seed, row in results['replay', name, 'tt'].items():
            if row['status'] == 'ok' and row['history'] != results['active', name, 'tt'][seed]['history']:
                raise ValueError(f'Invalid TT replay in {name}/{seed}')
    return results


def checkpoints(row):
    return row.get('checkpoints', row.get('curve', {}))


def endpoint(row, mode):
    if row['status'] != 'ok':
        return None
    if mode == 'hpo':
        return row.get('test_error')
    return checkpoints(row).get(str(BUDGET), {}).get('error')


def pairs(results):
    checks = []
    rng = np.random.default_rng(1282000)
    for mode, name, methods in expected():
        if mode not in ('fixed', 'active', 'bo', 'hpo'):
            continue
        first, competitors = {
            'fixed': ('tt', ('gp', 'sptt', 'tt-no-penalty')),
            'active': ('tt', ('gp', 'sptt')),
            'bo': ('tt-ei', ('sptt-ei', 'bt-logei')),
            'hpo': ('tt-ucb', ('bt-logei', 'random')),
        }[mode]
        a = results[mode, name, first]
        for second in competitors:
            b = results[mode, name, second]
            diff = []
            for seed in sorted(a.keys() & b.keys()):
                left, right = endpoint(a[seed], mode), endpoint(b[seed], mode)
                if left is not None and right is not None:
                    diff.append(left - right)
            row = dict(mode=mode, dataset=name, method=first, comparator=second, n=len(diff))
            if diff:
                d = np.asarray(diff)
                wins, losses = int((d < -1e-12).sum()), int((d > 1e-12).sum())
                draws = d[rng.integers(len(d), size=(10000, len(d)))]
                row.update(difference=float(np.median(d)),
                           ci95=np.quantile(np.median(draws, axis=1), [.025, .975]).tolist(),
                           wins=wins, losses=losses, ties=len(d) - wins - losses,
                           p=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.)
            checks.append(row)
    for mode in ('fixed', 'active', 'bo', 'hpo'):
        family = sorted((r for r in checks if r['mode'] == mode), key=lambda r: r.get('p', 1.))
        prior = 0.
        for remaining, r in zip(range(len(family), 0, -1), family):
            prior = max(prior, min(1., remaining * r.get('p', 1.)))
            if 'p' in r:
                r['p_holm'] = prior
    return checks


def fmt(value):
    return '—' if value is None else f'{value:.5g}' if isinstance(value, float) else str(value)


def table(headers, rows):
    return '\n'.join('|' + '|'.join(' ' + fmt(x) + ' ' for x in row) + '|'
                     for row in (headers, ('---',) * len(headers), *rows))


def cost_at(checkpoint):
    return checkpoint.get('search_cpu', checkpoint.get('fit_cpu', 0.) + checkpoint.get('select_cpu', 0.))


def collect(results):
    summary, curves = [], []
    equal_times = (1, 5, 15, 60, 300, 1800)
    for mode, name, methods in expected():
        for method in methods:
            runs = results[mode, name, method]
            final = [(endpoint(row, mode), row) for row in runs.values()]
            values = [value for value, row in final if value is not None]
            completed = len(values)
            optima = sum(v <= 1e-12 for v in values) if mode == 'bo' else None
            oracle = [r['oracle_cpu'] for v, r in final if v is not None and 'oracle_cpu' in r]
            q = np.quantile(values, (.25, .5, .75)).tolist() if values else [None] * 3
            cost = [cost_at(checkpoints(row)[str(BUDGET)]) for value, row in final if value is not None]
            actual = [len(row.get('history', [])) + row.get('calibration_count', 0) for row in runs.values()]
            fractions = [BUDGET / (27686 if name == 'alog' else int(np.prod(r['shape'])))
                         for v, r in final if v is not None and 'shape' in r]
            status = Counter(row['status'] for row in runs.values() if row['status'] != 'ok')
            if len(runs) < N:
                status['pending'] = N - len(runs)
            summary.append(dict(mode=mode, dataset=name, method=method, n=completed,
                                q1=q[0], median=q[1], q3=q[2], optima=optima, n_started=len(runs),
                                minimum_queries=min(actual, default=None),
                                median_queries=float(np.median(actual)) if actual else None,
                                median_grid_fraction=float(np.median(fractions)) if fractions else None,
                                oracle_cpu=float(np.median(oracle)) if oracle else None,
                                cpu=float(np.median(cost)) if cost else None, status=dict(status)))
            points = range(32, 129) if mode in ('bo', 'hpo') else POINTS
            for step in points:
                found = [checkpoints(row)[str(step)]['error'] for row in runs.values()
                         if str(step) in checkpoints(row)]
                if found:
                    q1, median, q3 = np.quantile(found, (.25, .5, .75))
                    curves.append(dict(mode=mode, dataset=name, method=method, axis='queries', step=step,
                                       n=len(found), q1=q1, median=median, q3=q3))
            for seconds in equal_times:
                outcomes = []
                for row in runs.values():
                    candidates = [
                        float(c['error']) for _, c in sorted(checkpoints(row).items(), key=lambda item: int(item[0]))
                        if cost_at(c) + c.get('oracle_cpu', 0.) <= seconds
                    ]
                    if candidates:
                        outcomes.append(min(candidates) if mode in ('hpo', 'bo') else candidates[-1])
                if outcomes:
                    q1, median, q3 = np.quantile(outcomes, (.25, .5, .75))
                    curves.append(dict(mode=mode, dataset=name, method=method, axis='cpu', step=seconds,
                                       n=len(outcomes), q1=q1, median=median, q3=q3))
    return summary, curves


def plot(out, group, panels, curves, methods, title, y_label, axis='queries'):
    panel_curves = defaultdict(list)
    for row in curves:
        if row['axis'] == axis:
            panel_curves[row['mode'], row['dataset'], row['method']].append(row)
    if not any(panel_curves[mode, dataset, method] for mode, dataset in panels for method in methods):
        return None
    cols = 2 if len(panels) == 4 else min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, grid = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.3 * rows + 1.15), squeeze=False, layout='constrained')
    colors = ('#00695c', '#224a9e', '#696d79', '#9d4929', '#876eb4', '#929016', '#007781', '#a04786')
    handles = {}
    for panel, ax in zip(panels, grid.flat):
        mode, dataset = panel
        for i, method in enumerate(methods):
            values = panel_curves[mode, dataset, method]
            if not values:
                continue
            x = [r['step'] for r in values]
            y = [r['median'] for r in values]
            color = colors[i % len(colors)]
            styles = ('-', '--', ':')
            discrete = axis == 'queries' and mode in ('bo', 'hpo')
            line, = ax.plot(x, y, color=color, linestyle=styles[(i // len(colors)) % len(styles)],
                            label=LABELS.get(method, method), lw=1.5,
                            drawstyle='steps-post' if discrete else 'default',
                            marker=None if discrete else 'o', markersize=3)
            if i == 0:
                ax.fill_between(x, [r['q1'] for r in values], [r['q3'] for r in values], color=color, alpha=.12,
                                step='post' if discrete else None)
            handles[line.get_label()] = line
        name = f'Пакет из {mode.split("-")[1]}' if mode.startswith('stream-') else TITLES.get(dataset, dataset)
        ax.set_title(name, fontsize=10)
        if axis == 'queries':
            ax.set(xticks=POINTS)
        else:
            ax.set(xscale='log')
        ax.grid(axis='y', alpha=.2)
    for ax in list(grid.flat)[len(panels):]:
        ax.set_axis_off()
    fig.suptitle(title, fontsize=14)
    for ax in grid.flat:
        if ax.axison:
            ax.set_xlabel('Число запросов' if axis == 'queries' else 'Накопленное CPU-время, с', fontsize=9)
    fig.supylabel(y_label)
    fig.legend(handles.values(), handles.keys(), loc='outside lower center', ncols=min(2 * cols, len(handles)), fontsize=8,
               frameon=False)
    destination = out/f'{group}.png'
    fig.savefig(destination, dpi=145)
    plt.close(fig)
    return destination.name


def paired_plot(out, comparisons):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4), layout='constrained')
    for ax, mode, title in zip(axes, ('fixed', 'active'), ('Заданные измерения', 'Активный выбор')):
        ax.axvline(0, color='#7b8086', lw=1, ls='--')
        ax.set_title(title, fontsize=11)
        ax.grid(axis='y', alpha=.15)
        for i, dataset in enumerate(REAL):
            entry = next(r for r in comparisons if r['mode'] == mode and r['dataset'] == dataset
                         and r['comparator'] == 'gp')
            if not entry['n']:
                continue
            color = '#00695c' if entry['difference'] < 0 else '#224a9e'
            ax.plot(entry['ci95'], [i, i], color=color, lw=2)
            ax.plot(entry['difference'], i, 'o', color=color, markersize=6,
                    markerfacecolor=color if entry['p_holm'] < .05 else 'white')
    axes[0].set_yticks(range(len(REAL)), [TITLES[name] for name in REAL])
    axes[0].set_ylim(len(REAL)-.5, -.5)
    fig.suptitle('Ошибка TT минус ошибка GP при 128 наблюдениях', fontsize=13)
    fig.supxlabel('Медиана парных разностей и 95% ДИ   ·   Левее нуля точнее TT, правее — GP', fontsize=10)
    fig.savefig(out/'paired_gp.png', dpi=160)
    plt.close(fig)


def csv_output(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report(out, summary, comparisons, graphics, supplements):
    total = sum(r['n_started'] for r in summary)
    expected_count = len(summary) * N
    lines = [
        '# Общая серия при 128 запросах',
        f'Заполнено **{total} из {expected_count}** позиций протокола. '
        f'**{sum(r["n"] for r in summary)}** имеют итоговую метрику. '
        'В таблицах указаны медианы и число завершённых повторов из 20. Меньшее значение ошибки или регрета лучше.',
        'Общий старт из 32 наблюдений входит в бюджет. Настройка проходила на синтетике с сидами 1900–1905. '
        'Проверка использует сиды 2000–2019. [Протокол](../../../docs/comparison_protocol.md) · '
        '[Реализации и запуск](../../../docs/common128_reproduction.md)',
        'Восстановление оценивается по относительной ошибке, BO — по простому регрету, HPO — по test log loss. '
        'Кривые HPO используют validation log loss. Все пары проверены на совпадение стартовых индексов '
        'и тестового разбиения. Медианы по методам описательные, парные оценки используют пересечение завершённых сидов.',
        '[Кривые по шагам и CPU в CSV](curves.csv) · [Медианы, квартильные интервалы и статусы](endpoints.csv) · '
        '[Парные сравнения](paired.md) · [Интервалы прогноза](calibration.csv) · '
        '[Поиск максимума на фиксированном TT](snapshots.csv) · [Траектории и манифесты](runs.zip)',
        '[Обновления и память на SW-NIR](stream.csv) · [Тестовая ошибка выбранной архитектуры NAS-Bench-101](nas_test.csv)',
        'У HEBO с Adam критерий MACE оптимизируется на доступных кандидатах сетки. '
        'TTC-TV требует двух упорядоченных осей, поэтому для ALOG отмечено 20 неприменимых позиций. '
        'В опыте с калибровкой 96 точек идут на обучение и 32 на построение интервала.',
    ]
    if (out/'findings.md').exists():
        lines.insert(1, '[Основные результаты и ограничения](findings.md)')
    index = {(r['mode'], r['dataset'], r['method']): r for r in summary}

    def pair_value(mode, name, method):
        row = index[mode, name, method]
        value = row['median']
        return f'{fmt(value)} ({row["n"]}/{N})' if value is not None else f'— ({row["n"]}/{N})'

    lines += ['## Основные сравнения по восстановлению',
        'Для активного сравнения у всех трёх моделей одно правило выбора по дисперсии и расстоянию. '
        'Полные таблицы включают отдельные стратегии GP и SPTT и контроль на одной траектории.', table(
        ('Набор', 'Выбор точек', 'TT', 'GP', 'SPTT'),
        [(TITLES.get(name, name), 'Заранее задан' if mode == 'fixed' else 'Активный',
          *(pair_value(mode, name, method) for method in ('tt', 'gp', 'sptt')))
         for name in REAL for mode in ('fixed', 'active')],
    )]
    lines += ['![Разность ошибок TT и GP](paired_gp.png)',
              'Закрашенные точки соответствуют p < 0,05 после поправки Холма для теста знаков. '
              'Отрезки показывают нескорректированные 95%-е интервалы для медианы парных разностей.']
    lines += ['## Основные сравнения по оптимизации',
        'В BO столбец TT соответствует TT-EI, на Digits и Wine — TT-cross UCB. '
        'При нулевой медиане регрета см. число попаданий в оптимум в подробной таблице.', table(
        ('Набор', 'TT', 'SPTT-EI', 'LogEI', 'Случайный'),
        [(TITLES.get(name, name), pair_value(mode, name, 'tt-ei' if mode == 'bo' else 'tt-ucb'),
          *(pair_value(mode, name, method) for method in ('sptt-ei', 'bt-logei', 'random')))
         for mode, names in (('bo', BO_CASES), ('hpo', tuple(HPO_DATASETS))) for name in names],
    )]
    lines += ['### Как часто удавалось найти оптимум за 128 запросов',
              'В ячейках указано число повторов с регретом не выше 10⁻¹². Это описательное сравнение полных алгоритмов. '
              'Ранги вариантов TT выбраны отдельно на синтетике. Изолированная проверка поиска максимума UCB '
              'на одной модели приведена в [таблице снимков](snapshots.csv).',
              table(('Набор', 'TT-cross UCB', 'UCB по пулу', 'UCB по префиксам', 'TT по среднему', 'TT-EI', 'LogEI'),
                    [(TITLES.get(name, name), *(f'{index["bo", name, m]["optima"]}/{index["bo", name, m]["n"]}'
                      for m in ('tt-ucb', 'pool-ucb', 'random-prefix-ucb', 'tt-mean', 'tt-ei', 'bt-logei')))
                     for name in BO_CASES])]
    lines.extend(['## Изменение качества по шагам и времени',
                  'Линии показывают медианы, заливка — межквартильный диапазон первого метода в легенде. '
                  'По оси CPU учтена подгонка, поиск и стоимость запроса, включая валидационное обучение в HPO. '
                  'Стоимость подгонки и поиска в подробных таблицах приведена отдельно от стоимости запросов.'])
    for name in graphics:
        if name:
            lines.append(f'![{name}]({name})')
    if supplements:
        lines += ['### Дополнительные графики по группам методов']
        lines.append('\n'.join(f'- [{title}]({name})' for title, name in supplements if name))
    names = {
        'fixed': 'Фиксированные наблюдения', 'active': 'Активное дополнение',
        'block': 'Скрытый блок', 'series': 'Отложенная серия', 'calibration': 'Калибровка',
        'replay': 'Восстановление на траектории, выбранной TT',
        'bo': 'Поиск экстремума', 'hpo': 'Поиск гиперпараметров',
    }
    for mode in ('fixed', 'active', 'replay', 'block', 'series', 'calibration', 'stream-1', 'stream-8', 'stream-32', 'bo', 'hpo'):
        lines += [f'## {names.get(mode, mode)}', table(
            ('Набор', 'Метод', 'Медиана', 'Q1', 'Q3', 'Найден оптимум', 'Запуски с итогом',
             'Запросы мин. / мед.', 'CPU, с', 'Статусы остальных'),
            [(r['dataset'], r['method'], r['median'], r['q1'], r['q3'], r['optima'], f'{r["n"]}/{N}',
              f'{fmt(r["minimum_queries"])} / {fmt(r["median_queries"])}', r['cpu'],
              ', '.join(f'{k} {v}' for k, v in sorted(r['status'].items())) or '—')
             for r in summary if r['mode'] == mode])]
    (out/'README.md').write_text('\n\n'.join(lines)+'\n', encoding='utf-8')
    csv_output(out/'endpoints.csv', summary)
    if comparisons:
        write_json(out/'paired.json', comparisons)
        text = ['# Первичные парные сравнения при 128 запросах',
                'Разность равна ошибке или регрету первого метода минус значение второго в том же повторе. '
                'Отрицательная разность соответствует выигрышу первого метода. Приведены медиана разностей, '
                '95%-й интервал парного бутстрепа по 10 000 выборкам и двусторонний тест знаков. '
                'Ничьи с допуском 10⁻¹² исключены из теста. Поправка Холма применена по всем '
                'первичным парам и наборам внутри каждой постановки. Интервалы приведены без поправки. '
                '[Машиночитаемые результаты](paired.json) · [Общий отчёт](README.md)']
        for mode in ('fixed', 'active', 'bo', 'hpo'):
            text += [f'## {names[mode]}', table(
                ('Набор', 'Метод', 'Контроль', 'Пар', 'Разность', '95% ДИ', 'Победы / поражения / ничьи', 'p Холма'),
                [(r['dataset'], r['method'], r['comparator'], r['n'], r['difference'],
                  ' … '.join(map(fmt, r['ci95'])), f'{r["wins"]} / {r["losses"]} / {r["ties"]}', r['p_holm'])
                 for r in comparisons if r['mode'] == mode and r['n']])]
        (out/'paired.md').write_text('\n\n'.join(text)+'\n', encoding='utf-8')


def other_outputs(source, output, results):
    streams, nas = [], []
    for (mode, dataset, method), runs in results.items():
        rows = [r for r in runs.values() if r['status'] == 'ok']
        if not rows:
            continue
        if mode.startswith('stream-'):
            batch = int(mode.split('-')[1])
            updates = (BUDGET - START) // batch
            elapsed = [(checkpoints(r)['128']['fit_cpu'] - checkpoints(r)['32']['fit_cpu']) / updates for r in rows]
            streams.append(dict(batch=batch, method=method, n=len(rows), updates=updates,
                                median_mean_update_cpu_ms=1000 * np.median(elapsed),
                                median_worker_peak_mib=np.median([r['rss'] for r in rows]) / 2**20))
        if mode == 'bo' and dataset == 'nas101':
            q1, median, q3 = np.quantile([r['test_error'] for r in rows], [.25, .5, .75])
            nas.append(dict(method=method, n=len(rows), q1=q1, median=median, q3=q3))
    if streams:
        csv_output(output/'stream.csv', sorted(streams, key=lambda x: (x['batch'], x['method'])))
    if nas:
        csv_output(output/'nas_test.csv', sorted(nas, key=lambda x: x['method']))
    calibration = []
    for (mode, dataset, method), runs in results.items():
        if mode != 'calibration':
            continue
        values = [checkpoints(r)['128']['calibration'] for r in runs.values() if r['status'] == 'ok']
        if values:
            calibration.append(dict(dataset=dataset, method=method, repeats=len(values),
                                    **{k: np.median([v[k] for v in values]) for k in values[0]}))
    if calibration:
        csv_output(output/'calibration.csv', calibration)
    buckets = defaultdict(list)
    for path in (source/'snapshots').glob('*.json'):
        row = json.loads(path.read_bytes())
        if row['status'] == 'ok':
            for method, result in row['results'].items():
                buckets[row['dataset'], row['level'], row['entries'], method].append(result)
    snapshot = [
        dict(dataset=dataset, level=level, entries=entries, method=method, n=len(rows),
             hits_at_1e_10=sum(r['gap'] <= 1e-10 for r in rows),
             cpu_seconds=np.median([r['cpu'] for r in rows]),
             gap=np.median([r['gap'] for r in rows]), evaluations=np.median([r['calls'] for r in rows]))
        for (dataset, level, entries, method), rows in sorted(buckets.items())
    ]
    if snapshot:
        csv_output(output/'snapshots.csv', snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--archive', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = load_runs(args.source)
    summary, curves = collect(results)
    if curves:
        csv_output(args.output/'curves.csv', curves)
    graphics = []
    for group, mode, datasets, methods, title, label in (
        ('fixed', 'fixed', REAL, ('tt', 'gp', 'sptt', 'linked', 'basis', 'ttc-tv', 'effects'),
         'Восстановление по общим наблюдениям', 'Относительная ошибка'),
        ('fixed_synthetic', 'fixed', FAMILIES, ('tt', 'gp', 'sptt', 'linked', 'basis', 'ttc-tv', 'effects'),
         'Восстановление синтетических тензоров', 'Относительная ошибка'),
        ('active', 'active', REAL, tuple(ACTIVE), 'Активное восстановление', 'Относительная ошибка'),
        ('active_synthetic', 'active', FAMILIES, tuple(ACTIVE),
         'Активное восстановление синтетики', 'Относительная ошибка'),
        ('bo', 'bo', BO_CASES, ('tt-ei', 'sptt-ei', 'bt-logei', 'turbo', 'gp-hamming-ts', 'random', 'saasbo', 'hebo-grid'),
         'Поиск экстремума', 'Простой регрет'),
        ('hpo', 'hpo', tuple(HPO_DATASETS), ('tt-ucb', 'bt-logei', 'random', 'pool-ucb', 'tt-mean', 'turbo', 'saasbo', 'hebo-grid'),
         'Поиск гиперпараметров', 'Лучший validation log loss'),
    ):
        for index in range(0, len(datasets), 6):
            subset = [(mode, name) for name in datasets[index:index+6]]
            graphics.append(plot(args.output, f'{group}_{index//6+1}', subset, curves, methods, title, label))
    for mode, names, methods, title, label in (
        ('fixed', ('flow', 'amino', 'swnir-spectra', 'carphone', 'indian-pines'),
         ('tt', 'gp', 'sptt', 'ttc-tv'), 'Цена восстановления', 'Относительная ошибка'),
        ('bo', ('qubo-0', 'nas101', 'pendulum'), ('tt-ei', 'sptt-ei', 'bt-logei', 'turbo', 'random'),
         'Цена поиска экстремума', 'Простой регрет'),
        ('hpo', tuple(HPO_DATASETS), ('tt-ucb', 'bt-logei', 'random', 'pool-ucb'),
         'Цена поиска гиперпараметров', 'Лучший validation log loss'),
    ):
        graphics.append(plot(args.output, f'{mode}_cpu', [(mode, n) for n in names], curves, methods, title, label,
                             axis='cpu'))
    streams = plot(args.output, 'stream', [(f'stream-{b}', 'swnir-spectra') for b in (1, 8, 32)],
                   curves, ('tt', 'tt-window64', 'sptt', 'post', 'bass'),
                   'Потоковое восстановление SW-NIR', 'Относительная ошибка')
    supplements = [('Потоковое восстановление SW-NIR', streams)]
    search_panels = (
        ('gp', ('tt-ei', 'gp-ard-ei', 'gp-additive-ei', 'gp-hamming-ei', 'gp-hamming-ts', 'gp-matern-ts',
                'bt-logei', 'bt-lognei', 'saasbo'), 'Гауссовские процессы'),
        ('global', ('tt-ei', 'random', 'sobol', 'protes', 'anneal', 'cmaes', 'turbo', 'hebo-grid'),
         'Другие оптимизаторы'),
        ('tt_policies', ('tt-ei', 'tt-ucb', 'pool-ucb', 'random-prefix-ucb', 'tt-mean', 'sptt-ei'),
         'Выбор точек с TT'),
    )
    for mode, names, metric in (('bo', BO_CASES, 'Простой регрет'),
                                ('hpo', tuple(HPO_DATASETS), 'Лучший validation log loss')):
        for key, methods, title in search_panels:
            for i in range(0, len(names), 5):
                group = [(mode, n) for n in names[i:i+5]]
                chart = plot(args.output, f'{mode}_{key}_{i//5+1}', group, curves, methods, title, metric)
                supplements.append((f'{mode.upper()}. {title}, часть {i//5+1}', chart))
    for mode, names, methods, title in (
        ('fixed', (*REAL, *FAMILIES), ('tt', 'tt-no-penalty', 'tt-mean', 'basis', 'cp', 'tucker', 'effects', 'constant'),
         'Базисы и факторизации'),
        ('block', (*SPECTRA, 'carphone', 'indian-pines'), FIXED, 'Скрытый блок'),
        ('series', SPECTRA, FIXED, 'Отложенная серия'),
        ('replay', REAL, ('tt', 'gp', 'sptt'), 'Восстановление на одних активных траекториях'),
    ):
        for i in range(0, len(names), 5):
            group = [(mode, n) for n in names[i:i+5]]
            chart = plot(args.output, f'{mode}_extra_{i//5+1}', group, curves, methods, title, 'Относительная ошибка')
            supplements.append((f'{title}, часть {i//5+1}', chart))
    comparisons = pairs(results)
    paired_plot(args.output, comparisons)
    report(args.output, summary, comparisons, graphics, supplements)
    other_outputs(args.source, args.output, results)
    if args.archive:
        with ZipFile(args.output/'runs.zip', 'w', compression=ZIP_DEFLATED, compresslevel=5) as archive:
            for path in sorted(args.source.rglob('*.json')):
                archive.write(path, path.relative_to(args.source).as_posix())


if __name__ == '__main__':
    main()

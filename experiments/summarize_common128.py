"""Rebuild common-budget tables, paired checks and per-observation results."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from run_common_completion import ACTIVE, BUDGET, EVAL, POINTS, REAL, SPECTRA
from run_completion_transfer import FAMILIES, write_json
from run_common_search import BO_CASES, HPO_DATASETS, METHODS


FIXED = ('tt', 'tt-no-penalty', 'tt-mean', 'sptt', 'linked', 'basis', 'gp', 'cp', 'tucker',
         'effects', 'constant', 'ttc-tv')
TITLES = {
    'flow': 'Flow Injection', 'amino': 'Amino Acid', 'swnir-spectra': 'SW-NIR',
    'indian-pines': 'Indian Pines', 'nas101': 'NAS-Bench-101',
}
LABELS = {'tt': 'TT', 'tt-no-penalty': 'TT без штрафа', 'ttc-tv': 'TTC-TV', 'linked': 'Связанный SPTT',
          'sptt': 'SPTT', 'gp': 'GP', 'basis': 'Базисный TT', 'effects': 'Главные эффекты',
          'tt-random': 'TT случайный', 'tt-distance': 'TT расстояние',
          'bt-logei': 'LogEI', 'bt-lognei': 'qLogNEI', 'gp-hamming-ts': 'GP Хэмминг TS',
          'gp-ard-ei': 'GP ARD EI', 'hebo-adam': 'HEBO эволюционный', 'hebo-grid': 'HEBO MACE по сетке',
          'saasbo': 'SAASBO', 'tt-ei': 'TT-EI',
          'tt-ucb': 'TT-cross UCB', 'sptt-ei': 'SPTT-EI', 'random': 'Случайный'}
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
        yield 'bo', dataset, tuple(METHODS)
    for dataset in HPO_DATASETS:
        yield 'hpo', dataset, tuple(METHODS)


def load_runs(source):
    results = defaultdict(dict)
    reference = {}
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
            results[key][seed] = row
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
            q = np.quantile(values, (.25, .5, .75)).tolist() if values else [None] * 3
            cost = [cost_at(checkpoints(row)[str(BUDGET)]) for value, row in final if value is not None]
            status = Counter(row['status'] for row in runs.values() if row['status'] != 'ok')
            if len(runs) < N:
                status['pending'] = N - len(runs)
            summary.append(dict(mode=mode, dataset=name, method=method, n=completed,
                                q1=q[0], median=q[1], q3=q[2], n_started=len(runs),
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
                        float(c['error']) for c in checkpoints(row).values()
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
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, grid = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.25 * rows + .7), squeeze=False, layout='constrained')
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
            line, = ax.plot(x, y, color=color, linestyle=styles[(i // len(colors)) % len(styles)],
                            label=LABELS.get(method, method), lw=1.5)
            if i == 0:
                ax.fill_between(x, [r['q1'] for r in values], [r['q3'] for r in values], color=color, alpha=.12)
            handles[line.get_label()] = line
        ax.set_title(TITLES.get(dataset, dataset), fontsize=10)
        if axis == 'queries':
            ax.set(xticks=POINTS)
        else:
            ax.set(xscale='log')
        ax.grid(axis='y', alpha=.2)
    for ax in list(grid.flat)[len(panels):]:
        ax.set_axis_off()
    fig.suptitle(title, fontsize=14)
    fig.supxlabel('Число запросов' if axis == 'queries' else 'Накопленное CPU-время, с')
    fig.supylabel(y_label)
    fig.legend(handles.values(), handles.keys(), loc='outside lower center', ncols=min(6, len(handles)), fontsize=8,
               frameon=False)
    destination = out/f'{group}.png'
    fig.savefig(destination, dpi=145)
    plt.close(fig)
    return destination.name


def csv_output(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report(out, summary, comparisons, graphics):
    total = sum(r['n_started'] for r in summary)
    expected_count = len(summary) * N
    lines = [
        '# Общая серия при 128 запросах',
        f'Зарегистрировано **{total} из {expected_count}** запусков. Среди зарегистрированных '
        f'**{sum(r["n"] for r in summary)}** имеют итоговую метрику. Остальные статусы видны в таблицах.',
        'Восстановление оценивается по относительной ошибке, BO — по простому регрету, HPO — по test log loss. '
        'Кривые HPO используют validation log loss. Все пары проверены на совпадение стартовых индексов '
        'и тестового разбиения. Медианы по методам описательные, парные оценки используют пересечение завершённых сидов.',
        '[Кривые по шагам и CPU в CSV](curves.csv) · [Медианы, квартильные интервалы и статусы](endpoints.csv) · '
        '[Парные интервалы и поправка Холма](paired.json)',
    ]
    for name in graphics:
        if name:
            lines.append(f'![{name}]({name})')
    names = {
        'fixed': 'Фиксированные наблюдения', 'active': 'Активное дополнение',
        'block': 'Скрытый блок', 'series': 'Отложенная серия', 'calibration': 'Калибровка',
        'replay': 'Восстановление на траектории, выбранной TT',
        'bo': 'Поиск экстремума', 'hpo': 'Поиск гиперпараметров',
    }
    for mode in ('fixed', 'active', 'replay', 'block', 'series', 'calibration', 'stream-1', 'stream-8', 'stream-32', 'bo', 'hpo'):
        lines += [f'## {names.get(mode, mode)}', table(
            ('Набор', 'Метод', 'Медиана', 'Q1', 'Q3', 'Запуски с итогом', 'CPU, с', 'Статусы остальных'),
            [(r['dataset'], r['method'], r['median'], r['q1'], r['q3'], f'{r["n"]}/{N}', r['cpu'],
              ', '.join(f'{k} {v}' for k, v in sorted(r['status'].items())) or '—')
             for r in summary if r['mode'] == mode])]
    (out/'README.md').write_text('\n\n'.join(lines)+'\n', encoding='utf-8')
    csv_output(out/'endpoints.csv', summary)
    if comparisons:
        write_json(out/'paired.json', comparisons)


def other_outputs(source, output, results):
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
    report(args.output, summary, pairs(results), graphics)
    other_outputs(args.source, args.output, results)
    if args.archive:
        with ZipFile(args.output/'runs.zip', 'w', compression=ZIP_DEFLATED, compresslevel=5) as archive:
            for path in sorted(args.source.rglob('*.json')):
                archive.write(path, path.relative_to(args.source).as_posix())


if __name__ == '__main__':
    main()

"""Separate search truncation from rechecking, and replay added rollout delays."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from run_pendulum_decisions import (
    BENCH_METHODS, RECHECK, STRUCTURE, TANGENT, atomic_json, np, paired, with_states,
)


def finalist_decomposition(folder):
    rows = {}
    for label, archive_path, stage, method, splits in (
        ('tt_structure', STRUCTURE, 'symmetry', 'tt', range(6100, 6130)),
        ('gp_structure', STRUCTURE, 'symmetry', 'gp', range(6100, 6130)),
        ('tt_tangent', TANGENT, 'pendulum', 'full', range(6400, 6424)),
    ):
        sets = {str(n): [] for n, _, _ in RECHECK}
        with ZipFile(archive_path) as ar:
            for i in splits:
                data = json.loads((folder / f'{i}.json').read_text())
                finalists = data['results']['gp' if method == 'gp' else 'tt']
                run = json.loads(ar.read(f'{stage}/{i}.json'))[method]
                X, y = np.array(run['X']), np.array(run['y'])
                problem = with_states(i, None, np.array(data['test_states']))
                budgets = [n for n, _, _ in RECHECK]
                picks = [int(y[:n].argmin()) for n in budgets]
                losses = problem.score(X[picks], test=True)
                for n, idx, loss in zip(budgets, picks, losses):
                    sets[str(n)].append(dict(split=i, truncated=float(loss), full=finalists['full']['test'],
                                             rechecked=finalists[str(n)]['test'],
                                             changed=idx != finalists[str(n)]['picked']))
        rows[label] = sets
    effects = {}
    for label, schedules in rows.items():
        effects[label] = {}
        for n, comps in schedules.items():
            effects[label][n] = dict(
                truncation=paired([c['truncated'] for c in comps], [c['full'] for c in comps]),
                rechecking=paired([c['rechecked'] for c in comps], [c['truncated'] for c in comps]),
                changed=sum(c['changed'] for c in comps),
            )
    return dict(rows=rows, effects=effects)


def time_delay(folder):
    comparisons = {}
    for delay in (.005, .020, .100):
        losses = {m: [] for m in BENCH_METHODS}
        counts = {m: [] for m in BENCH_METHODS}
        for i in range(6900, 6908):
            data = json.loads((folder / f'{i}.json').read_text())
            problem = with_states(i, None, np.array(data['test_states']))
            for m, r in data['results'].items():
                t = np.asarray(r['seconds'])
                # All configurations from one batch become available together.
                end_of_batch = np.searchsorted(t, t, side='right')
                t_plus = t + 6 * delay * end_of_batch
                n = int(np.count_nonzero(t_plus <= 5.))
                counts[m].append(n)
                if n:
                    k = int(np.argmin(r['y'][:n]))
                    losses[m].append(float(problem.score(np.asarray(r['X'])[k:k+1], test=True)[0]))
                else:
                    losses[m].append(None)
        comparisons[str(delay)] = dict(
            observed_counts=counts, test=losses,
            median_completed={m: float(np.median(c)) for m, c in counts.items()},
            versus_tt={m: paired(y, losses['tt']) for m, y in losses.items()},
        )
    return comparisons


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    finalists = finalist_decomposition(args.source / 'finalists')
    delay = time_delay(args.source / 'timing')
    atomic_json(args.destination / 'finalist_decomposition.json', finalists)
    atomic_json(args.destination / 'delay_replay.json', delay)
    print(json.dumps(dict(finalists=finalists['effects'],
                          delay={k: {m: v[m] for m in ('median_completed', 'versus_tt')}
                                 for k, v in delay.items()}), indent=2))

"""Post-hoc sensitivity of BBOB group summaries to the f5 regret floor."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('analysis', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    with (a.analysis/'per_run.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    comparisons = json.loads((a.analysis/'comparisons.json').read_text(encoding='utf-8'))
    floor_counts = {}
    for method in sorted({r['method'] for r in rows}):
        subset = [r for r in rows if r['method']==method and int(r['fid'])==5]
        floor_counts[method] = dict(floor_hits=sum(float(r['regret60']) <= 1e-12 for r in subset),
                                    runs=len(subset))
    diagnostics = []
    for r in comparisons:
        groups = r['group_means']
        diagnostics.append(dict(budget=r['budget'], comparison=r['comparison'],
                                median_group=statistics.median(groups),
                                mean_excluding_f5=statistics.mean(groups[:2]+groups[3:]),
                                f5_group=groups[2]))
    out = dict(kind='post_hoc_exploratory', floor=1e-12,
               f5_floor_hits_at_60=floor_counts, diagnostics=diagnostics)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(out, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()

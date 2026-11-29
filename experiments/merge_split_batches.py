"""Combine disjoint split batches only when their frozen study plans match."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('batches', nargs='+', type=Path)
    args = parser.parse_args()
    plans = [json.loads((batch / 'manifest.json').read_text(encoding='utf-8'))
             for batch in args.batches]
    ignored = {'splits', 'optimizer_seeds_by_split'}
    common = {k: v for k, v in plans[0].items() if k not in ignored}
    if any({k: v for k, v in p.items() if k not in ignored} != common for p in plans):
        raise ValueError('Batch manifests differ beyond their splits')
    splits = [s for p in plans for s in p['splits']]
    if len(splits) != len(set(splits)):
        raise ValueError('Overlapping split IDs')
    mapping = {k: v for p in plans for k, v in p['optimizer_seeds_by_split'].items()}
    seeds = [seed for group in mapping.values() for seed in group]
    if set(mapping) != {str(s) for s in splits} or len(seeds) != len(set(seeds)):
        raise ValueError('Invalid optimizer seeds')
    args.output.mkdir(parents=True, exist_ok=False)
    for batch, plan in zip(args.batches, plans):
        for problem in plan['problems']:
            for split in plan['splits']:
                shutil.copytree(batch / problem / str(split), args.output / problem / str(split))
    combined = dict(common, splits=splits, optimizer_seeds_by_split=mapping,
                    merged_from=[str(b.resolve()) for b in args.batches])
    (args.output / 'manifest.json').write_text(json.dumps(combined, indent=2) + '\n', encoding='utf-8')
    print(f'Combined {len(splits)} splits from {len(plans)} batches.')


if __name__ == '__main__':
    main()

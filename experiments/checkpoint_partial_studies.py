"""Archive only complete optimization units from running studies, without scoring."""
import argparse
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bbob', type=Path, required=True)
    parser.add_argument('--uci', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    counts = {}
    with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for label, root in (('bbob', args.bbob), ('uci', args.uci)):
            manifest_bytes = (root/'manifest.json').read_bytes()
            plan = json.loads(manifest_bytes)
            archive.writestr(label+'/manifest.json', manifest_bytes)
            count = 0
            for design in root.rglob('design.json'):
                folder = design.parent
                files = [design] + [folder/(method+'.json') for method in plan['methods']]
                try:
                    payload = [p.read_bytes() for p in files]
                    records = [json.loads(b) for b in payload]
                    if any(len(r['y']) != plan['budget'] for r in records[1:]):
                        continue
                except (OSError, ValueError, KeyError):
                    continue
                for path, content in zip(files, payload):
                    archive.writestr(label+'/'+path.relative_to(root).as_posix(), content)
                count += 1
            counts[label] = count
        archive.writestr('CHECKPOINT.json', json.dumps(dict(complete_optimization_units=counts,
            description='Partial in-progress runs; no held-out scores or statistical conclusions.'), indent=2)+'\n')
    print(json.dumps(counts))


if __name__ == '__main__':
    main()

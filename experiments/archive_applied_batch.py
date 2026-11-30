"""Archive completed batch JSON while removing machine-specific interpreter paths."""
import argparse
import json
import zipfile
from pathlib import Path


def anonymize_paths(value):
    if isinstance(value, dict):
        return {k: anonymize_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [anonymize_paths(v) for v in value]
    if isinstance(value, str) and len(value) >= 3 and value[1:3] == ":\\":
        lower = value.lower()
        for name in ("lasso_env", "hebo_env", "ttgp"):
            if name in lower:
                return name
        raise ValueError("Unexpected absolute path in batch output: " + value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.batch.rglob("*.json"))
    if args.output.exists():
        raise FileExistsError(args.output)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            data = json.loads(path.read_text(encoding="utf-8"))
            data = anonymize_paths(data)
            archive.writestr(path.relative_to(args.batch).as_posix(),
                             json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with zipfile.ZipFile(args.output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError("Corrupt archive entry: " + bad)
    print(f"Archived and verified {len(paths)} JSON files to {args.output}")


if __name__ == "__main__":
    main()

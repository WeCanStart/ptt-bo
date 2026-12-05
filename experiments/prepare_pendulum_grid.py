"""Evaluate the repository's Pendulum controller on a finite three-level grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pttbo.applied import PendulumControl


def evaluate(values):
    model = PendulumControl()
    validation = model(values)
    test = np.asarray([model.score_test(value) for value in values])
    return np.column_stack((values, validation, test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    grid = np.indices((3,) * 6).reshape(6, -1).T / 2
    blocks = np.array_split(grid, min(len(grid), args.workers * 4))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = np.concatenate(list(executor.map(evaluate, blocks)))
    np.savetxt(args.output, rows, delimiter=',')


if __name__ == '__main__':
    main()

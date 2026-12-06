"""Convert the released ALOG fold into a tensor with an explicit missing mask."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    shape = (200, 100, 200)
    rows = np.vstack([np.loadtxt(p, delimiter=',') for p in (args.train, args.test)])
    coordinates = rows[:, :3].astype(int) - 1
    index = np.ravel_multi_index(coordinates.T, shape)
    unique, groups, counts = np.unique(index, return_inverse=True, return_counts=True)
    averages = np.bincount(groups, weights=rows[:, 3]) / counts
    values = np.full(np.prod(shape), np.nan, dtype=np.float32)
    values[unique] = averages
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.save(args.output, values.reshape(shape))
    print(f'{len(unique)} observed coordinates, {len(index) - len(unique)} repeated rows')


if __name__ == '__main__':
    main()

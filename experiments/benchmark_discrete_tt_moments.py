"""Compare direct TT moment propagation with explicit Kronecker operators."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pttbo.torch_discrete import IndependentDiscreteTT


def kronecker_moments(model, x):
    mean = model.means[0].new_ones((len(x), 1))
    second = mean
    for axis, (mean_table, scale_table) in enumerate(zip(model.means, model.scales)):
        matrices = mean_table[x[:, axis]]
        variance = scale_table[x[:, axis]].square()
        _, rows, columns = matrices.shape
        operator = torch.einsum('bij,bkl->bikjl', matrices, matrices)
        operator = operator.reshape(len(x), rows ** 2, columns ** 2)
        i = torch.arange(rows, device=x.device) * (rows + 1)
        j = torch.arange(columns, device=x.device) * (columns + 1)
        operator[:, i[:, None], j[None, :]] += variance
        second = torch.bmm(second.unsqueeze(1), operator).squeeze(1)
        mean = torch.bmm(mean.unsqueeze(1), matrices).squeeze(1)
    return mean[:, 0], second[:, 0] - mean[:, 0].square()


def measure(model, x, repeats):
    def one(name, backward):
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(backward):
            start = perf_counter()
            if name == 'direct':
                mean, variance = model(x)
            else:
                mean, variance = kronecker_moments(model, x)
            if backward:
                (mean.square().mean() + variance.mean()).backward()
            return perf_counter() - start

    direct = model(x)
    kron = kronecker_moments(model, x)
    for a, b in zip(direct, kron):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-10)
    values = {}
    for backward in (False, True):
        one('direct', backward)
        one('kronecker', backward)
        direct, kron = zip(*[(one('direct', backward), one('kronecker', backward)) for _ in range(repeats)])
        values['forward_backward' if backward else 'forward'] = dict(
            direct_seconds=median(direct), kronecker_seconds=median(kron),
            time_ratio=median(kron) / median(direct))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=9)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(327666)
    rows = []
    for rank in (2, 4, 8, 12, 16):
        for batch in (32, 128, 512):
            if batch * rank ** 4 > 8_000_000:
                continue
            model = IndependentDiscreteTT((10,) * 5, rank, seed=7)
            x = torch.randint(0, 10, (batch, 5), generator=rng)
            result = measure(model, x, args.repeats)
            rows.append(dict(rank=rank, batch=batch, **result))
            print(f'rank {rank:2} batch {batch:3} ratio {result["forward_backward"]["time_ratio"]:.2f}')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()

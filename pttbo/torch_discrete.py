"""Discrete tensor train with independent random entries and exact moments."""
from collections.abc import Sequence
from math import sqrt

import torch
from torch import Tensor, nn


class IndependentDiscreteTT(nn.Module):
    """One direct matrix slice per coordinate value in each mode.

    The means and squared scales describe independent entries across all
    slices and cores. A scale is an unconstrained parameter, so a variance
    can reach zero. The intermediate vectors generally have non-diagonal
    covariance even with independent entries.
    """

    def __init__(
        self,
        mode_sizes: Sequence[int],
        rank: int,
        *,
        initial_std: float = 0.2,
        seed: int = 0,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        if not mode_sizes or rank < 1 or any(n < 1 for n in mode_sizes):
            raise ValueError('mode sizes and rank must be positive')
        if initial_std < 0:
            raise ValueError('initial_std must be nonnegative')
        self.n_cores = len(mode_sizes)
        bonds = [1] + [rank] * (self.n_cores - 1) + [1]
        generator = torch.Generator().manual_seed(seed)
        self.means = nn.ParameterList()
        self.scales = nn.ParameterList()
        for i, size in enumerate(mode_sizes):
            shape = (size, bonds[i], bonds[i + 1])
            divisor = sqrt(bonds[i + 1])
            mean = torch.randn(shape, dtype=dtype, generator=generator) / divisor
            std = torch.full(shape, initial_std / divisor, dtype=dtype)
            self.means.append(nn.Parameter(mean))
            self.scales.append(nn.Parameter(std))

    @torch.jit.export
    def prefix_moments(self, indices: Tensor, n_cores: int) -> tuple[Tensor, Tensor]:
        """Return batched mean vectors and covariance matrices for a prefix."""
        return self._prefix_moments(indices, n_cores, False)

    def _prefix_moments(self, indices: Tensor, n_cores: int,
                        scales_only: bool) -> tuple[Tensor, Tensor]:
        if indices.ndim != 2 or indices.dtype != torch.long:
            raise ValueError('indices must be a two-dimensional long tensor')
        if n_cores < 0 or n_cores > self.n_cores or indices.shape[1] < n_cores:
            raise ValueError('invalid prefix length')
        n = len(indices)
        mean = self.means[0].new_ones((n, 1))
        covariance = self.means[0].new_zeros((n, 1, 1))
        for i, (mean_table, scale_table) in enumerate(zip(self.means, self.scales)):
            if i < n_cores:
                # index_select rejects negative values as well as indices past the end.
                index = indices[:, i]
                A = mean_table.index_select(0, index)
                V = scale_table.index_select(0, index).square()
                cov_A = A.detach() if scales_only else A
                cov_mean = mean.detach() if scales_only else mean
                left_second_moment = covariance.diagonal(dim1=-2, dim2=-1) + cov_mean.square()
                extra_variance = torch.bmm(left_second_moment.unsqueeze(1), V).squeeze(1)
                covariance = cov_A.transpose(1, 2) @ covariance @ cov_A + torch.diag_embed(extra_variance)
                mean = torch.bmm(mean.unsqueeze(1), A).squeeze(1)
        return mean, covariance

    def forward(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        """Predict the mean and variance of each queried full tensor entry."""
        if indices.ndim != 2 or indices.shape[1] != self.n_cores:
            raise ValueError('one discrete index is required per core')
        mean, covariance = self.prefix_moments(indices, self.n_cores)
        return mean[:, 0], covariance[:, 0, 0]

    def cross_covariance(self, left: Tensor, right: Tensor) -> Tensor:
        """Covariance of every pair of predictions across two sets of inputs."""
        if left.ndim != 2 or right.ndim != 2:
            raise ValueError('indices must be matrices')
        if left.shape[1] != self.n_cores or right.shape[1] != self.n_cores:
            raise ValueError('one discrete index is required per core')

        left_mean = self.means[0].new_ones((len(left), 1))
        right_mean = self.means[0].new_ones((len(right), 1))
        covariance = self.means[0].new_zeros((len(left), len(right), 1, 1))
        for axis, (mean_table, scale_table) in enumerate(zip(self.means, self.scales)):
            left_a = mean_table.index_select(0, left[:, axis])
            right_a = mean_table.index_select(0, right[:, axis])
            left_variance = scale_table.index_select(0, left[:, axis]).square()
            shared_slice = left[:, axis, None] == right[None, :, axis]
            diagonal = covariance.diagonal(dim1=-2, dim2=-1)
            diagonal = diagonal + left_mean[:, None, :] * right_mean[None, :, :]
            extra = torch.einsum('abi,aij->abj', diagonal, left_variance)
            extra = extra * shared_slice.unsqueeze(-1)
            covariance = left_a[:, None].transpose(-1, -2) @ covariance @ right_a[None, :]
            covariance = covariance + torch.diag_embed(extra)
            left_mean = torch.bmm(left_mean.unsqueeze(1), left_a).squeeze(1)
            right_mean = torch.bmm(right_mean.unsqueeze(1), right_a).squeeze(1)
        return covariance[:, :, 0, 0]


def expected_squared_error(mean: Tensor, variance: Tensor, target: Tensor) -> Tensor:
    """Expected loss with a deterministic target and random prediction."""
    if mean.shape != variance.shape or mean.shape != target.shape or mean.numel() == 0:
        raise ValueError('mean, variance and target must have the same nonempty shape')
    return ((mean - target).square() + variance).mean()

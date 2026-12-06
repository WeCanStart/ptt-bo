"""Observed-entry CP and Tucker controls for tensor completion."""

import numpy as np
import torch


class GradientFactorization:
    """Sparse weighted least squares on observed entries (CP or Tucker)."""

    def __init__(self, shape, seed, config, kind, ordered=()):
        rng = torch.Generator().manual_seed(seed)
        rank = config.rank
        self.config = config
        self.shape = shape
        self.ordered = ordered
        self.factors = [torch.nn.Parameter(torch.randn(n, rank, generator=rng, dtype=torch.float64) / rank ** 0.5)
                        for n in shape]
        self.core = None
        parameters = list(self.factors)
        if kind == 'tucker':
            self.core = torch.nn.Parameter(torch.randn((rank,) * len(shape), generator=rng, dtype=torch.float64))
            parameters.append(self.core)
        self.optimizer = torch.optim.Adam(parameters, lr=config.lr)
        self.fitted = False

    @torch.no_grad()
    def initialize_additive(self, x, y):
        from pttbo.tensor_completion import main_effects

        weights = main_effects(x, y, self.shape, self.ordered, smooth=2., ridge=0.25)
        if self.core is None:
            order = len(self.factors)
            if self.config.rank < order:
                raise ValueError('additive CP initialization requires at least one component per mode')
            for axis, (factor, effect) in enumerate(zip(self.factors, weights)):
                factor.mul_(0.06)
                factor[:, :order] = 1.
                factor[:, axis] = torch.from_numpy(effect + y.mean() / order)
        else:
            if self.config.rank < 2:
                raise ValueError('additive Tucker initialization requires rank at least two')
            self.core.mul_(0.06)
            self.core[(0,) * len(self.factors)] = float(y.mean())
            for axis, (factor, effect) in enumerate(zip(self.factors, weights)):
                factor.mul_(0.06)
                factor[:, 0] = 1.
                factor[:, 1] = torch.from_numpy(effect)
                index = [0] * len(self.factors)
                index[axis] = 1
                self.core[tuple(index)] = 1.

    def forward(self, x):
        rows = [factor[x[:, i]] for i, factor in enumerate(self.factors)]
        if self.core is None:
            return torch.stack(rows).prod(0).sum(1)
        modes = 'abcdefgh'[:len(rows)]
        equation = modes + ',' + ','.join('n' + mode for mode in modes) + '->n'
        return torch.einsum(equation, self.core, *rows)

    def fit(self, x, y):
        if not self.fitted and self.config.initialization == 'additive':
            self.initialize_additive(x, y)
        x, y = torch.as_tensor(x, dtype=torch.long), torch.as_tensor(y, dtype=torch.float64)
        steps = self.config.update_steps if self.fitted else self.config.steps
        for _ in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            error = (self.forward(x) - y).square().mean()
            penalty = sum(factor.square().mean() for factor in self.factors)
            if self.core is not None:
                penalty = penalty + self.core.square().mean()
            loss = error + 0.01 * penalty
            if self.config.smoothness:
                loss = loss + self.config.smoothness * sum(
                    self.factors[i].diff(dim=0).square().mean() for i in self.ordered if self.shape[i] > 1)
            loss.backward()
            self.optimizer.step()
        self.fitted = True

    @torch.no_grad()
    def predict(self, x):
        mean = self.forward(torch.as_tensor(x, dtype=torch.long)).numpy()
        return mean, np.zeros(len(x))


class AlternatingFactorization:
    """Ridge-regularized CP/Tucker alternating least squares with a fixed mask."""

    def __init__(self, shape, seed, config, kind):
        self.config = config
        self.rank = config.rank
        self.shape = shape
        rng = np.random.default_rng(seed)
        self.factors = [rng.normal(size=(size, self.rank)) / self.rank ** 0.5 for size in shape]
        self.core = rng.normal(size=(self.rank,) * len(shape)) if kind == 'tucker' else None
        self.fitted = False

    def fit(self, x, y):
        steps = min(40, self.config.steps) if not self.fitted else min(15, self.config.update_steps)
        dims = 'abcdefgh'[:len(self.shape)]
        ridge = 0.1
        for _ in range(steps):
            for axis, factor in enumerate(self.factors):
                rows = [f[x[:, i]] for i, f in enumerate(self.factors) if i != axis]
                if self.core is None:
                    design = np.prod(rows, axis=0)
                else:
                    equation = dims + ',' + ','.join('n' + mode for i, mode in enumerate(dims) if i != axis)
                    design = np.einsum(equation + '->n' + dims[axis], self.core, *rows, optimize=True)
                gram = np.repeat((ridge * np.eye(self.rank))[None], len(factor), axis=0)
                targets = np.zeros_like(factor)
                np.add.at(gram, x[:, axis], design[:, :, None] * design[:, None, :])
                np.add.at(targets, x[:, axis], design * y[:, None])
                factor[:] = np.linalg.solve(gram, targets[..., None]).squeeze(-1)
            if self.core is not None:
                features = self.core_design(x)
                gram = features.T @ features + ridge * np.eye(self.core.size)
                self.core[:] = np.linalg.solve(gram, features.T @ y).reshape(self.core.shape)
        self.fitted = True

    def core_design(self, x):
        rows = [f[x[:, axis]] for axis, f in enumerate(self.factors)]
        design = rows[0]
        for row in rows[1:]:
            design = (design[:, :, None] * row[:, None, :]).reshape(len(x), -1)
        return design

    def predict(self, x):
        if self.core is None:
            rows = [f[x[:, i]] for i, f in enumerate(self.factors)]
            mean = np.prod(rows, axis=0).sum(1)
        else:
            mean = self.core_design(x) @ self.core.ravel()
        return mean, np.zeros(len(x))


def _update_embeddings(index, target, features, second, prior_mean, prior_covariance, precision):
    ids, group = np.unique(index, return_inverse=True)
    size = prior_mean.shape[1]
    gram = np.zeros((len(ids), size, size))
    rhs = np.zeros((len(ids), size))
    np.add.at(gram, group, second)
    np.add.at(rhs, group, features * target[:, None])
    prior = np.linalg.inv(prior_covariance[ids])
    covariance = np.linalg.inv(prior + precision * gram)
    expected = np.einsum('bij,bj->bi', prior, prior_mean[ids]) + precision * rhs
    return ids, np.einsum('bij,bj->bi', covariance, expected), covariance


class StreamingBayesianCP:
    """POST-style variational CP with a Gaussian for each embedding row."""

    def __init__(self, shape, seed, config):
        rng = np.random.default_rng(seed)
        self.config = config
        self.rank = config.rank
        self.means = [rng.uniform(size=(n, self.rank)) for n in shape]
        self.covariances = [np.repeat(np.eye(self.rank)[None], n, axis=0) for n in shape]
        self.seen = 0
        self.shape_parameter = self.rate = 1e-3

    @property
    def noise_variance(self):
        return self.rate / (self.shape_parameter - 1) if self.shape_parameter > 1 else np.inf

    def factor_moments(self, x, axes):
        for i in axes:
            mean = self.means[i][x[:, i]]
            yield mean, self.covariances[i][x[:, i]] + mean[:, :, None] * mean[:, None, :]

    def cp_moments(self, x, axes):
        mean = np.ones((len(x), self.rank))
        second = np.ones((len(x), self.rank, self.rank))
        for m, s in self.factor_moments(x, axes):
            mean *= m
            second *= s
        return mean, second

    def fit(self, x, y):
        self.fit_batch(x[self.seen:], y[self.seen:])

    def fit_batch(self, x, y):
        if not len(x):
            return
        sweeps = min(50, self.config.steps) if self.seen == 0 else min(12, self.config.update_steps)
        self.seen += len(x)
        prior_means = [z.copy() for z in self.means]
        prior_covariances = [z.copy() for z in self.covariances]
        old_shape, old_rate = self.shape_parameter, self.rate
        precision = old_shape / old_rate
        dims = list(range(len(self.means)))
        for _ in range(sweeps):
            change = 0.
            for axis in dims:
                features, second = self.cp_moments(x, [i for i in dims if i != axis])
                ids, mean, cov = _update_embeddings(x[:, axis], y, features, second,
                                                    prior_means[axis], prior_covariances[axis], precision)
                change += np.abs(mean - self.means[axis][ids]).sum()
                self.means[axis][ids], self.covariances[axis][ids] = mean, cov
                mean_pred, second_pred = self.cp_moments(x, dims)
                residual = y ** 2 - 2 * y * mean_pred.sum(1) + second_pred.sum((1, 2))
                self.shape_parameter = old_shape + len(x) / 2
                self.rate = old_rate + max(0., residual.sum()) / 2
                precision = self.shape_parameter / self.rate
            if change < 1e-3:
                break

    def predict(self, x):
        mean, second = self.cp_moments(x, range(len(self.means)))
        mean = mean.sum(1)
        return mean, np.maximum(second.sum((1, 2)) - mean ** 2, 0.)


class StreamingSparseTucker(StreamingBayesianCP):
    """Approximate NumPy adaptation of the BASS-Tucker streaming updates."""

    def __init__(self, shape, seed, config):
        super().__init__(shape, seed, config)
        self.core_shape = (self.rank,) * len(shape)
        size = self.rank ** len(shape)
        self.core_mean = np.random.default_rng(seed + 65537).uniform(size=size)
        self.core_covariance = np.eye(size)
        self.core_prior_mean = self.core_mean.copy()
        self.core_prior_variance = np.ones(size)
        self.batches = 0

    def product_moments(self, x, axes):
        mean = np.ones((len(x), 1))
        second = np.ones((len(x), 1, 1))
        for m, s in self.factor_moments(x, axes):
            mean = (mean[:, :, None] * m[:, None, :]).reshape(len(x), -1)
            second = np.einsum('bij,bkl->bikjl', second, s).reshape(len(x), mean.shape[1], mean.shape[1])
        return mean, second

    def fit_batch(self, x, y):
        if not len(x):
            return
        self.seen += len(x)
        self.batches += 1
        precision = self.shape_parameter / self.rate
        dims = list(range(len(self.means)))
        # A single sweep per arrival, as in the released ALOG experiment.
        for axis in dims:
            features, second = self.product_moments(x, [i for i in dims if i != axis])
            core = np.moveaxis(self.core_mean.reshape(self.core_shape), axis, 0).reshape(self.rank, -1)
            ids, mean, cov = _update_embeddings(x[:, axis], y, features @ core.T,
                                                core @ second @ core.T, self.means[axis],
                                                self.covariances[axis], precision)
            self.means[axis][ids], self.covariances[axis][ids] = mean, cov
        features, second = self.product_moments(x, dims)
        gram = second.sum(0)
        rhs = precision * (features.T @ y)
        prior_precision = 1 / self.core_prior_variance
        self.core_covariance = np.linalg.inv(np.diag(prior_precision) + precision * gram)
        self.core_mean = self.core_covariance @ (prior_precision * self.core_prior_mean + rhs)
        residual = y @ y - 2 * (features @ self.core_mean) @ y + self.core_mean @ gram @ self.core_mean
        self.shape_parameter += len(x) / 2
        self.rate += max(0., residual) / 2
        if self.batches % 5 == 0:
            from scipy.special import expit, logit
            likelihood_cov = np.linalg.inv(precision * gram + 1e-8 * np.eye(len(rhs)))
            likelihood_mean = likelihood_cov @ rhs
            marginal = np.maximum(np.diag(likelihood_cov), 1e-10)
            log_odds = -0.5 * (np.log1p(1 / marginal) + likelihood_mean ** 2 * (
                1 / (marginal + 1) - 1 / marginal))
            nonzero = expit(logit(0.3) + log_odds)
            slab_var = 1 / (1 + 1 / marginal)
            slab_mean = slab_var * likelihood_mean / marginal
            new_mean = nonzero * slab_mean
            new_var = np.maximum(nonzero * (slab_var + (1 - nonzero) * slab_mean ** 2), 1e-10)
            damped_precision = 0.95 * prior_precision + 0.05 / new_var
            self.core_prior_mean = (0.95 * self.core_prior_mean * prior_precision + 0.05 * new_mean / new_var) / damped_precision
            self.core_prior_variance = 1 / damped_precision

    def predict(self, x):
        parts = []
        for first in range(0, len(x), 256):
            mean, second = self.product_moments(x[first:first + 256], range(len(self.means)))
            prediction = mean @ self.core_mean
            core_second = self.core_covariance + np.outer(self.core_mean, self.core_mean)
            parts.append((prediction, np.maximum(np.einsum('ij,bij->b', core_second, second) - prediction ** 2, 0.)))
        return tuple(np.concatenate(values) for values in zip(*parts))

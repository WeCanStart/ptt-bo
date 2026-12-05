"""Training and acquisition for independent discrete TT entries."""

from dataclasses import dataclass

import numpy as np
import torch

from pttbo.torch_discrete import IndependentDiscreteTT


@dataclass(frozen=True)
class FitConfig:
    rank: int = 3
    steps: int = 50
    update_steps: int = 5
    prior_std: float = 0.6
    noise_std: float = 0.25
    kl_weight: float = 1.0
    smoothness: float = 0.0
    curvature: float = 0.0
    multiscale: float = 0.0
    posterior_std: float | None = None
    decoupled: bool = False
    learned_noise: bool = False
    lr: float = 0.035
    initialization: str = 'normal'


class GradientTT:
    def __init__(self, shape, ordered_axes, seed, config, objective='variational'):
        self.config = config
        self.objective = objective
        self.ordered_axes = ordered_axes
        self.noise_variance = config.noise_std ** 2
        self.inverse_expected_precision = self.noise_variance
        self.model = IndependentDiscreteTT(shape, rank=config.rank, seed=seed,
                                           initial_std=config.prior_std)
        self.prior_scales = [scale.detach().clone() for scale in self.model.scales]
        if config.posterior_std is not None:
            with torch.no_grad():
                for posterior, prior in zip(self.model.scales, self.prior_scales):
                    posterior.copy_(prior * (config.posterior_std / config.prior_std))
        if config.initialization in ('smooth', 'constant'):
            self.initialize(config.initialization)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.fitted = False

    @torch.no_grad()
    def initialize(self, scheme):
        if scheme not in ('smooth', 'constant'):
            raise ValueError(f'unknown initialization {scheme}')
        for axis, mean in enumerate(self.model.means):
            if axis in self.ordered_axes:
                # Common initial factors encourage transfer along ordered axes.
                average = mean.mean(0, keepdim=True)
                mean.mul_(0.25).add_(0.75 * average)
            if scheme == 'constant':
                mean.mul_(0.35)
                mean[:, 0, 0].add_(0.85)

    @torch.no_grad()
    def initialize_additive(self, x, y):
        if self.config.rank < 2 or self.model.n_cores < 2:
            raise ValueError('additive initialization requires TT rank and order of at least two')
        shape = tuple(len(p) for p in self.model.means)
        weights = main_effects(x, y, shape, self.ordered_axes, smooth=2., ridge=0.25)
        for axis, (mean, effect) in enumerate(zip(self.model.means, weights)):
            mean.mul_(0.06)
            if axis == 0:
                mean[:, 0, 0] = 1.
                mean[:, 0, 1] = torch.from_numpy(effect + y.mean())
            elif axis == self.model.n_cores - 1:
                mean[:, 0, 0] = torch.from_numpy(effect)
                mean[:, 1, 0] = 1.
            else:
                mean[:, 0, 0] = mean[:, 1, 1] = 1.
                mean[:, 1, 0] = 0.
                mean[:, 0, 1] = torch.from_numpy(effect)

    @torch.no_grad()
    def initialize_interpolated(self, x, y):
        """Initialize direct cores from a smooth interpolation of observed entries."""
        from scipy.interpolate import PchipInterpolator
        from scipy.spatial import cKDTree

        shape = tuple(len(p) for p in self.model.means)
        categorical = tuple(i for i in range(len(shape)) if i not in self.ordered_axes)
        knots = [np.linspace(0, n - 1, min(n, 16)) if i in self.ordered_axes else np.arange(n)
                 for i, n in enumerate(shape)]
        coarse_shape = tuple(len(knot) for knot in knots)
        if np.prod(coarse_shape) > 100_000:
            raise ValueError('coarse initialization exceeds its interpolation grid limit')
        indices = np.indices(coarse_shape).reshape(len(shape), -1).T
        grid = np.column_stack([knot[indices[:, i]] for i, knot in enumerate(knots)])
        scale = np.maximum(1, np.asarray(shape) - 1)

        def encode(values):
            features = [values[:, i:i + 1] / scale[i] for i in self.ordered_axes]
            features.extend(np.eye(shape[i])[values[:, i].astype(int)] / 2 for i in categorical)
            return np.concatenate(features, axis=1)

        tree = cKDTree(encode(x))
        k = min(len(x), 6)
        distance, nearest = tree.query(encode(grid), k=k)
        if k == 1:
            values = y[nearest]
        else:
            # A small bandwidth prevents copying the nearest label verbatim.
            weights = 1 / np.maximum(distance, 0.025) ** 2
            values = (weights * y[nearest]).sum(1) / weights.sum(1)
        remaining = values.reshape(coarse_shape)
        cores = []
        rank = 1
        for n in coarse_shape[:-1]:
            u, s, v = np.linalg.svd(remaining.reshape(rank * n, -1), full_matrices=False)
            next_rank = min(self.config.rank, len(s))
            cores.append(u[:, :next_rank].reshape(rank, n, next_rank).transpose(1, 0, 2))
            remaining = s[:next_rank, None] * v[:next_rank]
            rank = next_rank
        cores.append(remaining.reshape(rank, coarse_shape[-1], 1).transpose(1, 0, 2))
        norms = [max(float(np.sqrt(np.mean(c ** 2))), 1e-8) for c in cores]
        target_norm = np.exp(np.mean(np.log(norms)))
        for mean, core, knot, n, norm in zip(self.model.means, cores, knots, shape, norms):
            if len(knot) != n:
                core = PchipInterpolator(knot, core, axis=0)(np.arange(n))
            mean.mul_(0.04)
            mean[:, :core.shape[1], :core.shape[2]] = torch.from_numpy(core * (target_norm / norm))

    def fit(self, x, y):
        if not self.fitted and self.config.initialization == 'additive':
            self.initialize_additive(x, y)
        if not self.fitted and self.config.initialization == 'interpolated':
            self.initialize_interpolated(x, y)
        x = torch.as_tensor(x, dtype=torch.long)
        y = torch.as_tensor(y, dtype=torch.float64)
        steps = self.config.update_steps if self.fitted else self.config.steps
        for _ in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            if self.config.decoupled:
                mu, covariance = self.model._prefix_moments(x, self.model.n_cores, True)
                mean, variance = mu[:, 0], covariance[:, 0, 0]
            else:
                mean, variance = self.model(x)
            residual = (mean - y).square()
            if self.config.learned_noise:
                shape = 1e-3 + len(x) / 2
                rate = 1e-3 + float((residual + variance).detach().sum()) / 2
                self.inverse_expected_precision = rate / shape
                self.noise_variance = rate / (shape - 1) if shape > 1 else np.inf
            if self.objective == 'mean':
                loss = residual.mean()
            elif self.objective == 'moments':
                loss = (residual + variance).mean()
            else:
                kl = 0.
                for mean_table, scale, prior in zip(self.model.means, self.model.scales,
                                                    self.prior_scales):
                    ratio = (scale / prior).square().clamp_min(1e-14)
                    mean_kl = 0. if self.config.decoupled else (mean_table / prior).square()
                    kl = kl + 0.5 * (mean_kl + ratio - 1 - ratio.log()).sum()
                loss = (residual + variance).mean()
                loss = loss + 2 * self.inverse_expected_precision * self.config.kl_weight * kl / len(x)
            if self.config.smoothness or self.config.curvature or self.config.multiscale:
                for axis in self.ordered_axes:
                    table = self.model.means[axis]
                    if self.config.smoothness and len(table) > 1:
                        loss = loss + self.config.smoothness * table.diff(dim=0).square().mean()
                    if self.config.curvature and len(table) > 2:
                        loss = loss + self.config.curvature * table.diff(n=2, dim=0).square().mean()
                    if self.config.multiscale:
                        for stride in sorted({1, max(1, len(table) // 20), max(1, len(table) // 6)}):
                            if stride < len(table):
                                delta = table[stride:] - table[:-stride]
                                loss = loss + self.config.multiscale * delta.square().mean() / stride ** 0.5
            loss.backward()
            self.optimizer.step()
        self.fitted = True

    @torch.no_grad()
    def predict(self, x):
        mean, var = self.model(torch.as_tensor(x, dtype=torch.long))
        return mean.numpy(), var.numpy()

    @torch.no_grad()
    def cross_covariance(self, x, z):
        return self.model.cross_covariance(torch.as_tensor(x, dtype=torch.long),
                                           torch.as_tensor(z, dtype=torch.long)).numpy()


def ordered_basis(size, count, kind):
    count = min(size, count)
    if count == 1:
        return torch.ones((size, 1), dtype=torch.float64)
    if kind == 'cosine':
        phases = np.pi * (np.arange(size) + 0.5) / size
        return torch.from_numpy(np.cos(phases[:, None] * np.arange(count)))
    if kind == 'linear':
        location = np.linspace(0, count - 1, size)
        return torch.from_numpy(np.maximum(0., 1. - np.abs(location[:, None] - np.arange(count))))
    if kind == 'cubic':
        from scipy.interpolate import BSpline

        degree = min(3, count - 1)
        knots = np.r_[np.zeros(degree), np.linspace(0, 1, count - degree + 1), np.ones(degree)]
        return torch.from_numpy(BSpline.design_matrix(np.linspace(0, 1, size), knots, degree).toarray())
    if kind == 'lagrange':
        from scipy.interpolate import BarycentricInterpolator

        nodes = -np.cos(np.pi * np.arange(count) / (count - 1))
        weights = (-1.) ** np.arange(count)
        weights[[0, -1]] *= 0.5
        interpolate = BarycentricInterpolator(nodes, np.eye(count), wi=weights)
        return torch.from_numpy(interpolate(np.linspace(-1, 1, size)))
    raise ValueError(f'unknown ordered basis {kind}')


class BasisMeanTT(GradientTT):
    """Deterministic TT with compact mean fibers on ordered axes."""

    def __init__(self, shape, ordered_axes, seed, config, kind, count):
        if count < 2:
            raise ValueError('basis needs at least two functions')
        super().__init__(shape, ordered_axes, seed, config, objective='mean')
        self.model.scales = torch.nn.ParameterList()
        self.prior_scales = []
        self.bases = {axis: ordered_basis(shape[axis], count, kind) for axis in ordered_axes}

    def _mean(self, x, cores):
        prediction = cores[0].new_ones((len(x), 1, 1))
        for axis, core in enumerate(cores):
            prediction = prediction @ core[x[:, axis]]
        return prediction.reshape(-1)

    def _cores(self):
        return [torch.einsum('nk,kij->nij', self.bases[axis], coefficients)
                if axis in self.bases else coefficients for axis, coefficients in enumerate(self.model.means)]

    def fit(self, x, y):
        if not self.fitted:
            self.initialize_additive(x, y)
            for axis, basis in self.bases.items():
                core = self.model.means[axis].detach()
                coefficients = torch.linalg.lstsq(basis, core.flatten(1), driver='gelsd').solution
                self.model.means[axis] = torch.nn.Parameter(coefficients.reshape(-1, *core.shape[1:]))
            self.optimizer = torch.optim.Adam(self.model.means, lr=self.config.lr)
        x = torch.as_tensor(x, dtype=torch.long)
        y = torch.as_tensor(y, dtype=torch.float64)
        steps = self.config.update_steps if self.fitted else self.config.steps
        for _ in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            cores = self._cores()
            loss = (self._mean(x, cores) - y).square().mean()
            for axis in self.ordered_axes:
                if self.config.smoothness and len(cores[axis]) > 1:
                    loss = loss + self.config.smoothness * cores[axis].diff(dim=0).square().mean()
            loss.backward()
            self.optimizer.step()
        self.fitted = True

    @torch.no_grad()
    def predict(self, x):
        mean = self._mean(torch.as_tensor(x, dtype=torch.long), self._cores()).numpy()
        return mean, np.zeros_like(mean)

    def cross_covariance(self, x, z):
        return np.zeros((len(x), len(z)))


def additive_design(x, shape):
    from scipy.sparse import coo_matrix
    cols = (x + np.cumsum((0, *shape[:-1]))).ravel()
    return coo_matrix((np.ones(len(cols)), (np.repeat(np.arange(len(x)), x.shape[1]), cols)),
                      shape=(len(x), sum(shape))).tocsr()


def main_effects(x, y, shape, ordered, *, smooth, ridge):
    from scipy.sparse import coo_matrix, eye, vstack
    from scipy.sparse.linalg import lsqr
    offset = 0
    rows, cols, values = [], [], []
    row = 0
    for axis, n in enumerate(shape):
        if smooth and axis in ordered:
            for j in range(n - 1):
                rows.extend((row, row))
                cols.extend((offset + j, offset + j + 1))
                values.extend((smooth, -smooth))
                row += 1
        offset += n
    regularizer = coo_matrix((values, (rows, cols)), shape=(row, offset))
    design = vstack((additive_design(x, shape), regularizer, ridge * eye(offset)))
    weights = lsqr(design, np.r_[y - y.mean(), np.zeros(row + offset)], atol=1e-8, btol=1e-8)[0]
    return np.split(weights, np.cumsum(shape)[:-1])


def _extend(mean, second, matrices, variance):
    """Propagate a mean and a raw second moment through a random slice."""
    diagonal = np.diagonal(second, axis1=-2, axis2=-1)
    extra = np.einsum('bi,bij->bj', diagonal, variance)
    second = matrices.swapaxes(-1, -2) @ second @ matrices
    j = np.arange(second.shape[-1])
    second[:, j, j] += extra
    mean = np.einsum('bi,bij->bj', mean, matrices)
    return mean, second


class CoordinateTT:
    """Mean-field coordinate updates with fixed or Gamma noise precision.

    In streaming mode, call fit with the complete history in acquisition order.
    The implementation consumes its suffix and uses the previous variational
    posterior as the next prior. Each sweep keeps the incoming prior fixed.
    """

    def __init__(self, shape, ordered_axes, seed, config, *, stream, gamma=False,
                 paper_prior=False):
        self.config = config
        self.stream = stream
        self.gamma = gamma
        self.paper_prior = paper_prior
        self.noise_variance = config.noise_std ** 2
        self.shape = tuple(shape)
        self.model = IndependentDiscreteTT(shape, rank=config.rank, seed=seed,
                                           initial_std=config.prior_std)
        self.means = [p.detach().numpy().copy() for p in self.model.means]
        self.prior_vars = [p.detach().numpy().copy() ** 2 for p in self.model.scales]
        self.prior_means = [np.zeros_like(p) for p in self.means]
        if paper_prior:
            rng = np.random.default_rng(seed)
            self.means = [rng.uniform(size=p.shape) for p in self.means]
            self.prior_means = [p.copy() for p in self.means]
            self.prior_vars = [np.ones_like(p) for p in self.means]
        self.variances = [p.copy() for p in self.prior_vars]
        self.seen = 0
        self.rate = self.shape_parameter = 1e-3

    def fit(self, x, y):
        if self.stream:
            self.fit_batch(x[self.seen:], y[self.seen:])
        else:
            self._fit(x, y)

    def fit_batch(self, x, y):
        if not self.stream:
            raise ValueError('incremental fitting requires a streaming TT')
        self._fit(x, y)

    def _fit(self, x, y):
        if self.stream:
            prior_means = self.means if self.seen or self.paper_prior else self.prior_means
            prior_vars = self.variances
            prior_shape, prior_rate = self.shape_parameter, self.rate
            if not len(x):
                return
        else:
            prior_means, prior_vars = self.prior_means, self.prior_vars
            prior_shape = prior_rate = 1e-3
        steps = self.config.update_steps if self.seen else self.config.steps
        precision = self.shape_parameter / self.rate if self.gamma else 1 / self.noise_variance
        # Streaming priors refer to immutable snapshots across all sweeps.
        self.means = [p.copy() for p in self.means]
        self.variances = [p.copy() for p in self.variances]
        prior_state = self._core_prior()
        self.seen = self.seen + len(x) if self.stream else len(x)
        for _ in range(steps):
            right = [(np.ones((len(x), 1)), np.ones((len(x), 1, 1)))]
            for axis in range(len(self.shape) - 1, 0, -1):
                matrices = self.means[axis][x[:, axis]].swapaxes(-1, -2)
                vars_ = self.variances[axis][x[:, axis]].swapaxes(-1, -2)
                right.append(_extend(*right[-1], matrices, vars_))
            left = (np.ones((len(x), 1)), np.ones((len(x), 1, 1)))
            for axis, (right_mean, right_second) in enumerate(reversed(right)):
                prior = prior_means[axis].reshape(self.shape[axis], -1)
                prior_precision = 1 / prior_vars[axis].reshape(prior.shape)
                features = np.einsum('bi,bj->bij', left[0], right_mean).reshape(len(x), -1)
                size = features.shape[1]
                gram = np.einsum('bik,bjl->bijkl', left[1], right_second)
                gram = gram.reshape(len(x), size, size)
                index = x[:, axis]
                grams = np.zeros((self.shape[axis], size, size))
                sums = np.zeros_like(prior)
                np.add.at(grams, index, gram)
                np.add.at(sums, index, features * y[:, None])
                means = self.means[axis].reshape(prior.shape)
                vars_ = self.variances[axis].reshape(prior.shape)
                self._update_core(axis, prior_state, prior, prior_precision, means, vars_, grams, sums,
                                  precision)
                left = _extend(*left, self.means[axis][index], self.variances[axis][index])
            if self.gamma:
                residual = y ** 2 - 2 * y * left[0][:, 0] + left[1][:, 0, 0]
                self.shape_parameter = prior_shape + len(x) / 2
                self.rate = prior_rate + max(0., residual.sum()) / 2
                precision = self.shape_parameter / self.rate
                self.noise_variance = self.rate / (self.shape_parameter - 1) if self.shape_parameter > 1 else np.inf
        with torch.no_grad():
            for p, s, m, v in zip(self.model.means, self.model.scales, self.means, self.variances):
                p.copy_(torch.from_numpy(m))
                s.copy_(torch.from_numpy(np.sqrt(v)))

    def _core_prior(self):
        return None

    def _update_core(self, axis, prior_state, prior, prior_precision, means, vars_, grams, sums, precision):
        vars_[:] = 1 / (prior_precision + precision * np.diagonal(grams, axis1=1, axis2=2))
        for column in range(means.shape[1]):
            cross = (grams[:, column] * means).sum(1) - grams[:, column, column] * means[:, column]
            means[:, column] = vars_[:, column] * (
                prior_precision[:, column] * prior[:, column] + precision * (sums[:, column] - cross))

    @torch.no_grad()
    def predict(self, x):
        mean, var = self.model(torch.as_tensor(x, dtype=torch.long))
        return mean.numpy(), var.numpy()

    @torch.no_grad()
    def cross_covariance(self, x, z):
        return self.model.cross_covariance(torch.as_tensor(x, dtype=torch.long),
                                           torch.as_tensor(z, dtype=torch.long)).numpy()


def _tridiagonal_marginals(diagonal, off_diagonal, natural):
    """Solve Q m = h and extract diag(Q^-1) without a dense inverse."""
    from scipy.linalg.lapack import dpttrf, dpttrs

    pivots, sub, info = dpttrf(diagonal, off_diagonal)
    if info != 0:
        raise ValueError('fiber precision is not positive definite')
    mean, info = dpttrs(pivots, sub, natural[:, None])
    if info != 0:
        raise ValueError('tridiagonal posterior solve failed')
    variance = 1 / pivots
    # Unroll v[i] = 1/pivot[i] + sub[i]^2 * v[i+1] by doubling the stride.
    multiplier = np.r_[sub ** 2, 0.]
    stride = 1
    while stride < len(variance):
        variance[:-stride] += multiplier[:-stride] * variance[stride:]
        multiplier[:-stride] *= multiplier[stride:]
        stride *= 2
    return mean[:, 0], variance


class StructuredStreamingTT(CoordinateTT):
    """SPTT with independent fibers and a tridiagonal precision within each ordered fiber."""

    def __init__(self, shape, ordered_axes, seed, config, strength):
        if not np.isfinite(strength) or strength < 0:
            raise ValueError('fiber precision strength must be finite and nonnegative')
        super().__init__(shape, ordered_axes, seed, config, stream=True, gamma=True, paper_prior=True)
        self.strength = strength
        self.fiber_diagonals = {}
        self.fiber_off_diagonals = {}
        for axis in ordered_axes:
            if shape[axis] < 2:
                continue
            means = self.means[axis]
            means[:] = means.mean(axis=0)
            self.prior_means[axis][:] = means
            if strength == 0:
                continue
            diagonal = np.full((len(means), means[0].size), 1. + 2. * strength)
            diagonal[[0, -1]] -= strength
            off_diagonal = np.full(len(means) - 1, -strength)
            _, marginal = _tridiagonal_marginals(diagonal[:, 0], off_diagonal, np.zeros(len(means)))
            self.fiber_diagonals[axis] = diagonal
            self.fiber_off_diagonals[axis] = off_diagonal
            self.variances[axis][:] = marginal.reshape((-1, 1, 1))
        with torch.no_grad():
            for p, s, m, v in zip(self.model.means, self.model.scales, self.means, self.variances):
                p.copy_(torch.from_numpy(m))
                s.copy_(torch.from_numpy(np.sqrt(v)))

    def _core_prior(self):
        return self.fiber_diagonals.copy()

    def _update_core(self, axis, prior_state, prior, prior_precision, means, vars_, grams, sums, precision):
        if axis not in prior_state:
            super()._update_core(axis, prior_state, prior, prior_precision, means, vars_, grams, sums,
                                 precision)
            return
        diagonal = prior_state[axis]
        off_diagonal = self.fiber_off_diagonals[axis]
        natural = diagonal * prior
        natural[1:] += off_diagonal[:, None] * prior[:-1]
        natural[:-1] += off_diagonal[:, None] * prior[1:]
        post_diagonal = diagonal + precision * np.diagonal(grams, axis1=1, axis2=2)
        for column in range(means.shape[1]):
            cross = (grams[:, column] * means).sum(1) - grams[:, column, column] * means[:, column]
            rhs = natural[:, column] + precision * (sums[:, column] - cross)
            means[:, column], vars_[:, column] = _tridiagonal_marginals(
                post_diagonal[:, column], off_diagonal, rhs)
        self.fiber_diagonals[axis] = post_diagonal

    def cross_covariance(self, x, z):
        if self.fiber_diagonals:
            raise NotImplementedError('cross-point covariance requires the off-diagonal fiber marginals')
        return super().cross_covariance(x, z)


def coverage_score(candidates, observed, shape):
    result = np.zeros(len(candidates))
    for axis, size in enumerate(shape):
        counts = np.bincount(observed[:, axis], minlength=size)
        result += 1 / (1 + counts[candidates[:, axis]])
    return result


def squared_separation(candidates, observed, shape, ordered_axes):
    distance = np.zeros((len(candidates), len(observed)))
    for axis, cardinality in enumerate(shape):
        delta = candidates[:, axis, None] - observed[None, :, axis]
        if axis in ordered_axes:
            distance += (delta / max(1, cardinality - 1)) ** 2
        else:
            distance += delta != 0
    return distance.min(axis=1)


def acquisition_score(policy, model, candidates, observed, shape, references, ordered_axes=(), rng=None):
    if policy == 'coverage-then-space':
        covered = all(2 * len(np.unique(observed[:, axis])) >= shape[axis] for axis in ordered_axes)
        policy = 'space-var' if covered else 'coverage'
    if policy == 'coverage':
        return coverage_score(candidates, observed, shape)
    if policy in ('maximin', 'space-var', 'space-shuffled', 'space-count', 'space-slope'):
        separation = squared_separation(candidates, observed, shape, ordered_axes)
        if policy == 'maximin':
            return separation
        if policy == 'space-count':
            weight = coverage_score(candidates, observed, shape)
        elif policy == 'space-slope':
            weight = np.zeros(len(candidates))
            for axis in ordered_axes:
                # Average local changes across a fixed fraction of this ordered axis.
                stride = max(1, shape[axis] // 16)
                low, high = candidates.copy(), candidates.copy()
                low[:, axis] = np.maximum(0, low[:, axis] - stride)
                high[:, axis] = np.minimum(shape[axis] - 1, high[:, axis] + stride)
                weight += (model.predict(high)[0] - model.predict(low)[0]) ** 2
        else:
            _, weight = model.predict(candidates)
            if policy == 'space-shuffled':
                if rng is None:
                    raise ValueError('shuffling requires a separate random stream')
                weight = rng.permutation(weight)
        return (0.25 + weight / max(weight.mean(), 1e-15)) * separation
    mean, var = model.predict(candidates)
    if policy == 'variance':
        return var
    if policy == 'hybrid':
        coverage = coverage_score(candidates, observed, shape)
        return var / max(var.mean(), 1e-15) + coverage / coverage.mean()
    if policy == 'integrated':
        cross = model.cross_covariance(candidates, references)
        # Gaussian moment approximation to variance reduction after observing x.
        return np.mean(cross ** 2, axis=1) / np.maximum(var + model.noise_variance, 1e-15)
    if policy == 'response':
        return np.abs(mean)
    raise ValueError(f'unknown acquisition policy {policy}')

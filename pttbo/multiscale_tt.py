"""Independent Gaussian latent TT entries, with optional per-axis Tucker factors."""
import numpy as np
import torch
from torch import nn

from pttbo.tensor_completion import GradientTT, FitConfig, ordered_basis


def layout(shape, ordered, kind):
    """Return (original axis, divisor, modulus, smooth coordinate) descriptors."""
    parts = []
    for i, size in enumerate(shape):
        if i not in ordered:
            parts.append([(i, 1, size, False)])
        elif kind in ('qtt', 'qtt-level'):
            parts.append([(i, 1 << k, 2, False) for k in reversed(range((size-1).bit_length()))]
                         or [(i, 1, 1, False)])
        elif kind == 'hybrid' and size >= 8:
            half = (size+1)//2
            parts.append([(i, half, 2, False), (i, 1, half, True)])
        else:
            parts.append([(i, 1, size, True)])
    if kind == 'qtt-level':
        return [p[k] for k in range(max(map(len, parts))) for p in parts if k < len(p)]
    return [v for part in parts for v in part]


def encode(x, plan):
    return np.column_stack([(x[:, axis]//divisor) % size for axis, divisor, size, _ in plan])


class MultiTT(GradientTT):
    """Mean-field coefficient posterior. Tucker factors are point estimates."""
    def __init__(self, shape, ordered, seed, kind, rank=5, steps=100, updates=35):
        self.plan = layout(shape, ordered, kind)
        sizes = tuple(p[2] for p in self.plan)
        smooth = tuple(i for i, p in enumerate(self.plan) if p[3])
        self.kind = kind
        compressed = kind in ('spline', 'tucker', 'hybrid')
        latent = tuple(min(8, (n+1)//2) if compressed and i in smooth and n >= 4 else n
                       for i, n in enumerate(sizes))
        # For short axes retain a free map. No artificial binary smoothing penalty.
        config = FitConfig(rank=rank, initialization='additive', smoothness=1.,
                           decoupled=True, posterior_std=.15, steps=steps, update_steps=updates,
                           lr=.035 if len(sizes) <= 8 else .012)
        super().__init__(latent, smooth, seed, config)
        self.sizes = sizes
        self.bases = {i: ordered_basis(n, latent[i], 'cubic') for i, n in enumerate(sizes)
                      if latent[i] < n}
        self.tuning = nn.ParameterDict()
        if kind in ('tucker', 'hybrid'):
            for i, b in self.bases.items():
                self.tuning[str(i)] = nn.Parameter(torch.zeros_like(b))
        if self.tuning:
            self.optimizer.add_param_group({'params': self.tuning.parameters(), 'lr': config.lr*.3})
        self.count = sum(p.numel() for p in self.model.parameters()) + sum(
            p.numel() for p in self.tuning.parameters())

    def factors(self):
        for i, (mean, sd) in enumerate(zip(self.model.means, self.model.scales)):
            if i not in self.bases:
                yield mean, sd.square()
                continue
            b = self.bases[i]
            if str(i) in self.tuning:
                delta = self.tuning[str(i)]
                b = b + delta - delta.mean(dim=1, keepdim=True)
            out = (len(b), *mean.shape[1:])
            yield (b @ mean.flatten(1)).reshape(out), (
                b.detach().square() @ sd.square().flatten(1)).reshape(out)

    def moments(self, x, factors):
        mu = torch.ones((len(x), 1), dtype=torch.float64)
        cov = torch.zeros((len(x), 1, 1), dtype=torch.float64)
        for i, (a, v) in enumerate(factors):
            a = a.index_select(0, x[:, i])
            v = v.index_select(0, x[:, i])
            second = cov.diagonal(dim1=-2, dim2=-1) + mu.detach().square()
            noise = torch.bmm(second[:, None], v)[:, 0]
            cov = a.detach().transpose(1, 2) @ cov @ a.detach() + torch.diag_embed(noise)
            mu = torch.bmm(mu[:, None], a)[:, 0]
        return mu[:, 0], cov[:, 0, 0]

    def fit(self, x, y, steps=None):
        indices = encode(x, self.plan)
        if not self.fitted:
            init = indices.copy()
            for i, b in self.bases.items():
                init[:, i] = b.numpy().argmax(axis=1)[indices[:, i]]
            self.initialize_additive(init, y)
        if steps is None:
            steps = self.config.update_steps if self.fitted else self.config.steps
        xx = torch.as_tensor(indices, dtype=torch.long)
        yy = torch.as_tensor(y, dtype=torch.float64)
        for _ in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            factors = list(self.factors())
            mu, var = self.moments(xx, factors)
            loss = ((mu-yy).square()+var).mean()
            for i in self.ordered_axes:
                if self.sizes[i] > 1:
                    loss = loss + factors[i][0].diff(dim=0).square().mean()
            for sd, prior in zip(self.model.scales, self.prior_scales):
                q = (sd/prior).square().clamp_min(1e-14)
                loss = loss + self.noise_variance*(q-1-q.log()).sum()/len(y)
            for delta in self.tuning.values():
                loss = loss + .1*delta.square().mean()
            loss.backward()
            self.optimizer.step()
        self.fitted = True

    @torch.no_grad()
    def predict(self, x):
        indices = torch.as_tensor(encode(x, self.plan), dtype=torch.long)
        mu, var = self.moments(indices, self.factors())
        return mu.numpy(), var.numpy()

    def cross_covariance(self, x, z):
        raise NotImplementedError('Mapped cores share coefficients. Use marginal moments only.')

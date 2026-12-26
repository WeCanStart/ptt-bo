"""Train-only basis selection and matched TT ablations."""
from math import sqrt
import numpy as np
import torch
from torch import nn
from pttbo.multiscale_tt import MultiTT, layout, encode
from pttbo.tensor_completion import GradientTT, FitConfig, ordered_basis

FAMILIES = ('fourier', 'legendre', 'spline', 'step', 'free')


def basis(kind, n, cut=None):
    if kind == 'free':
        return None
    t = np.linspace(-1., 1., n)
    q = min(7, n-1)
    if kind == 'fourier':
        t = 2*np.pi*np.arange(n)/n
        b = np.column_stack([np.ones(n)]+[v for k in range(1, 4)
                            for v in (np.cos(k*t), np.sin(k*t))])[:, :q]
    elif kind == 'legendre':
        b = np.polynomial.legendre.legvander(t, q-1)
    elif kind == 'spline':
        return ordered_basis(n, q, 'cubic').numpy()
    elif kind == 'step':
        flag = (np.arange(n) >= (cut if cut is not None else n//2)).astype(float)
        return np.column_stack([1-flag, flag])
    else:
        raise KeyError(kind)
    # Rotate orthogonal columns so that every row sums to 1 (same constant channel).
    v = np.eye(q)[0] - np.ones(q)/sqrt(q)
    h = np.eye(q)-2*np.outer(v,v)/(v@v)
    u = np.linalg.qr(b)[0]
    u[:, 0] = 1/sqrt(n)
    return sqrt(n/q)*u @ h


def stump(x, y, n):
    counts = np.cumsum(np.bincount(x, minlength=n))[:-1]
    sums = np.cumsum(np.bincount(x, weights=y-y.mean(), minlength=n))[:-1]
    ok = (counts >= 3) & (counts <= len(y)-3)
    gain = sums**2/np.maximum(counts*(len(y)-counts), 1)
    if not ok.any():
        return n//2, 0.
    k = np.argmax(np.where(ok, gain, -1.))
    return int(k+1), float(gain[k])


def choose_bases(shape, axes, x, y, seed):
    """Three-fold marginal prediction, including estimation of the step within each fold."""
    folds = np.random.default_rng([seed, 38]).permutation(len(y)) % 3
    costs = np.zeros((len(shape), len(FAMILIES)))
    cuts = {}
    for j in axes:
        n = shape[j]
        col = x[:, j]
        cuts[j] = stump(col, y, n)[0]
        for k, kind in enumerate(FAMILIES):
            b = basis(kind, n)
            for f in range(3):
                tr = folds != f
                a, z = col[tr], y[tr]
                if kind == 'step':
                    b = basis(kind, n, stump(a, z, n)[0])
                center = z.mean()
                if b is None:
                    pred = np.bincount(a, weights=z-center, minlength=n)/(np.bincount(a, minlength=n)+1)
                else:
                    design = b[a]
                    gram = design.T@design + np.eye(b.shape[1])
                    pred = b @ np.linalg.solve(gram, design.T@(z-center))
                costs[j, k] += np.sum((y[~tr]-center-pred[col[~tr]])**2)
    global_choice = FAMILIES[costs.sum(0).argmin()]
    per = [FAMILIES[costs[j].argmin()] if j in axes else 'free' for j in range(len(shape))]
    shared = [global_choice if j in axes else 'free' for j in range(len(shape))]
    return per, shared, cuts, costs/len(y)


class AxisTT(MultiTT):
    """Point-estimated maps, Gaussian coefficients. Optional joint or mean-only fit."""
    def __init__(self, shape, axes, seed, kind, rank, selection, *, mode='split', smooth=1.,
                 penalty=.1):
        self.plan = layout(shape, axes, kind)
        self.sizes = tuple(p[2] for p in self.plan)
        smooth_axes = tuple(i for i, p in enumerate(self.plan) if p[3])
        self.kind, self.mode, self.penalty = kind, mode, penalty
        self.seed = seed
        per, shared, cuts, _ = selection
        learned = kind in ('tucker', 'axis-learn')
        self.families = []
        self.bases = {}
        for i, (orig, _, n, ordered) in enumerate(self.plan):
            fam = 'free'
            if ordered and n >= 4:
                if kind in ('axis', 'axis-learn'):
                    fam = per[orig]
                elif kind == 'shared':
                    fam = shared[orig]
                elif kind in ('spline', 'tucker', 'hybrid'):
                    fam = 'spline'
                elif kind in FAMILIES:
                    fam = kind
            self.families.append(fam)
            b = basis(fam, n, cuts.get(orig))
            if b is not None:
                self.bases[i] = torch.from_numpy(b)
        latent = tuple(self.bases[i].shape[1] if i in self.bases else n
                       for i, n in enumerate(self.sizes))
        self.latent = latent
        d = len(latent)
        cfg = FitConfig(rank=rank, initialization='additive', smoothness=smooth,
                        prior_std=.6, posterior_std=.15 if d <= 16 else .05,
                        lr=min(.035, .12/d) if d > 8 else .035, decoupled=mode != 'joint')
        GradientTT.__init__(self, latent, smooth_axes, seed, cfg)
        self.tuning = nn.ParameterDict()
        if learned:
            for i, b in self.bases.items():
                self.tuning[str(i)] = nn.Parameter(torch.zeros_like(b))
        if self.tuning:
            self.optimizer.add_param_group({'params': self.tuning.parameters(), 'lr': cfg.lr*.3})
        self.count = sum(p.numel() for p in self.model.parameters()) + sum(
            p.numel() for p in self.tuning.parameters())
        self.batch_rng = np.random.default_rng([seed, 35])

    @torch.no_grad()
    def init_fit(self, x, y):
        # Same marginal ridge initializer in physical coordinates, projected onto each basis.
        for i, a in enumerate(self.model.means):
            a.mul_(.04)
            n = self.sizes[i]
            w = x[:, i]
            if i in self.bases:
                b = self.bases[i].numpy()[w]
                coeff = np.linalg.solve(b.T@b+np.eye(b.shape[1]), b.T@(y-y.mean()))
            else:
                coeff = np.bincount(w, weights=y-y.mean(), minlength=n)/(np.bincount(w, minlength=n)+1.)
            u = torch.from_numpy(coeff)
            if len(self.sizes) == 1:
                a[:, 0, 0] = u+y.mean()
            elif i == 0:
                a[:, 0, 0], a[:, 0, 1] = 1., u+y.mean()
            elif i == len(self.sizes)-1:
                a[:, 0, 0], a[:, 1, 0] = u, 1.
            else:
                a[:, 0, 0] = a[:, 1, 1] = 1.
                a[:, 0, 1], a[:, 1, 0] = u, 0.

    def factors(self):
        for i, (m, sd) in enumerate(zip(self.model.means, self.model.scales)):
            if i not in self.bases:
                yield m, sd.square()
                continue
            b = self.bases[i]
            if str(i) in self.tuning:
                delta = self.tuning[str(i)]
                b = b+delta-delta.mean(1, keepdim=True)
            out = (len(b), *m.shape[1:])
            v = b if self.mode == 'joint' else b.detach()
            yield (b @ m.flatten(1)).reshape(out), (v.square() @ sd.square().flatten(1)).reshape(out)

    def loss(self, x, y, n):
        factors = list(self.factors())
        m = y.new_ones((len(y), 1))
        cov = y.new_zeros((len(y), 1, 1))
        penalty = 0.
        for i, (a, v) in enumerate(factors):
            if self.config.smoothness and i in self.ordered_axes:
                penalty = penalty+self.config.smoothness*a.diff(dim=0).square().mean()
            a = a.index_select(0, x[:, i])
            if self.mode != 'mean':
                ac, mc = (a,m) if self.mode == 'joint' else (a.detach(),m.detach())
                second = cov.diagonal(dim1=-2, dim2=-1) + mc.square()
                add = torch.bmm(second[:, None], v.index_select(0, x[:, i]))[:, 0]
                cov = ac.transpose(1, 2) @ cov @ ac + torch.diag_embed(add)
            m = torch.bmm(m[:, None], a)[:, 0]
        loss = (m[:, 0]-y).square().mean()+penalty
        if self.mode != 'mean':
            loss = loss + cov[:, 0, 0].mean()
            for a, sd, prior in zip(self.model.means, self.model.scales, self.prior_scales):
                q = (sd/prior).square().clamp_min(1e-14)
                kl = q-1-q.log()
                if self.mode == 'joint':
                    kl = kl + (a/prior).square()
                loss = loss + self.noise_variance*kl.sum()/n
        for delta in self.tuning.values():
            loss = loss+self.penalty*delta.square().mean()
        return loss

    def fit(self, x, y, steps=80):
        idx = encode(x, self.plan)
        if not self.fitted:
            self.init_fit(idx, y)
        xx, yy = torch.as_tensor(idx, dtype=torch.long), torch.as_tensor(y, dtype=torch.float64)
        for _ in range(steps):
            batch = self.batch_rng.choice(len(y), 512, replace=False) if len(y)>512 else slice(None)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss(xx[batch], yy[batch], len(y))
            loss.backward()
            self.optimizer.step()
        if not torch.isfinite(loss):
            raise FloatingPointError('TT loss diverged')
        self.fitted = True

    @torch.no_grad()
    def predict(self, x):
        if self.mode != 'mean':
            return super().predict(x)
        idx = torch.as_tensor(encode(x, self.plan))
        m = torch.ones((len(x), 1), dtype=torch.float64)
        for i, (a, _) in enumerate(self.factors()):
            m = torch.bmm(m[:, None], a.index_select(0, idx[:, i]))[:, 0]
        return m[:, 0].numpy(), np.zeros(len(x))

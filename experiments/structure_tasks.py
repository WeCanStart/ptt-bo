"""Fixed task generators for TT representation and acquisition tests."""
import numpy as np

SHAPES = {**{k: (64,)*4 for k in ('mid', 'shift', 'oblique', 'stationary')},
          'chain': (4,)*16, 'permuted': (4,)*16, 'additive': (4,)*16,
          'gate12': (8,)*12, 'diabetes': (8,)*10, 'breast': (4,)*30}
APPLIED = ('diabetes', 'breast')


def points(shape, seed, count, stream):
    gen = np.random.default_rng([seed, stream])
    seen = set()
    xs = []
    while len(xs) < count:
        for x in gen.integers(0, shape, size=(count, len(shape))):
            key = x.tobytes()
            if key not in seen:
                xs.append(x)
                seen.add(key)
            if len(xs) == count:
                break
    return np.array(xs)


def surface(task, seed, x):
    """Multiple tasks use the same latent draws. Only the switch or ordering changes."""
    u = x / (np.asarray(SHAPES[task])-1)
    rng = np.random.default_rng([seed, 420])
    d = u.shape[1]
    if task == 'stationary':
        # Fourier features with multivariate Student-t frequencies (nu = 5).
        w = rng.normal(size=(d, 192))/np.sqrt(rng.chisquare(5, 192)/5)/.35
        return np.cos(u@w + rng.uniform(0, 2*np.pi, 192)) @ rng.normal(size=192)/np.sqrt(96)
    if task in ('chain', 'permuted', 'additive'):
        interactions = rng.normal(size=(d-1, 4, 4))
        permutation = rng.permutation(d)
        if task == 'additive':
            return np.sin(u*np.pi + rng.uniform(0, 2*np.pi, d)).sum(1)/np.sqrt(d)
        if task == 'permuted':
            x = x[:, permutation]
        return interactions[np.arange(d-1), x[:, :-1], x[:, 1:]].sum(1)/np.sqrt(d-1)
    if task == 'oblique':
        switch = u[:, 0]+u[:, 1] >= 1
    else:
        switch = u[:, 0] >= (23/63 if task == 'shift' else .5)
    branches = []
    for frequency in (1, 2):
        a = rng.uniform(-np.pi, np.pi, d-1)
        b = rng.uniform(-np.pi, np.pi, d-1)
        v = np.sin(frequency*np.pi*u[:, 1:]+a)
        w = np.cos(2*np.pi*u[:, 1:]+b)
        branches.append((v.sum(1)+(w[:, :-1]*w[:, 1:]).sum(1))/np.sqrt(d-1))
    return np.where(switch, branches[1]+.3, branches[0]-.3)


class Ridge:
    """Feature-wise ridge penalties. Validation gain is negative MSE, no test access in BO."""
    def __init__(self, task, seed):
        from sklearn.datasets import load_breast_cancer, load_diabetes
        from sklearn.model_selection import train_test_split
        if task == 'breast':
            x, y = load_breast_cancer(return_X_y=True)
        else:
            x, y = load_diabetes(return_X_y=True, scaled=False)
        self.x, self.y, self.shape = x, y.astype(float), SHAPES[task]
        rows = np.arange(len(y))
        strat = y if task == 'breast' else None
        self.rest, self.test = train_test_split(rows, test_size=.2, random_state=seed, stratify=strat)
        self.train, self.val = train_test_split(self.rest, test_size=.25, random_state=seed+1,
                                               stratify=None if strat is None else y[self.rest])

    def score(self, points, test=False):
        train, val = (self.rest, self.test) if test else (self.train, self.val)
        mu, sd = self.x[train].mean(0), self.x[train].std(0).clip(1e-10)
        x, v = (self.x[train]-mu)/sd, (self.x[val]-mu)/sd
        y = self.y-self.y[train].mean()
        gram, rhs = x.T@x/len(x), x.T@y[train]/len(x)
        d = len(rhs)
        out = []
        for i in range(0, len(points), 256):
            u = points[i:i+256]/(np.asarray(self.shape)-1)
            a = np.broadcast_to(gram, (len(u), d, d)).copy()
            a[:, np.arange(d), np.arange(d)] += 10**(-4+5*u)
            weights = np.linalg.solve(a, np.broadcast_to(rhs[:, None], (len(u), d, 1)))[:, :, 0]
            out.extend(-np.mean((v@weights.T-y[val, None])**2, axis=0))
        return np.array(out)

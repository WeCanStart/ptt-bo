"""Independent, paired regimes. Synthetic labels are never supplied to a model."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from structure_tasks import points

ONE = ('jump1', 'shift1', 'kink1', 'smooth1')
FOUR = ('jump4', 'tilt15', 'tilt30', 'tilt45', 'shift4', 'smooth4', 'mixed4')
HIGH = tuple(f'{f}{d}' for d in (12, 32, 64) for f in ('jump', 'smooth', 'mixed'))
REAL = ('flower', 'swnir-spectra', 'indian-pines', 'amino', 'flow', 'carphone')
ANGLES = {'jump4': 0, 'tilt15': 15, 'tilt30': 30, 'tilt45': 45}


def dimensions(name):
    if name in ONE:
        return (8192,)
    if name in FOUR:
        return (64,)*4
    return (16,)*int(name[-2:])


def surface(name, seed, x):
    shape = dimensions(name)
    u = x/(np.asarray(shape)-1)
    rng = np.random.default_rng([seed, 772])
    d = len(shape)
    t = u[:, 0]
    offset = .36 if name.startswith('shift') else .5
    distance = t-offset
    if name in ANGLES:
        a = np.deg2rad(ANGLES[name])
        distance = distance*np.cos(a)+(u[:, 1]-.5)*np.sin(a)
        # Exact diagonal grid ties alternate about the centre, preserving balance.
        if name == 'tilt45':
            ties = (x[:, 0]+x[:, 1]) == shape[0]-1
            distance[ties] = np.sign(t[ties]-.5)*1e-14
    if d == 1:
        p = rng.uniform(-np.pi, np.pi, 2)
        def left(z):
            return .7*np.sin(2*np.pi*z+p[0])+.35*z
        def right(z):
            return .4*np.cos(6*np.pi*z+p[1])-.35*z
        delta = left(offset)-right(offset)
        if name != 'kink1':
            delta += 1.
        y = left(t) if name == 'smooth1' else np.where(distance<0, left(t), right(t)+delta)
    elif name.startswith('mixed'):
        # Axis types permute across seeds. Labels are only used in diagnostics.
        cols = np.arange(d) % 4
        rng.shuffle(cols)
        y = np.zeros(len(x))
        for j, kind in enumerate(cols):
            z = u[:, j]
            phase = rng.uniform(-np.pi, np.pi)
            if kind == 0:
                v = np.sin(2*np.pi*2*x[:, j]/shape[j]+phase)
            elif kind == 1:
                v = (z-.5)**2*8-.7+np.sign(phase)*.7*(z-.5)
            elif kind == 2:
                v = np.exp(-((z-rng.uniform(.25,.75))/.12)**2)*2-.4
            else:
                v = np.where(z >= rng.uniform(.25,.75), .8, -.8)
            y += v/np.sqrt(d)
        return y, None, ['fourier' if c==0 else 'legendre' if c==1 else
                         'bump' if c==2 else 'step' for c in cols]
    else:
        branches = []
        for k in (1, 2):
            a = rng.uniform(-np.pi, np.pi, d-1)
            b = rng.uniform(-np.pi, np.pi, d-1)
            v = np.sin(k*np.pi*u[:, 1:]+a)
            w = np.cos(2*np.pi*u[:, 1:]+b)
            branches.append((v.sum(1)+(w[:, :-1]*w[:, 1:]).sum(1))/np.sqrt(d-1))
        trend = .25*np.sin(2*np.pi*t)
        y = trend + (branches[0]-.3 if name.startswith('smooth')
                     else np.where(distance>=0, branches[1]+.3, branches[0]-.3))
    return y, None if name.startswith('smooth') else distance, None


def rank_diagnostic(name, seed):
    if name not in FOUR:
        return None
    cols = points((64,)*3, seed, 256, 928)
    x = np.column_stack([np.repeat(np.arange(64), len(cols)), np.tile(cols, (64,1))])
    s = np.linalg.svd(surface(name, seed, x)[0].reshape(64,-1), compute_uv=False)
    energy = np.cumsum(s*s)/np.sum(s*s)
    return dict(singular=s.tolist(), rank99=int(np.searchsorted(energy,.99)+1),
                rank999=int(np.searchsorted(energy,.999)+1))


def dataset(name, seed, bo=False):
    count = 4096 if bo else 4096+256+1024
    distance = types = None
    if name in REAL:
        from run_completion_transfer import read_dataset, ROOT, checksum, SOURCES, EXPECTED_HASHES
        if name == 'flower':
            from sklearn.datasets import load_sample_image
            data = load_sample_image('flower.jpg')
            truth, axes = data, (0, 1)
        else:
            assert checksum(ROOT.parent/SOURCES[name]) == EXPECTED_HASHES[name]
            data, truth, axes = read_dataset(name, ROOT.parent, seed)
        shape = data.shape
        idx = np.random.default_rng([seed, 234]).choice(data.size, count, replace=False)
        x = np.column_stack(np.unravel_index(idx, shape))
        y = data.ravel()[idx].astype(float)
        y[4096:] = truth.ravel()[idx[4096:]]
    else:
        shape = dimensions(name)
        axes = tuple(range(len(shape)))
        if len(shape)==1:
            x = np.random.default_rng([seed, 541 if bo else 234]).choice(shape[0], count,
                                                                        replace=False)[:,None]
        else:
            x = points(shape, seed, count, 541 if bo else 234)
        y, distance, types = surface(name, seed, x)
    key = sha256(x.astype('<i8').tobytes()+y.astype('<f8').tobytes()).hexdigest()
    return shape, tuple(axes), x, y, distance, types, key

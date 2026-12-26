"""Memory-bounded exact conditioning and a FITC control for the scaling study."""
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def kernel(x, y, signal, gradient=False):
    # x and y have already been divided by the ARD length scales.
    r = cdist(x, y, 'sqeuclidean')
    r *= 5.
    np.sqrt(r, out=r)
    e = np.exp(-r)
    e *= signal
    k = (1 + r + (r*r)/3) * e
    if gradient:
        return k, (5/3)*(1 + r)*e
    return k


def dense(x, y, p):
    lengths, signal, noise = np.exp(p[:-2]), np.exp(p[-2]), np.exp(p[-1])+1e-8
    u = x/lengths
    n = len(x)
    if n > 16384:
        raise ValueError('Dense matrix exceeds 2 GiB')
    k = np.empty((n, n), order='F')
    for i in range(0, n, 128):
        j = min(i+128, n)
        k[i:, i:j] = kernel(u[i:j], u[i:], signal).T
    k.flat[::n+1] += noise
    factor, info = dpotrf(k, lower=1, overwrite_a=1, clean=0)
    if info:
        raise np.linalg.LinAlgError(info)
    ym, ys = y.mean(), y.std()+1e-12
    alpha = cho_solve((factor, True), (y-ym)/ys, check_finite=False)
    return u, lengths, signal, alpha*ys, ym


def predict(state, test):
    u, lengths, signal, weights, ym = state
    return ym + np.concatenate([kernel(test[i:i+128]/lengths, u, signal) @ weights
                                for i in range(0, len(test), 128)])


def fitc(x, y, p, m=512):
    lengths, signal, noise = np.exp(p[:-2]), np.exp(p[-2]), np.exp(p[-1])+1e-8
    u = x/lengths
    inducing = u[:m]
    k = kernel(inducing, inducing, signal)
    k.flat[::m+1] += 1e-10
    l = cholesky(k, lower=True)
    ym = y.mean()
    precision, rhs = np.eye(m), np.zeros(m)
    for i in range(0, len(u), 1024):
        v = solve_triangular(l, kernel(inducing, u[i:i+1024], signal), lower=True)
        sd = np.sqrt(np.maximum(signal - (v*v).sum(axis=0), 0.) + noise)
        v /= sd
        precision += v @ v.T
        rhs += v @ ((y[i:i+1024]-ym)/sd)
    beta = cho_solve((cholesky(precision, lower=True), True), rhs)
    return inducing, lengths, signal, solve_triangular(l.T, beta), ym


def objective(p, x, z, block):
    """Same negative log posterior as ARDGP for block >= n. Count the prior once."""
    d = x.shape[1]
    u = x/np.exp(p[:-2])
    s, noise = np.exp(p[-2:])
    center = np.r_[np.full(d, np.sqrt(2)+np.log(d)/2), 0., np.log(1e-3)]
    g = (p-center)/np.r_[np.full(d, 3.), 1., 9.]
    loss = .5 * (p-center) @ g
    for i in range(0, len(x), block):
        a, b = u[i:i+block], z[i:i+block]
        n = len(a)
        k, base = kernel(a, a, s, True)
        k.flat[::n+1] += noise+1e-8
        l = cholesky(k.T, lower=True, check_finite=False)
        alpha = cho_solve((l, True), b, check_finite=False)
        loss += .5 * b @ alpha + np.log(l.diagonal()).sum()
        w, info = dpotri(l, lower=1, overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError(info)
        # Work with just the lower triangle. Off-diagonal entries count twice.
        for j in range(0, n, 128):
            h = min(j+128, n)
            w[j:, j:h] -= alpha[j:, None] * alpha[None, j:h]
            w[:j, j:h] = 0.
            w[j:h, j:h] = np.tril(w[j:h, j:h])
        w.flat[::n+1] *= .5
        g[-1] += noise*w.trace()
        k.flat[::n+1] = s
        g[-2] += np.einsum('ij,ij->', w, k)
        w *= base
        # Sum w_ij*(a_i-a_j)^2 without allocating one n-by-n array per axis.
        g[:-2] += (w.sum(0)+w.sum(1)) @ (a*a) - 2*(a*(w @ a)).sum(0)
        del w, l, k, base
    return loss, g


def update(x, y, p, *, maxiter=8):
    z = (y-y.mean())/(y.std()+1e-12)
    block = len(x) if len(x) <= 4096 else 2048
    bounds = [(np.log(.01), np.log(1e3))]*x.shape[1] + [
        (np.log(.01), np.log(100)), (np.log(1e-6), np.log(.5))]
    r = minimize(objective, p, args=(x, z, block), bounds=bounds, method='L-BFGS-B',
                 jac=True, options={'maxiter': maxiter, 'maxls': 12})
    if not np.isfinite(r.fun) or not np.isfinite(r.x).all():
        raise ValueError('Non-finite GP parameters')
    return r.x, dict(block=block, iterations=int(r.nit), calls=int(r.nfev),
                     status=int(r.status), message=str(r.message))


def restore(a, x, y):
    """Recover missing kernel parameters via the exact legacy training path once."""
    from run_completion_transfer import prepare_model
    model = prepare_model(a['method'], a['rank'], tuple(a['shape']), tuple(a['ordered']), a['seed'])
    states = {}
    for n in (32, 64, 128, 224, 320):
        model.fit(x[:n], y[:n])
        if n in (128, 320):
            states[str(n)] = model.model.p.tolist()
    return states


def run_gp(name, seed, stop):
    from run_completion_scaling import (BUDGETS, GPS, data, old, start, save, evaluate,
                                        complete, LIMIT, OUT, read_json, write_json)
    from run_completion_transfer import prepare_model
    a = old(name, seed, 'gp')
    rows = {m: start(a, m) for m in GPS}
    x0, y, test0, target = data(name, seed, a)
    wrapper = prepare_model(a['method'], a['rank'], tuple(a['shape']), tuple(a['ordered']), seed)
    x, test = wrapper.encode(x0), wrapper.encode(test0)
    cache = OUT / 'kernels' / f'{name}_{seed}.json'
    if not cache.exists():
        write_json(cache, restore(a, x0, y))
    states = read_json(cache)
    for n in BUDGETS[3:]:
        if n > stop:
            break
        for method, row in rows.items():
            if complete(row, n):
                continue
            ck = row['checkpoints']
            prev = ck[str(n//2)]
            if prev['fit_cpu'] >= LIMIT:
                row['stopped'] = n
            elif (n == 256 and method != 'gp-update') or (n == 512 and method == 'gp-fitc'):
                shared = 'gp-update' if n == 256 else 'gp-320'
                ck[str(n)] = dict(rows[shared]['checkpoints'][str(n)], source=shared)
            else:
                meta = {}
                if n == 512 and method == 'gp-320':
                    # Cost of recovering the 224/320 branch beyond the shared 128 state.
                    prev = prev.copy()
                    for key in ('fit_cpu', 'fit_wall'):
                        prev[key] += a['checkpoints']['320'][key]-a['checkpoints']['128'][key]

                def fit():
                    if method == 'gp-update':
                        p0 = states['128'] if n == 256 else prev['params']
                        p, details = update(x[:n], y[:n], np.array(p0))
                        meta.update(details)
                    else:
                        p = np.array(states['320'])
                    meta['params'] = p.tolist()
                    return (fitc if method == 'gp-fitc' else dense)(x[:n], y[:n], p)

                result = evaluate(a, prev, n, target, fit, lambda state: predict(state, test))
                ck[str(n)] = dict(result, **meta)
            save(row)

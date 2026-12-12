"""Evaluate the Indian Pines validation optimum offline, disjoint from all search jobs."""
from time import process_time
from math import prod
import numpy as np
from run_real_selection import task, SOURCE, OUT
from run_completion_transfer import read_dataset, write_json

if __name__ == '__main__':
    shape, _, score, _, _, info = task('indian-pines')
    grid = np.array(info['grid'])
    x = read_dataset('indian-pines', SOURCE, 0)[0].astype(float)
    a, b = x[:87].reshape(-1,200), x[87:116].reshape(-1,200)
    center = a.mean(0)
    a, b = a-center, b-center
    g, h = a.T@a, b.T@b
    ridge = 1e-4 * np.trace(g) / 200
    normal = np.trace(h)
    # For B = (G_SS + lambda I)^-1 G_S:, compute squared error
    # tr(H) - 2 tr(B H_:S) + tr(H_SS B B^T) using only 6x6 blocks.
    gh, gg = g@h, g@g
    eye = np.eye(6)
    best = np.inf
    started = process_time()
    count = prod(shape)
    for start in range(0, count, 8192):
        ids = np.arange(start,min(start+8192,count))
        pick = grid[np.arange(6), np.array(np.unravel_index(ids,shape)).T]
        ix = (pick[:,:,None],pick[:,None,:])
        inv = np.linalg.inv(g[ix] + ridge*eye)
        residual = normal - 2*np.sum(inv*gh[ix],axis=(1,2))
        residual += np.sum((inv @ h[ix] @ inv) * gg[ix],axis=(1,2))
        result = np.sqrt(residual / normal)
        assert np.isfinite(result).all()
        loc = result.argmin()
        if start % 524288 == 0:
            check = [0,loc,len(ids)-1]
            np.testing.assert_allclose(result[check],score(ids[check]),atol=1e-7,rtol=0.)
        if result[loc] < best:
            best, index = float(result[loc]), int(ids[loc])
    verified = float(score([index])[0])
    np.testing.assert_allclose(best, verified,atol=1e-7,rtol=0.)
    write_json(OUT/'validation_reference.json',dict(dataset='indian-pines',evaluated=count,
               optimum=verified, index=index, channels_zero_based=grid[np.arange(6),np.unravel_index(index,shape)].tolist(),
               cpu=process_time()-started))

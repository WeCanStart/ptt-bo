"""One fixed three-control objective. Indices run from 0 to 15."""
import numpy as np


def cascade(i, j, k):
    """Return one value (or a batch of values via NumPy broadcasting). Maximize."""
    a=np.r_[-3.,np.linspace(.25,1.35,15)]
    b=np.linspace(.25,1.35,16)
    i,j,k=np.broadcast_arrays(i,j,k)
    for z in (i,j,k):
        if z.dtype.kind not in 'iu' or np.any((z<0)|(z>15)):
            raise ValueError('Use integer levels from 0 to 15')
    return a[i]*a[j]*b[k]


if __name__=='__main__':
    grid=cascade(*np.indices((16,16,16)))
    print('Maximum:',grid.max(),'at',tuple(map(int,np.unravel_index(grid.argmax(),grid.shape))))

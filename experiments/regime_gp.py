"""First-order additive GP on finite levels with exact, memory-bounded conditioning."""
import numpy as np
from scipy.linalg import cholesky,cho_solve,block_diag
from scipy.linalg.lapack import dpotri
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from scaling_gp import dense,predict,update


class Additive:
    """One Matern-5/2 per ordinal feature, delta kernel per category."""
    def __init__(self,shape,ordered):
        self.shape=shape
        self.d=len(shape)
        self.axes=list(ordered)
        self.offset=np.cumsum([0]+list(shape))
        self.distance=[np.abs(np.subtract.outer(np.arange(n),np.arange(n)))/max(n-1,1)
                       for n in shape]
        self.init=np.log(np.r_[np.full(self.d,1/self.d),np.full(len(ordered),.3),1e-3])

    def design(self,x):
        return csr_matrix((np.ones(x.size),(x+self.offset[:-1]).ravel(),
                           np.arange(0,x.size+1,self.d)),shape=(len(x),self.offset[-1]))

    def tables(self,p):
        amp=np.exp(p[:self.d])
        tables=[v*np.eye(n) for v,n in zip(amp,self.shape)]
        deriv=[]
        for j,k in enumerate(self.axes):
            r=self.distance[k]*np.sqrt(5.)/np.exp(p[self.d+j])
            h=amp[k]*np.exp(-r)
            tables[k]=(1+r+r*r/3)*h
            deriv.append(h*r*r*(1+r)/3)
        return tables,deriv

    def objective(self,p,x,y,z):
        n=len(x)
        tables,deriv=self.tables(p)
        noise=np.exp(p[-1])
        K=np.zeros((n,n),order='F')
        # Indicator design avoids a separate n-by-n distance matrix per axis.
        for j,k in enumerate(tables):
            idx=x[:,j]
            K+=k[idx[:,None],idx]
        K.flat[::n+1]+=noise+1e-8
        l=cholesky(K,lower=True,overwrite_a=True,check_finite=False)
        alpha=cho_solve((l,True),y,check_finite=False)
        obj=.5*alpha@y+np.log(np.diag(l)).sum()
        w,info=dpotri(l,lower=1,overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError(info)
        w=np.tril(w)+np.tril(w,-1).T-np.outer(alpha,alpha)
        # Diagonal blocks of Z' W Z; no p-by-p workspace for long chains.
        wz=z.T@w
        blocks=[]
        for j in range(self.d):
            b=wz[self.offset[j]:self.offset[j+1]]
            blocks.append(np.stack([np.bincount(x[:,j],weights=row,minlength=self.shape[j])
                                    for row in b]))
        grad=np.array([np.sum(a*b) for a,b in zip(blocks,tables)]+
                      [np.sum(blocks[j]*b) for j,b in zip(self.axes,deriv)]+
                      [noise*np.trace(w)])*.5
        prior=np.r_[np.zeros(self.d),p[self.d:-1]-np.log(.3),(p[-1]-np.log(.001))/9]
        return obj+.5*prior@(p-self.init),grad+prior

    def fit_params(self,x,y):
        y=(y-y.mean())/(y.std()+1e-12)
        bounds=[(1e-4,100)]*self.d+[(.01,100)]*len(self.axes)+[(1e-6,.5)]
        r=minimize(self.objective,self.init,args=(x,y,self.design(x)),method='L-BFGS-B',
                   jac=True,bounds=np.log(bounds),options={'maxiter':20})
        if not np.isfinite(r.fun):
            raise FloatingPointError('invalid additive likelihood')
        return r.x

    def predict(self,x,y,test,p):
        z=self.design(x)
        tables,_=self.tables(p)
        # K = Z L L' Z' + noise I; use a feature-space solve for large samples.
        noise=np.exp(p[-1])+1e-8
        if len(x)<self.offset[-1]:
            k=np.zeros((len(x),len(x)))
            for j,t in enumerate(tables):
                k+=t[x[:,j,None],x[:,j]]
            k.flat[::len(x)+1]+=noise
            alpha=cho_solve((cholesky(k,lower=True),True),y-y.mean())
            coef=block_diag(*tables)@(z.T@alpha)
        else:
            L=block_diag(*[cholesky(k,lower=True) for k in tables])
            zz=(z.T@z).toarray()
            h=L.T@zz@L
            h.flat[::len(h)+1]+=noise
            coef=L@cho_solve((cholesky(h,lower=True),True),L.T@(z.T@(y-y.mean())))
        return self.design(test)@coef+y.mean()

    def moments(self,x,y,test,p):
        """Latent moments for small sequential designs (at most 128 rows)."""
        from scipy.linalg import solve_triangular
        tables,_=self.tables(p)
        gram=np.zeros((len(x),len(x)))
        cross=np.zeros((len(x),len(test)))
        for j,t in enumerate(tables):
            gram+=t[x[:,j,None],x[:,j]]
            cross+=t[x[:,j,None],test[:,j]]
        gram.flat[::len(x)+1]+=np.exp(p[-1])+1e-8
        l=cholesky(gram,lower=True)
        v=solve_triangular(l,cross,lower=True)
        mu=y.mean()+cho_solve((l,True),y-y.mean())@cross
        var=np.exp(p[:self.d]).sum()-np.sum(v*v,axis=0)
        if var.min() < -1e-7:raise FloatingPointError('Negative additive variance')
        return mu,np.maximum(0,var)*y.std()**2


def ordinary(x,y,z,params=None):
    if params is None:
        p0=np.r_[np.full(x.shape[1],np.sqrt(2)+np.log(x.shape[1])/2-1),0.,np.log(.001)]
        params,_=update(x[:1024],y[:1024],p0,maxiter=20)
    return predict(dense(x,y,params),z),params

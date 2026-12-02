"""Function-space uncertainty on a fixed-rank tensor train tangent space."""
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.stats import qmc


class WeightedTangent:
    """Orthonormal tangent features in a product Fourier coefficient metric.

    The feature dictionary is phi_j * sqrt(lam_j). Rescaling the train's
    coefficients inversely leaves its represented function unchanged.
    """

    def __init__(self, cores, bases):
        self.weights = [np.sqrt(b.lam) for b in bases]
        self.left = [c / w[None, :, None] for c, w in zip(cores, self.weights)]
        self.right = [c.copy() for c in self.left]
        self.complements = []
        for i in range(len(cores) - 1):
            core = self.left[i]
            head = core.shape[-1]
            Q, R = np.linalg.qr(core.reshape(-1, head), mode='complete')
            self.left[i] = Q[:, :head].reshape(core.shape)
            self.complements.append(Q[:, head:])
            self.left[i + 1] = np.einsum('ab,bjc->ajc', R[:head], self.left[i + 1])
        for i in range(len(cores) - 1, 0, -1):
            core = self.right[i]
            tail = core.shape[0]
            Q, R = np.linalg.qr(core.reshape(tail, -1).T)
            self.right[i] = Q.T.reshape(core.shape)
            self.right[i - 1] = np.einsum('ajb,bc->ajc', self.right[i - 1], R.T)

    def features(self, phis):
        """Prefix-horizontal tangent coordinates, concatenated over the cores."""
        features = [p * w for p, w in zip(phis, self.weights)]
        n = len(features[0])
        right = [None] * len(features)
        right[-1] = np.ones((n, 1))
        for i in range(len(features) - 1, 0, -1):
            right[i - 1] = np.einsum('ajb,nj,nb->na', self.right[i], features[i], right[i],
                                     optimize=True)
        left = np.ones((n, 1))
        blocks = []
        for i, phi in enumerate(features):
            prefix = (left[:, :, None] * phi[:, None, :]).reshape(n, -1)
            if i < len(self.complements):
                projected = prefix @ self.complements[i]
                block = (projected[:, :, None] * right[i][:, None, :]).reshape(n, -1)
                blocks.append(block)
                left = prefix @ self.left[i].reshape(prefix.shape[1], -1)
            else:
                blocks.append(prefix)
        return np.concatenate(blocks, axis=1)


class TangentPosterior:
    """Keep the TT mean and condition its tangent covariance on the observations."""

    def __init__(self, model):
        self.model = model
        self.geometry = WeightedTangent(model.ptt.means, model.bases)
        anchors = qmc.Sobol(model.d, scramble=True, seed=2879).random_base2(6)
        prior_features = self.geometry.features(model._phis(anchors))
        # Unit average variance in standardized target units on a fixed probe set.
        self.scale = 1. / np.sqrt(np.mean(np.sum(prior_features ** 2, axis=1)))
        self.A = np.sqrt(model.beta) * self.scale * self.geometry.features(model._Phis)
        self.L = np.linalg.cholesky(np.eye(len(self.A)) + self.A @ self.A.T)

    def predict(self, X):
        model = self.model
        phis = model._phis(X)
        Z = self.scale * self.geometry.features(phis).T
        AZ = self.A @ Z
        V = solve_triangular(self.L, AZ, lower=True)
        base = np.sum(Z ** 2, axis=0)
        var = base - np.sum(V ** 2, axis=0)
        small = var <= 1e-8 * base
        if np.any(small):
            U = cho_solve((self.L, True), AZ[:, small])
            residual = Z[:, small] - self.A.T @ U
            var[small] = np.sum(residual ** 2, axis=0) + np.sum(U ** 2, axis=0)
        return model.ptt.mean(Phis=phis) * model.ys + model.ym, np.sqrt(var) * model.ys

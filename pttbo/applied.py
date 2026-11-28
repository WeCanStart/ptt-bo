"""Small reproducible application-inspired objectives on the unit cube.

All objectives are minimized. None has a claimed known optimum. `score_test` is
for the final selected configuration only, not for use by an optimizer.
"""
import numpy as np


def _arrays(U, d):
    x = np.atleast_2d(np.asarray(U, dtype=float))
    if x.shape[1] != d or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError(f'expected finite points in [0, 1]^{d}')
    return x


class WeightedLassoProblem:
    """Ten independently weighted L1 penalties on built-in real datasets.

    This is a local benchmark, not the official LassoBench implementation.
    """
    d, fopt = 10, None

    def __init__(self, dataset):
        from sklearn.datasets import load_breast_cancer, load_diabetes
        from sklearn.model_selection import KFold, train_test_split
        self.name = 'lasso_' + dataset
        data = {'diabetes': load_diabetes, 'breast': load_breast_cancer}[dataset]()
        self.X = np.asarray(data.data[:, :10], dtype=float)
        self.y = np.asarray(data.target, dtype=float)
        idx = np.arange(len(self.y))
        self.train, self.test = train_test_split(idx, test_size=0.2, random_state=17,
                                                 stratify=self.y if dataset == 'breast' else None)
        folds = KFold(n_splits=3, shuffle=True, random_state=29)
        self.folds = [(self.train[a], self.train[b]) for a, b in folds.split(self.train)]

    def _loss(self, u, train, val):
        from sklearn.linear_model import Lasso
        from sklearn.preprocessing import StandardScaler
        scale = StandardScaler().fit(self.X[train])
        xtr, xval = scale.transform(self.X[train]), scale.transform(self.X[val])
        mean, std = self.y[train].mean(), self.y[train].std()
        weights = 10.0 ** (-3.0 + 3.0 * u)
        model = Lasso(alpha=1., fit_intercept=True, max_iter=10000, tol=1e-6, selection='cyclic')
        model.fit(xtr / weights, (self.y[train] - mean) / std)
        pred = model.predict(xval / weights) * std + mean
        return float(np.mean((pred - self.y[val]) ** 2))

    def __call__(self, U):
        return np.array([np.mean([self._loss(u, a, b) for a, b in self.folds])
                         for u in _arrays(U, self.d)])

    def score_test(self, u):
        return self._loss(_arrays(u, self.d)[0], self.train, self.test)


class ClassifierProblem:
    """Six hyperparameters of HistGradientBoosting, with a held-out test set."""
    d, fopt = 6, None

    def __init__(self, dataset):
        from sklearn.datasets import load_breast_cancer, load_digits
        from sklearn.model_selection import train_test_split
        self.name = 'hgb_' + dataset
        data = {'breast': load_breast_cancer, 'digits': load_digits}[dataset]()
        self.X, self.y = np.asarray(data.data, dtype=float), np.asarray(data.target)
        idx = np.arange(len(self.y))
        trainval, self.test = train_test_split(idx, test_size=0.2, random_state=17, stratify=self.y)
        self.train, self.val = train_test_split(trainval, test_size=0.25, random_state=29,
                                                stratify=self.y[trainval])
        self.trainval = trainval

    @staticmethod
    def params(u):
        return dict(learning_rate=10 ** (-2 + 1.47712125472 * u[0]),
                    l2_regularization=10 ** (-5 + 5 * u[1]),
                    max_iter=int(np.rint(40 + 110 * u[2])),
                    max_leaf_nodes=int(np.rint(5 + 35 * u[3])),
                    min_samples_leaf=int(np.rint(5 + 45 * u[4])),
                    max_bins=int(np.rint(64 + 191 * u[5])),
                    early_stopping=False, random_state=41)

    def _loss(self, u, train, val):
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(**self.params(u))
        model.fit(self.X[train], self.y[train])
        return float(np.mean(model.predict(self.X[val]) != self.y[val]))

    def __call__(self, U):
        return np.array([self._loss(u, self.train, self.val) for u in _arrays(U, self.d)])

    def score_test(self, u):
        return self._loss(_arrays(u, self.d)[0], self.trainval, self.test)


class LennardJonesCluster:
    """Six atoms in a bounded box, first fixed at origin, smooth soft-core energy.

    Length and energy are dimensionless. Soft core deliberately changes standard LJ
    at short distances and avoids infinities during optimization.
    """
    name, d, fopt = 'lj6_soft', 15, None

    def __call__(self, U):
        points = _arrays(U, self.d)
        result = []
        for u in points:
            xyz = np.vstack((np.zeros((1, 3)), (u.reshape(5, 3) - 0.5) * 5.0))
            i, j = np.triu_indices(6, 1)
            r2 = np.sum((xyz[i] - xyz[j]) ** 2, axis=1) + 0.2 ** 2
            inv6 = (1.0 / r2) ** 3
            result.append(float(np.sum(4.0 * (inv6 ** 2 - inv6))))
        return np.asarray(result)


class PendulumControl:
    """Gymnasium Pendulum-v1: deterministic average over fixed optimization seeds."""
    name, d, fopt = 'pendulum', 6, None
    train_seeds, test_seeds = (101, 102, 103), (201, 202, 203)

    def _rollout(self, u, seeds):
        import gymnasium as gym
        env = gym.make('Pendulum-v1')
        totals = []
        try:
            w = 4.0 * (u - 0.5)
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                total, done = 0., False
                while not done:
                    c, s, v = obs
                    features = np.array([c, s, v / 8., c * v / 8., s * v / 8., 1.])
                    action = np.array([2.0 * np.tanh(w @ features)], dtype=np.float32)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    done = terminated or truncated
                totals.append(total)
        finally:
            env.close()
        return -float(np.mean(totals))

    def __call__(self, U):
        return np.array([self._rollout(u, self.train_seeds) for u in _arrays(U, self.d)])

    def score_test(self, u):
        return self._rollout(_arrays(u, self.d)[0], self.test_seeds)


def get_applied_problem(name):
    if name in ('lasso_diabetes', 'lasso_breast'):
        return WeightedLassoProblem(name.removeprefix('lasso_'))
    if name in ('hgb_breast', 'hgb_digits'):
        return ClassifierProblem(name.removeprefix('hgb_'))
    if name == 'lj6_soft':
        return LennardJonesCluster()
    if name == 'pendulum':
        return PendulumControl()
    raise ValueError(name)

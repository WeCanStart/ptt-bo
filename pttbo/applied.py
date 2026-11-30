"""Small reproducible application-inspired objectives on the unit cube.

All objectives are minimized. None has a claimed known optimum. `score_test` is
for the final selected configuration only, not for use by an optimizer.
"""
import os
import sys
from pathlib import Path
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

    def __init__(self, dataset, split_seed=None):
        from sklearn.datasets import load_breast_cancer, load_diabetes
        from sklearn.model_selection import KFold, train_test_split
        self.name = 'lasso_' + dataset
        data = {'diabetes': load_diabetes, 'breast': load_breast_cancer}[dataset]()
        self.X = np.asarray(data.data[:, :10], dtype=float)
        self.y = np.asarray(data.target, dtype=float)
        idx = np.arange(len(self.y))
        self.train, self.test = train_test_split(idx, test_size=0.2, random_state=17 if split_seed is None else split_seed,
                                                 stratify=self.y if dataset == 'breast' else None)
        folds = KFold(n_splits=3, shuffle=True, random_state=29 if split_seed is None else split_seed + 1)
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

    def __init__(self, dataset, split_seed=None):
        from sklearn.datasets import load_breast_cancer, load_digits
        from sklearn.model_selection import train_test_split
        self.name = 'hgb_' + dataset
        data = {'breast': load_breast_cancer, 'digits': load_digits}[dataset]()
        self.X, self.y = np.asarray(data.data, dtype=float), np.asarray(data.target)
        idx = np.arange(len(self.y))
        trainval, self.test = train_test_split(idx, test_size=0.2, random_state=17 if split_seed is None else split_seed, stratify=self.y)
        self.train, self.val = train_test_split(trainval, test_size=0.25, random_state=29 if split_seed is None else split_seed + 1,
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


class UCIRegressionProblem:
    """Grouped train/validation/test splits for the project's UCI regression datasets."""
    d, fopt = 6, None
    FILES = {'airfoil': 'airfoil.dat', 'wine_red': 'winequality-red.csv',
             'abalone': 'abalone.data', 'concrete': 'concrete.csv',
             'auto_mpg': 'auto_mpg.csv', 'real_estate': 'real_estate.csv', 'yacht': 'yacht_hydrodynamics.data',
             'forest_fires': 'forest_fires.csv', 'energy': 'energy.csv', 'power_plant': 'power_plant.csv'}

    def __init__(self, dataset, split_seed):
        import hashlib
        import pandas as pd
        from sklearn.model_selection import GroupShuffleSplit
        if split_seed is None:
            raise ValueError('UCI tasks require an explicit split_seed')
        self.name = 'uci_' + dataset
        folder = ('uci_fresh' if dataset in ('forest_fires', 'energy', 'power_plant') else
                  'uci_ablation' if dataset in ('auto_mpg', 'real_estate', 'yacht') else 'uci_independent')
        path = Path(__file__).resolve().parents[1] / 'data' / folder / self.FILES[dataset]
        self.data_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if dataset == 'airfoil':
            frame = pd.read_csv(path, sep='\t', header=None)
            features, target = frame.iloc[:, :-1], frame.iloc[:, -1]
            keys = features.iloc[:, 1:5]  # one tunnel condition across frequency sweeps
        elif dataset == 'wine_red':
            frame = pd.read_csv(path, sep=';')
            features, target = frame.iloc[:, :-1], frame.iloc[:, -1]
            keys = features  # identical physicochemical measurements stay together
        elif dataset == 'abalone':
            frame = pd.read_csv(path, header=None)
            features, target = frame.iloc[:, :-1], frame.iloc[:, -1]
            keys = features  # identical individuals cannot cross partitions
            if not set(features.iloc[:, 0]) <= {'M', 'F', 'I'}:
                raise ValueError('Unexpected abalone sex category')
            features = pd.concat([pd.DataFrame({f'sex_{c}': (features.iloc[:, 0] == c).astype(float)
                                                for c in ('M', 'F', 'I')}),
                                  features.iloc[:, 1:].reset_index(drop=True)], axis=1)
        elif dataset == 'concrete':
            frame = pd.read_csv(path)
            features, target = frame.iloc[:, :-1], frame.iloc[:, -1]
            keys = features.iloc[:, :7]  # same mixture at different ages stays together
        elif dataset == 'auto_mpg':
            frame = pd.read_csv(path)
            keys = frame[['car_name']]
            features, target = frame.iloc[:, 1:-1], frame.iloc[:, -1]
        elif dataset == 'real_estate':
            frame = pd.read_csv(path)
            features, target = frame.iloc[:, 1:-1], frame.iloc[:, -1]
            keys = features.iloc[:, -2:]  # same coordinates stay together
        elif dataset == 'yacht':
            frame = pd.read_csv(path, sep=r'\s+', header=None)
            features, target = frame.iloc[:, :-1], frame.iloc[:, -1]
            keys = features.iloc[:, :5]  # same hull across velocities
        elif dataset == 'energy':
            frame = pd.read_csv(path)
            features, target = frame.iloc[:, :8], frame['Y1']  # heating load only
            keys = features.iloc[:, :5]  # building geometry, all glazing and orientations together
        elif dataset == 'power_plant':
            frame = pd.read_csv(path)
            features, target = frame.iloc[:, :-1], frame.iloc[:, -1]
            keys = features  # identical measurements stay together; temporal correlation remains
        elif dataset == 'forest_fires':
            frame = pd.read_csv(path)
            keys = frame[['X', 'Y']]  # hold out spatial cells
            month = frame['month'].map({m: i for i, m in enumerate(('jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'))})
            day = frame['day'].map({m: i for i, m in enumerate(('mon','tue','wed','thu','fri','sat','sun'))})
            if month.isna().any() or day.isna().any():
                raise ValueError('Unexpected calendar category')
            features = frame.drop(columns=['month', 'day', 'area']).copy()
            for name, value, period in (('month', month, 12), ('day', day, 7)):
                features[name + '_sin'] = np.sin(2 * np.pi * value / period)
                features[name + '_cos'] = np.cos(2 * np.pi * value / period)
            target = np.log1p(frame['area'])
        else:
            raise ValueError(f'unknown UCI dataset: {dataset}')
        self.X = np.asarray(features, dtype=float)
        self.y = np.asarray(target, dtype=float)
        if np.isinf(self.X).any() or (dataset != 'auto_mpg' and not np.isfinite(self.X).all()) or not np.isfinite(self.y).all():
            raise ValueError('Dataset contains nonfinite values')
        self.groups = pd.factorize(pd.MultiIndex.from_frame(keys), sort=True)[0]
        outer = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=split_seed)
        self.trainval, self.test = next(outer.split(self.X, self.y, self.groups))
        inner = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=split_seed + 1)
        a, b = next(inner.split(self.X[self.trainval], self.y[self.trainval], self.groups[self.trainval]))
        self.train, self.val = self.trainval[a], self.trainval[b]
        self.split_info = dict(n_train=len(self.train), n_validation=len(self.val),
                               n_trainval=len(self.trainval), n_test=len(self.test),
                               n_groups=int(len(np.unique(self.groups))),
                               n_trainval_groups=int(len(np.unique(self.groups[self.trainval]))),
                               n_test_groups=int(len(np.unique(self.groups[self.test]))),
                               data_sha256=self.data_sha256)
        if set(self.groups[self.trainval]) & set(self.groups[self.test]) or set(self.groups[self.train]) & set(self.groups[self.val]):
            raise RuntimeError('group leakage between partitions')

    def _loss(self, u, train, val):
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(**ClassifierProblem.params(u))
        model.fit(self.X[train], self.y[train])
        variance = float(np.var(self.y[train]))
        if variance <= 0:
            raise ValueError('Training target variance must be positive')
        return float(np.mean((model.predict(self.X[val]) - self.y[val]) ** 2) / variance)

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


class CopperClusterEMT:
    """Six Cu atoms under ASE EMT (eV), with an explicit short-distance penalty."""
    name, d, fopt = 'cu6_emt', 15, None

    def __call__(self, U):
        from ase import Atoms
        from ase.calculators.emt import EMT
        result = []
        for u in _arrays(U, self.d):
            xyz = np.vstack((np.zeros((1, 3)), (u.reshape(5, 3) - .5) * 6.0))
            i, j = np.triu_indices(6, 1)
            min_dist = np.linalg.norm(xyz[i] - xyz[j], axis=1).min()
            if min_dist < .8:
                result.append(float(1000. + 1000. * (.8 - min_dist) ** 2))
            else:
                atoms = Atoms('Cu6', positions=xyz)
                atoms.calc = EMT()
                result.append(float(atoms.get_potential_energy()))
        return np.asarray(result)


class OfficialLassoBench:
    """Official LassoBench RealBenchmark, loaded lazily in its own environment."""
    fopt = None

    def __init__(self, dataset):
        self.name = 'lassobench_' + dataset
        self.d = {'diabetes': 8, 'breast': 10}[dataset]
        self.dataset = {'diabetes': 'Diabetes', 'breast': 'Breast_cancer'}[dataset]
        self._instance = None

    def _get(self):
        if self._instance is None:
            source = os.environ.get('LASSOBENCH_ROOT')
            if source and source not in sys.path:
                sys.path.insert(0, source)
            from LassoBench import RealBenchmark
            self._instance = RealBenchmark(pick_data=self.dataset, seed=42)
            if self._instance.n_features != self.d:
                raise RuntimeError('Unexpected official LassoBench dimensionality')
        return self._instance

    def __call__(self, U):
        return np.asarray([self._get().evaluate(2 * u - 1) for u in _arrays(U, self.d)], dtype=float)

    def score_test(self, u):
        return float(self._get().test(2 * _arrays(u, self.d)[0] - 1)['mspe'])


class PendulumControl:
    """Gymnasium Pendulum-v1: deterministic average over fixed optimization seeds."""
    name, d, fopt = 'pendulum', 6, None
    train_seeds, test_seeds = (101, 102, 103), (201, 202, 203)

    def __init__(self, split_seed=None):
        if split_seed is not None:
            base = 10_000_000 + 1000 * split_seed
            self.train_seeds = tuple(base + i for i in range(5))
            self.test_seeds = tuple(base + 100 + i for i in range(20))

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


def get_applied_problem(name, split_seed=None):
    if split_seed is not None and (not isinstance(split_seed, int) or not 0 <= split_seed < 2**32 - 1):
        raise ValueError('split_seed must be an integer between 0 and 2**32-2')
    if split_seed is not None and name not in ('lasso_diabetes', 'lasso_breast', 'hgb_breast', 'hgb_digits', 'pendulum',
                                                'uci_airfoil', 'uci_wine_red', 'uci_abalone', 'uci_concrete',
                                                'uci_auto_mpg', 'uci_real_estate', 'uci_yacht',
                                                'uci_forest_fires', 'uci_energy', 'uci_power_plant'):
        raise ValueError('split_seed is not supported for this problem')
    if name in ('uci_airfoil', 'uci_wine_red', 'uci_abalone', 'uci_concrete', 'uci_auto_mpg', 'uci_real_estate', 'uci_yacht',
                'uci_forest_fires', 'uci_energy', 'uci_power_plant'):
        return UCIRegressionProblem(name.removeprefix('uci_'), split_seed=split_seed)
    if name in ('lasso_diabetes', 'lasso_breast'):
        return WeightedLassoProblem(name.removeprefix('lasso_'), split_seed=split_seed)
    if name in ('hgb_breast', 'hgb_digits'):
        return ClassifierProblem(name.removeprefix('hgb_'), split_seed=split_seed)
    if name == 'lj6_soft':
        return LennardJonesCluster()
    if name == 'cu6_emt':
        return CopperClusterEMT()
    if name in ('lassobench_diabetes', 'lassobench_breast'):
        return OfficialLassoBench(name.removeprefix('lassobench_'))
    if name == 'pendulum':
        return PendulumControl(split_seed=split_seed)
    raise ValueError(name)

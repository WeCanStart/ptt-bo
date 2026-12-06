"""IOHexperimenter BBOB objectives on the common unit cube."""
import numpy as np


class BBOBProblem:
    def __init__(self, fid, instance, dimension):
        import ioh
        self.fid, self.instance, self.d = int(fid), int(instance), int(dimension)
        self.problem = ioh.get_problem(self.fid, instance=self.instance, dimension=self.d,
                                       problem_class=ioh.ProblemClass.BBOB)
        self.name = self.problem.meta_data.name
        self.lb, self.ub = np.asarray(self.problem.bounds.lb), np.asarray(self.problem.bounds.ub)
        self.fopt = float(self.problem.optimum.y)
        optimum = np.asarray(self.problem.optimum.x)
        if (optimum.shape != (self.d,) or np.any(optimum < self.lb) or np.any(optimum > self.ub)
                or not np.isclose(float(self.problem(optimum)), self.fopt, rtol=1e-11, atol=1e-8)):
            raise ValueError('BBOB optimum is inconsistent with domain')

    def __call__(self, U):
        x = np.atleast_2d(np.asarray(U, dtype=float))
        if x.shape[1] != self.d or not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1):
            raise ValueError('Expected finite unit-cube points')
        return np.array([self.problem(self.lb + row * (self.ub - self.lb)) for row in x], dtype=float)

"""Line-delimited HEBO bridge for the separate, NumPy-compatible environment."""

from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from time import process_time

import numpy as np
import pandas as pd
import torch
from hebo.design_space.design_space import DesignSpace
from hebo.optimizers import hebo as hebo_module
from hebo.optimizers.hebo import HEBO


def main():
    torch.set_num_threads(1)
    for line in sys.stdin:
        start = process_time()
        try:
            request = json.loads(line)
            with redirect_stdout(StringIO()) as log:
                if request['op'] == 'init':
                    seed, shape = request['seed'], request['shape']
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    columns = [f'x{i}' for i in range(len(shape))]
                    space = DesignSpace().parse([dict(name=c, type='int', lb=0, ub=n - 1)
                                                 for c, n in zip(columns, shape)])
                    model = HEBO(space, rand_sample=len(request['y']), scramble_seed=seed,
                                 model_config=dict(optimizer='adam', lr=.01, num_epochs=request['epochs'],
                                                   noise_lb=8e-4, pred_likeli=False))
                    model.observe(pd.DataFrame(request['x'], columns=columns), np.array(request['y'])[:, None])
                    result = None
                elif request['op'] == 'suggest':
                    if 'candidates' not in request:
                        selected = model.suggest(n_suggestions=1)
                    else:
                        candidates = pd.DataFrame(request['candidates'], columns=columns)
                        evolution = hebo_module.EvolutionOpt

                        class GridPareto:
                            def __init__(self, space, acquisition, **_):
                                self.space, self.acquisition = space, acquisition

                            def optimize(self, **_):
                                with torch.no_grad():
                                    scores = self.acquisition(*self.space.transform(candidates)).numpy()
                                feasible = np.isfinite(scores).all(axis=1)
                                pool, scores = candidates.loc[feasible], scores[feasible]
                                if pool.empty:
                                    raise FloatingPointError('No finite HEBO acquisition score')
                                dominance = ((scores[:, None] <= scores[None, :]).all(axis=-1)
                                             & (scores[:, None] < scores[None, :]).any(axis=-1))
                                return pool.loc[~dominance.any(axis=0)]

                        hebo_module.EvolutionOpt = GridPareto
                        try:
                            selected = model.suggest(n_suggestions=1)
                        finally:
                            hebo_module.EvolutionOpt = evolution
                    result = selected[columns].to_numpy(dtype=int)[0].tolist()
                else:
                    model.observe(pd.DataFrame([request['x']], columns=columns), np.array([[request['y']]]))
                    result = None
            if any(s in log.getvalue() for s in ('give up fitting', 'output random predictions')):
                raise FloatingPointError('HEBO fell back to random predictions')
            reply = dict(value=result, cpu=process_time() - start)
        except Exception as error:
            reply = dict(error=f'{type(error).__name__}: {error}', cpu=process_time() - start)
        print(json.dumps(reply), flush=True)


if __name__ == '__main__':
    main()

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BetaNoninferiorityTest(unittest.TestCase):
    def test_margin_direction_and_zero_variance(self):
        script = Path(__file__).resolve().parents[1]/'experiments'/'analyze_beta_noninferiority.py'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(methods=['tt_tr','tt_tr_beta3'], problems=['within','outside'], splits=[1,2,3],
                        optimizer_seeds_by_split={str(i): [100+i] for i in (1,2,3)})
            (root/'manifest.json').write_text(json.dumps(plan))
            for problem in plan['problems']:
                for split in plan['splits']:
                    seed = 100+split
                    folder = root/problem/str(split)/str(seed); folder.mkdir(parents=True)
                    for method in plan['methods']:
                        run = dict(problem=problem, split_seed=split, seed=seed, method=method, y=[1.,2.])
                        loss = 1. if method == 'tt_tr' else (1.005 if problem == 'within' else 1.02)
                        test = dict(validation_loss=1., selected_index=0, test_loss=loss,
                                    split_info=dict(n_test=20,n_trainval=80))
                        (folder/(method+'.json')).write_text(json.dumps(run))
                        (folder/(method+'_test.json')).write_text(json.dumps(test))
            output = root/'out.json'
            subprocess.run([sys.executable,str(script),str(root),'--output',str(output)],
                           check=True, capture_output=True)
            result = {r['problem']: r for r in json.loads(output.read_text())}
            self.assertTrue(result['within']['noninferior_at_0_05'])
            self.assertFalse(result['outside']['noninferior_at_0_05'])


if __name__ == '__main__':
    unittest.main()

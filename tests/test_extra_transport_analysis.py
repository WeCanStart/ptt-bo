import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ExtraTransportAnalysisTests(unittest.TestCase):
    def test_pairs_shared_design_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); baseline = root/'base'; extra = root/'extra'
            plan = dict(problems=['p'], splits=[1,2,3], seeds=[1],
                        optimizer_seeds_by_split={str(s):[s] for s in (1,2,3)},
                        n_init=1, budget=2, code_sha256={}, data_sha256={}, split_model={'p':'grouped_resampled_data'})
            for folder, methods in ((baseline, ['tt_tr']), (extra, ['tt_tr_transport'])):
                folder.mkdir(); (folder/'manifest.json').write_text(json.dumps(dict(plan, methods=methods)))
                for split in plan['splits']:
                    part = folder/'p'/str(split)/str(split); part.mkdir(parents=True)
                    info = dict(n_test=20, n_trainval=80)
                    design = dict(X=[[.2]], initial_y=[1.], split_info=info)
                    (part/'design.json').write_text(json.dumps(design))
                    method = methods[0]
                    record = dict(X=[[.2],[.3]], y=[1.,.5], split_info=info)
                    score = dict(validation_loss=.5, test_loss=.2+(split*.01 if method.endswith('transport') else 0), split_info=info)
                    (part/(method+'.json')).write_text(json.dumps(record))
                    (part/(method+'_test.json')).write_text(json.dumps(score))
            env = os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL')
            command = [sys.executable, str(ROOT/'experiments/analyze_extra_transport.py'), str(baseline), str(extra)]
            subprocess.run(command+['--output',str(root/'out')], cwd=ROOT, env=env, check=True, capture_output=True)
            result = json.loads((root/'out'/'comparisons.json').read_text())[0]
            self.assertAlmostEqual(result['mean_difference'], .02)
            path=extra/'p'/'1'/'1'/'design.json'; d=json.loads(path.read_text()); d['X']=[[.9]]; path.write_text(json.dumps(d))
            bad = subprocess.run(command+['--output',str(root/'bad')], cwd=ROOT, env=env, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)


if __name__ == '__main__':
    unittest.main()

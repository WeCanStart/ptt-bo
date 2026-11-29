"""Check candidate decisions, including the zero-oracle-improvement case."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DecisionAnalysisTests(unittest.TestCase):
    def test_gains_and_zero_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)/'batch'; base.mkdir()
            plan = dict(kind='local_decision_diagnostics',limit_units=None,problems=['p'],splits=[1,2],
                        seed_offset=1000,pool_size=2)
            (base/'manifest.json').write_text(json.dumps(plan))
            for split in plan['splits']:
                folder=base/'p'/str(split); folder.mkdir(parents=True)
                truth = [.8, .9] if split == 1 else [1.1, 1.2]
                def model(index):
                    gain=max(0.,1.-truth[index])
                    return dict(chosen_index=index, acquisition=[1.,0.] if index==0 else [0.,1.], mu=[.1,.2],
                                gain=gain, spearman=.5)
                record=dict(problem='p',split=split,seed=10000*split+1000,truth=truth,
                            candidates=[[.1],[.2]],lb=[0.],ub=[1.],best=1.,
                            oracle_gain=max(0.,1.-min(truth)),local_points=8,tr_length=.8,
                            gp_fit_warnings=[],ptt=model(0),gp=model(1))
                (folder/f'{record["seed"]}.json').write_text(json.dumps(record))
            output=Path(tmp)/'summary'; env=os.environ.copy()
            subprocess.run([sys.executable,str(ROOT/'experiments/analyze_decision_diagnostics.py'),
                            str(base),'--output',str(output)],check=True,cwd=ROOT,env=env,capture_output=True)
            summary=json.loads((output/'per_dataset.json').read_text())[0]
            self.assertEqual(summary['oracle_improvable'],1)
            self.assertEqual(summary['ptt_higher_gain'],1)
            self.assertEqual(summary['equal_gain'],1)
            self.assertEqual(summary['ptt_mean_improvement_count'],1)
            self.assertEqual(summary['gp_mean_improvement_count'],1)
            self.assertAlmostEqual(summary['random_expected_improvements'],1.)
            self.assertAlmostEqual(summary['ptt_gain_fraction_mean'],1.)
            with (output/'per_unit.csv').open(encoding='utf-8', newline='') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(rows[1]['ptt_gain_fraction'],'')


if __name__ == '__main__':
    unittest.main()

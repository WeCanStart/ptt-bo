import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ObjectiveCostScenarioTest(unittest.TestCase):
    def test_uses_only_exact_pairs_and_all_evaluations(self):
        script=Path(__file__).resolve().parents[1]/'experiments'/'illustrate_objective_cost.py'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/'pairs.csv'; out=root/'out.json'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['first_different_index','primal_wall','dual_wall'])
                w.writeheader(); w.writerows([
                    dict(first_different_index='',primal_wall=10,dual_wall=8),
                    dict(first_different_index=21,primal_wall=100,dual_wall=1)])
            subprocess.run([sys.executable,str(script),str(path),'--output',str(out)],check=True,capture_output=True)
            result=json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(result['n_exact_pairs'],1)
            scenarios={r['added_seconds_per_evaluation']:r['median_fractional_saving'] for r in result['scenarios']}
            self.assertAlmostEqual(scenarios[0.],.2)
            self.assertAlmostEqual(scenarios[.1],2/14)


if __name__=='__main__':
    unittest.main()

"""Ensure related configurations are not treated as independent families."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class E14PairedAnalysisTests(unittest.TestCase):
    def test_variants_are_aggregated_before_sign_flip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'batch'
            root.mkdir()
            problems = ['levy10', 'levy20', 'ackley10']
            methods = ['tt_tr', 'bt_turbo', 'bt_logei']
            plan = dict(kind='exploratory_paired_e14', problems=problems, seeds=[20, 21],
                        methods=methods, n_init=1, budgets={p: 2 for p in problems})
            (root / 'manifest.json').write_text(json.dumps(plan))
            for problem in problems:
                for seed in plan['seeds']:
                    folder = root / problem / str(seed)
                    folder.mkdir(parents=True)
                    (folder / 'design.json').write_text(json.dumps(dict(X=[[.1]], initial_y=[1000.])))
                    for method in methods:
                        best = 10. if method == 'tt_tr' or problem == 'levy20' else 100.
                        record = dict(problem=problem, seed=seed, method=method, budget=2,
                                      X=[[.1], [.2]], y=[1000., best], fopt=0.)
                        (folder / (method + '.json')).write_text(json.dumps(record))
            output = Path(directory) / 'summary'
            subprocess.run([sys.executable, str(ROOT / 'experiments/analyze_e14_paired.py'),
                            str(root), '--output', str(output)], cwd=ROOT, env=os.environ.copy(),
                           check=True, capture_output=True)
            result = json.loads((output / 'comparisons.json').read_text())['comparisons'][0]
            self.assertEqual(result['n_families'], 2)
            self.assertAlmostEqual(result['families']['levy'], -.5)
            self.assertAlmostEqual(result['families']['ackley'], -1.)
            self.assertAlmostEqual(result['mean_family_log10_ratio'], -.75)
            self.assertEqual(result['p_sign_flip'], .5)
            self.assertEqual(result['p_holm'], 1.)


if __name__ == '__main__':
    unittest.main()

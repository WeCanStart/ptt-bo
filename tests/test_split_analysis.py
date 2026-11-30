"""Check that optimizer repetitions are averaged before split-level inference."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SplitAnalysisTests(unittest.TestCase):
    def test_split_averaging_and_corrected_standard_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'batch'
            root.mkdir()
            plan = dict(kind='exploratory_paired_split_study', problems=['hgb_digits'],
                        methods=['random', 'tt_tr', 'bt_turbo'], splits=[1, 2, 3, 4],
                        seeds=[10, 11], n_init=1, budget=2, test_fraction=.2)
            (root / 'manifest.json').write_text(json.dumps(plan))
            for split in plan['splits']:
                for seed in plan['seeds']:
                    folder = root / 'hgb_digits' / str(split) / str(seed)
                    folder.mkdir(parents=True)
                    design = dict(problem='hgb_digits', split_seed=split, seed=seed,
                                  X=[[.1]], initial_y=[.5])
                    (folder / 'design.json').write_text(json.dumps(design))
                    for method in plan['methods']:
                        record = dict(problem='hgb_digits', split_seed=split, seed=seed, method=method,
                                      X=[[.1], [.2]], y=[.5, .4])
                        score = .2 if method == 'random' else (.2 + split * .01 if method == 'tt_tr' else .25)
                        score += (seed - 10) * .02
                        test = dict(problem='hgb_digits', split_seed=split, seed=seed, method=method,
                                    selected_index=1, validation_loss=.4, test_loss=score)
                        (folder / (method + '.json')).write_text(json.dumps(record))
                        (folder / (method + '_test.json')).write_text(json.dumps(test))
            output = Path(temp) / 'summary'
            env = os.environ.copy()
            env.update(MKL_THREADING_LAYER='SEQUENTIAL', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            subprocess.run([sys.executable, str(ROOT / 'experiments/analyze_split_study.py'),
                            str(root), '--output', str(output)], cwd=ROOT, env=env, check=True,
                           capture_output=True)
            comparisons = json.loads((output / 'comparisons.json').read_text())
            primary = next(r for r in comparisons if r['comparison'] == 'tt_tr minus random')
            self.assertEqual(primary['n_splits'], 4)
            self.assertEqual(primary['seeds_per_split'], 2)
            self.assertAlmostEqual(primary['mean_difference'], .025)
            self.assertAlmostEqual(primary['corrected_se'], math.sqrt(.5) * math.sqrt(5 / 3) * .01)
            self.assertGreaterEqual(primary['p_holm'], primary['p_uncorrected'])
            reversed_output = Path(temp) / 'reversed_summary'
            subprocess.run([sys.executable, str(ROOT / 'experiments/analyze_split_study.py'),
                            str(root), '--output', str(reversed_output), '--reference', 'random'],
                           cwd=ROOT, env=env, check=True, capture_output=True)
            reversed_pair = next(r for r in json.loads((reversed_output / 'comparisons.json').read_text())
                                 if r['comparison'] == 'random minus tt_tr')
            self.assertAlmostEqual(reversed_pair['mean_difference'], -.025)
            self.assertAlmostEqual(reversed_pair['p_uncorrected'], primary['p_uncorrected'])
            plan['split_model'] = {'hgb_digits': 'independent_synthetic_episodes'}
            (root / 'manifest.json').write_text(json.dumps(plan))
            output2 = Path(temp) / 'independent_summary'
            subprocess.run([sys.executable, str(ROOT / 'experiments/analyze_split_study.py'),
                            str(root), '--output', str(output2)], cwd=ROOT, env=env, check=True,
                           capture_output=True)
            independent = next(r for r in json.loads((output2 / 'comparisons.json').read_text())
                               if r['comparison'] == 'tt_tr minus random')
            self.assertAlmostEqual(independent['corrected_se'], math.sqrt(.25) * math.sqrt(5 / 3) * .01)
            self.assertEqual(independent['effective_n_heuristic'], 4)
            plan['split_model'] = {'hgb_digits': 'grouped_resampled_data'}
            (root / 'manifest.json').write_text(json.dumps(plan))
            for split in plan['splits']:
                for seed in plan['seeds']:
                    folder = root / 'hgb_digits' / str(split) / str(seed)
                    info = {'n_trainval': 80, 'n_test': 10 + split}
                    for filename in ['design.json'] + [m + suffix for m in plan['methods']
                                                        for suffix in ('.json', '_test.json')]:
                        path = folder / filename
                        record = json.loads(path.read_text())
                        record['split_info'] = info
                        path.write_text(json.dumps(record))
            output3 = Path(temp) / 'grouped_summary'
            subprocess.run([sys.executable, str(ROOT / 'experiments/analyze_split_study.py'),
                            str(root), '--output', str(output3)], cwd=ROOT, env=env, check=True,
                           capture_output=True)
            grouped = next(r for r in json.loads((output3 / 'comparisons.json').read_text())
                           if r['comparison'] == 'tt_tr minus random')
            self.assertAlmostEqual(grouped['test_to_trainval_ratio'], 12.5 / 80)
            self.assertAlmostEqual(grouped['corrected_se'],
                                   math.sqrt(.25 + 12.5 / 80) * math.sqrt(5 / 3) * .01)


if __name__ == '__main__':
    unittest.main()

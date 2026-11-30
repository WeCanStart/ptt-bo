"""Test split averaging and the complete multiple-comparison family."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EarlyDiagnosticsTests(unittest.TestCase):
    def test_averages_seeds_and_adjusts_all_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory) / 'batch'
            batch.mkdir()
            methods = ['random', 'tt_tr', 'bt_turbo', 'bt_logei']
            original = dict(problems=['uci_airfoil'], splits=[1, 2, 3], seeds=[1000, 1001],
                            methods=methods, optimizer_seeds_by_split={str(s): [s * 10, s * 10 + 1]
                                                                      for s in (1, 2, 3)})
            plan = dict(kind='exploratory_early_budget_and_surrogate', limit_units=None,
                        original=original, budgets=[12, 20, 40], surrogate_train=[12, 20])
            (batch / 'manifest.json').write_text(json.dumps(plan))
            for split in original['splits']:
                for seed in original['optimizer_seeds_by_split'][str(split)]:
                    folder = batch / 'uci_airfoil' / str(split)
                    folder.mkdir(parents=True, exist_ok=True)
                    scores = {m: {str(n): {'test_loss': .5 + split * .01 * (m == 'tt_tr') + .001 * (seed % 10)}
                                  for n in plan['budgets']} for m in methods}
                    diagnostics = {f'{m}_{n}': dict(rmse=.1, coverage95=.9, interval_width95=.2, fit_error=None)
                                   for m in ('ptt', 'gp') for n in plan['surrogate_train']}
                    record = dict(problem='uci_airfoil', split=split, seed=seed,
                                  split_info=dict(n_test=20, n_trainval=80), scores=scores,
                                  diagnostics=diagnostics)
                    (folder / f'{seed}.json').write_text(json.dumps(record))
            out = Path(directory) / 'summary'
            env = os.environ.copy()
            env.update(MKL_THREADING_LAYER='SEQUENTIAL', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            subprocess.run([sys.executable, str(ROOT / 'experiments/analyze_early_diagnostics.py'),
                            str(batch), '--output', str(out)], cwd=ROOT, env=env,
                           check=True, capture_output=True)
            comparisons = json.loads((out / 'comparisons.json').read_text())
            self.assertEqual(len(comparisons), 9)
            self.assertTrue(all(x['p_holm'] >= x['p_uncorrected'] for x in comparisons))
            self.assertTrue(all(abs(x['mean_difference'] - .02) < 1e-10 for x in comparisons))
            self.assertEqual(json.loads((out / 'fit_failures.json').read_text()), [])


if __name__ == '__main__':
    unittest.main()

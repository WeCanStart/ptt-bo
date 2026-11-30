import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'experiments' / 'run_measured_pool.py'


class MeasuredPoolTests(unittest.TestCase):
    def test_nas_records_test_loss_only_for_best_validation_candidate(self):
        env = os.environ.copy()
        for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            env[name] = '1'
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            X = np.random.default_rng(5).random((12, 5))
            table = np.column_stack((X, np.linspace(.1, .4, 12), np.linspace(.2, .5, 12)))
            source, output = d / 'nas.csv', d / 'result.json'
            np.savetxt(source, table, delimiter=',')
            subprocess.run([sys.executable, str(SCRIPT), '--dataset', 'nasbench101_chain', '--data', str(source),
                            '--method', 'random', '--seed', '3', '--n-init', '6', '--budget', '7',
                            '--output', str(output)], cwd=ROOT, env=env, check=True, capture_output=True)
            result = json.loads(output.read_text())
            i = result['selected_index']
            self.assertEqual(result['y'][i], min(result['y']))
            expected = table[np.all(table[:, :5] == result['X_original'][i], axis=1), 6][0]
            self.assertAlmostEqual(result['heldout_loss'], float(expected))

    def test_common_start_unique_candidates_and_averaged_replicates(self):
        env = os.environ.copy()
        for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            env[name] = '1'
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            X = np.random.default_rng(2).random((12, 4))
            table = np.column_stack((X, np.linspace(1, 2, len(X))))
            table = np.vstack((table, np.r_[X[0], 3.0]))
            source = d / 'data.csv'
            np.savetxt(source, table, delimiter=',')
            out = []
            for method in ('random', 'ptt_ei'):
                result = d / (method + '.json')
                subprocess.run([sys.executable, str(SCRIPT), '--dataset', 'photo_pce10', '--data', str(source),
                                '--method', method, '--seed', '3', '--n-init', '6', '--budget', '7',
                                '--output', str(result)], cwd=ROOT, env=env, check=True, capture_output=True)
                out.append(json.loads(result.read_text()))
            self.assertEqual(out[0]['selected_indices'][:6], out[1]['selected_indices'][:6])
            for r in out:
                self.assertEqual(r['pool_size'], 12)
                self.assertEqual(r['source_rows'], 13)
                self.assertEqual(len(set(r['selected_indices'])), 7)
                self.assertEqual(len(r['y']), 7)
                for x, y in zip(r['X_original'], r['y']):
                    replicate = table[np.all(table[:, :4] == x, axis=1), 4]
                    self.assertAlmostEqual(y, float(np.mean(replicate)))


if __name__ == '__main__':
    unittest.main()

"""Exercise the CLI contract and protect existing experiment results."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from experiments.run_baseline import CheckedObjective, safe_platform


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'experiments' / 'run_baseline.py'


class BaselineRunnerTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'win32', 'Windows-specific metadata path')
    def test_platform_metadata_does_not_depend_on_wmi(self):
        with patch('experiments.run_baseline.platform.platform', side_effect=RuntimeError('WMI failed')):
            self.assertTrue(safe_platform().startswith('Windows-'))

    def test_inconsistent_initial_outcomes_are_rejected_immediately(self):
        class Fake:
            name, d, fopt = 'fake', 2, None
            def __call__(self, X):
                return np.ones(len(X))
        design = np.zeros((3, 2))
        objective = CheckedObjective(Fake(), design, [0, 0, 0])
        with self.assertRaisesRegex(RuntimeError, 'Initial objective values differ'):
            objective(design)

    def test_design_run_and_no_overwrite(self):
        env = os.environ.copy()
        for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            env[key] = '1'
        with tempfile.TemporaryDirectory() as directory:
            design, output = Path(directory) / 'design.json', Path(directory) / 'result.json'
            prepare = [sys.executable, str(SCRIPT), 'prepare', '--problem', 'branin', '--seed', '12',
                       '--n-init', '8', '--output', str(design)]
            run = [sys.executable, str(SCRIPT), 'run', '--design', str(design), '--method', 'tt_tr',
                   '--budget', '8', '--output', str(output)]
            subprocess.run(prepare, cwd=ROOT, env=env, check=True, capture_output=True)
            subprocess.run(run, cwd=ROOT, env=env, check=True, capture_output=True)
            data = json.loads(design.read_text())
            result = json.loads(output.read_text())
            self.assertEqual(result['X'], data['X'])
            self.assertEqual(len(result['y']), 8)
            self.assertIn('pttbo/functions.py', result['code_sha256'])
            original = output.read_bytes()
            duplicate = subprocess.run(run, cwd=ROOT, env=env, capture_output=True)
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertEqual(output.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()

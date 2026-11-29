import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'experiments' / 'merge_split_batches.py'


class MergeSplitBatchesTest(unittest.TestCase):
    def test_disjoint_split_merge_and_incompatible_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batches = []
            for split in (11, 12):
                batch = root / str(split)
                (batch / 'problem' / str(split)).mkdir(parents=True)
                (batch / 'problem' / str(split) / 'result.txt').write_text(str(split))
                plan = {'problems': ['problem'], 'methods': ['a', 'b'], 'splits': [split],
                        'optimizer_seeds_by_split': {str(split): [split * 100]}}
                (batch / 'manifest.json').write_text(json.dumps(plan))
                batches.append(batch)
            out = root / 'merged'
            subprocess.run([sys.executable, str(SCRIPT), '--output', str(out),
                            *map(str, batches)], check=True, capture_output=True)
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertEqual(manifest['splits'], [11, 12])
            self.assertEqual((out / 'problem' / '12' / 'result.txt').read_text(), '12')
            plan['methods'] = ['a']
            (batches[1] / 'manifest.json').write_text(json.dumps(plan))
            bad = subprocess.run([sys.executable, str(SCRIPT), '--output', str(root / 'bad'),
                                  *map(str, batches)], capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((root / 'bad').exists())


if __name__ == '__main__':
    unittest.main()

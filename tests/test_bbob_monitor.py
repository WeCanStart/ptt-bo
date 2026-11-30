import unittest
from unittest.mock import patch


class BBOBFitMonitorTest(unittest.TestCase):
    def test_suppressed_fit_failure_is_recorded(self):
        import torch
        import botorch.fit
        from experiments.run_bbob_study import install_fit_event_monitor
        from pttbo.bo_botorch import _fit_gp
        def fail(*args, **kwargs):
            raise RuntimeError('injected fit failure')
        events = []
        with patch.object(botorch.fit, 'fit_gpytorch_mll', fail):
            install_fit_event_monitor(events)
            x = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.double)
            y = torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.double)
            model = _fit_gp(x, y)
        self.assertIsNotNone(model)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['kind'], 'exception')
        self.assertIn('injected fit failure', events[0]['message'])


if __name__ == '__main__':
    unittest.main()

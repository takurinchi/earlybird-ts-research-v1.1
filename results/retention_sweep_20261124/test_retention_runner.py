import unittest
from unittest.mock import patch
import torch
import run_retention_sweep as runner


class StopTests(unittest.TestCase):
    def test_stop_before_next_training_and_no_model_change(self):
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(20))
        with torch.no_grad():
            model[0].weight.copy_(torch.arange(20.0))
        before = {k: v.clone() for k, v in model.state_dict().items()}
        trained, observations = [], []
        tm, masks = runner.detect_loop(model, runner.StabilityDetector(), .5, 160,
                                      trained.append, lambda *x: observations.append(x))
        self.assertEqual(tm, 4)
        self.assertEqual(trained, [1, 2, 3, 4])
        self.assertEqual(len(observations), 5)
        self.assertIsNotNone(masks)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))

    def test_undetected_reaches_cap(self):
        masks = [{'x': torch.tensor([i % 2 == 0, i % 2 != 0])} for i in range(8)]
        trained = []
        with patch.object(runner, 'bn_channel_masks', side_effect=masks):
            tm, stable = runner.detect_loop(None, runner.StabilityDetector(), .5, 8,
                                           trained.append, lambda *x: None)
        self.assertIsNone(tm)
        self.assertIsNone(stable)
        self.assertEqual(trained, list(range(1, 9)))

    def test_jaccard(self):
        self.assertEqual(runner.jaccard(torch.tensor([True, False]), torch.tensor([False, True])), 1)
        self.assertEqual(runner.jaccard(torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)), 0)


if __name__ == '__main__':
    unittest.main()

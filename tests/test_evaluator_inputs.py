import unittest

import torch

from hmr2.utils.pose_utils import Evaluator


class EvaluatorInputsTest(unittest.TestCase):
    def test_centering_preserves_predictions_and_optimized_joints(self):
        points = torch.tensor([[[1., 2., 3.], [2., 2., 3.],
                                [1., 3., 3.], [1., 2., 4.]]])
        output = {'pred_keypoints_3d': points.clone(), 'pred_keypoints_2d': torch.zeros(1, 4, 2)}
        batch = {'keypoints_3d': torch.cat([points, torch.ones(1, 4, 1)], dim=-1),
                 'keypoints_2d': torch.zeros(1, 4, 3)}
        optimized = {'model_joints': points + 5}
        evaluator = Evaluator(1, list(range(4)), 0, metrics=['mode_mpjpe', 'opt_mpjpe'])
        evaluator(output, batch, optimized)
        self.assertEqual(evaluator.get_metrics_dict(), {'mode_mpjpe': 0., 'opt_mpjpe': 0.})
        torch.testing.assert_close(output['pred_keypoints_3d'], points)
        torch.testing.assert_close(optimized['model_joints'], points + 5)

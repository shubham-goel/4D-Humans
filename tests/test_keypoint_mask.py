import unittest

import torch

from hmr2.models.losses import Keypoint2DLoss


class KeypointMaskTest(unittest.TestCase):
    def test_missing_coordinates_and_confidence_weights(self):
        for loss_type, expected in [('l1', 3.5), ('l2', 12.5)]:
            for sampled in (False, True):
                with self.subTest(loss=loss_type, sampled=sampled):
                    pred = torch.tensor([[[0., 0.], [2., 3.]]])
                    gt = torch.tensor([[[3., 4., .5], [float('nan'), float('nan'), 0.]]])
                    if sampled:
                        pred, gt = pred[:, None], gt[:, None]
                    pred.requires_grad_()
                    loss = Keypoint2DLoss(loss_type)(pred, gt)
                    self.assertEqual(loss.item(), expected)
                    loss.backward()
                    self.assertTrue(torch.isfinite(pred.grad).all())
                    self.assertEqual(pred.grad[..., 1, :].abs().sum().item(), 0.)

    def test_fully_masked(self):
        pred = torch.randn(2, 5, 2, requires_grad=True)
        target = torch.zeros(2, 5, 3)
        target[..., :2] = float('nan')
        loss = Keypoint2DLoss('l2')(pred, target)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred))

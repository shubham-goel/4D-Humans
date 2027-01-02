from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hmr2.datasets.mocap_dataset import MoCapDataset


class MoCapDatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'mocap.npz'
        self.pose = np.arange(144, dtype=np.float64).reshape(2, 72)
        self.betas = np.arange(20, dtype=np.float64).reshape(2, 10)

    def load(self, pose, betas):
        np.savez(self.path, body_pose=pose, betas=betas)
        return MoCapDataset(str(self.path))

    def test_pairing_and_global_orientation(self):
        dataset = self.load(self.pose, self.betas)
        self.assertEqual(len(dataset), 2)
        for i in range(2):
            sample = dataset[i]
            np.testing.assert_array_equal(sample['body_pose'], self.pose[i, 3:])
            np.testing.assert_array_equal(sample['betas'], self.betas[i])
            self.assertEqual(sample['body_pose'].dtype, np.float32)
            self.assertEqual(sample['betas'].dtype, np.float32)

    def test_mismatched_or_incomplete_samples(self):
        for pose, betas, field in [
            (self.pose, self.betas[:1], 'betas'),
            (self.pose[:1], self.betas, 'betas'),
            (self.pose[:, 3:], self.betas, 'body_pose'),
            (self.pose, self.betas[:, :9], 'betas'),
            (self.pose[:0], self.betas[:0], 'no MoCap samples'),
        ]:
            with self.subTest(pose=pose.shape, betas=betas.shape):
                with self.assertRaisesRegex(ValueError, 'mocap.npz: .*' + field):
                    self.load(pose, betas)

    def test_nonfinite_discriminator_inputs(self):
        self.pose[1, 5] = np.nan
        with self.assertRaisesRegex(ValueError, 'non-finite values in body_pose'):
            self.load(self.pose, self.betas)
        self.pose[1, 5] = 0
        self.betas[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, 'non-finite values in betas'):
            self.load(self.pose, self.betas)

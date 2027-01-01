import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from hmr2.datasets.preprocess.lspet_to_npz import hr_lspet_extract


class LspetPreprocessingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / 'hr-lspet_train.npz'
        self.joints = np.arange(14 * 3 * 3).reshape(14, 3, 3)
        savemat(self.root / 'joints.mat', {'joints': self.joints})
        # The converter only reads filenames. Image IDs need not be consecutive.
        for name in ('im00008.png', 'im00001.png', 'im00005.png'):
            (self.root / name).touch()

    def test_sorted_images_keep_matching_annotations(self):
        hr_lspet_extract(self.root, self.root)
        with np.load(self.archive) as data:
            names = [Path(name).name for name in data['imgname']]
            self.assertEqual(names, ['im00001.png', 'im00005.png', 'im00008.png'])
            np.testing.assert_array_equal(data['extra_keypoints_2d'][:, :14, :2],
                                          self.joints[:, :2, :].transpose(2, 0, 1))

    def test_missing_middle_image_does_not_overwrite_archive(self):
        self.archive.write_bytes(b'previous run')
        (self.root / 'im00005.png').unlink()
        with self.assertRaisesRegex(ValueError, '2 PNG files.*3 annotations'):
            hr_lspet_extract(self.root, self.root)
        self.assertEqual(self.archive.read_bytes(), b'previous run')

    def test_extra_image(self):
        (self.root / 'im00009.png').touch()
        with self.assertRaisesRegex(ValueError, '4 PNG files.*3 annotations'):
            hr_lspet_extract(self.root, self.root)
        self.assertFalse(self.archive.exists())

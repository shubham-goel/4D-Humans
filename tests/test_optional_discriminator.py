import unittest
from unittest.mock import patch

import torch
from yacs.config import CfgNode

from hmr2.datasets import HMR2DataModule
from hmr2.models import HMR2


class OptionalDiscriminatorTest(unittest.TestCase):
    def setUp(self):
        self.cfg = CfgNode({
            'LOSS_WEIGHTS': {'ADVERSARIAL': 0.0},
            'DATASETS': {},
            'MODEL': {'BACKBONE': {}},
            'SMPL': {},
            'GENERAL': {'NUM_WORKERS': 1, 'PREFETCH_FACTOR': 2},
            'TRAIN': {'BATCH_SIZE': 2, 'LR': 1e-5, 'WEIGHT_DECAY': 1e-4},
        })

    def make_model(self):
        with patch('hmr2.models.hmr2.create_backbone', return_value=torch.nn.Linear(2, 2)), \
             patch('hmr2.models.hmr2.build_smpl_head', return_value=torch.nn.Linear(2, 2)), \
             patch('hmr2.models.hmr2.SMPL'):
            return HMR2(self.cfg, init_renderer=False)

    def test_image_only_loader_needs_no_mocap_config(self):
        module = HMR2DataModule(self.cfg, CfgNode())
        with patch('hmr2.datasets.MixedWebDataset'):
            module.setup('fit')
        self.assertIsNone(module.mocap_dataset)
        self.assertEqual(set(module.train_dataloader()), {'img'})

    def test_single_optimizer_without_discriminator(self):
        model = self.make_model()
        self.assertFalse(hasattr(model, 'discriminator'))
        self.assertIsInstance(model.configure_optimizers(), torch.optim.AdamW)

    def test_adversarial_training_keeps_both_optimizers(self):
        self.cfg.LOSS_WEIGHTS.ADVERSARIAL = 0.0005
        model = self.make_model()
        generator, discriminator = model.configure_optimizers()
        self.assertEqual(generator.param_groups[0]['params'], model.get_parameters())
        self.assertEqual(discriminator.param_groups[0]['params'], list(model.discriminator.parameters()))

import numpy as np
from typing import Dict

class MoCapDataset:

    def __init__(self, dataset_file: str):
        """
        Dataset class used for loading a dataset of unpaired SMPL parameter annotations
        Args:
            dataset_file (str): Path to npz file containing dataset info.
        """
        with np.load(dataset_file) as data:
            pose = data['body_pose'].astype(np.float32)
            betas = data['betas'].astype(np.float32)

        # The discriminator takes 23 axis-angle joints and 10 shape coefficients.
        # The archive also contains a leading global orientation, which we drop.
        if pose.ndim != 2 or pose.shape[1] != 72:
            raise ValueError(f'{dataset_file}: expected body_pose (N, 72), got {pose.shape}')
        if betas.shape != (len(pose), 10):
            raise ValueError(f'{dataset_file}: expected betas ({len(pose)}, 10), got {betas.shape}')
        if len(pose) == 0:
            raise ValueError(f'{dataset_file}: no MoCap samples')

        self.pose = pose[:, 3:]
        self.betas = betas
        for name, values in [('body_pose', self.pose), ('betas', self.betas)]:
            if not np.isfinite(values).all():
                raise ValueError(f'{dataset_file}: non-finite values in {name}')
        self.length = len(self.pose)

    def __getitem__(self, idx: int) -> Dict:
        pose = self.pose[idx].copy()
        betas = self.betas[idx].copy()
        item = {'body_pose': pose, 'betas': betas}
        return item

    def __len__(self) -> int:
        return self.length

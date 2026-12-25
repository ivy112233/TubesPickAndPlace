"""Episode-bounded, lazily decoded image batches for the original Diffusion Policy workspace."""
from copy import copy
from pathlib import Path

import h5py
import numpy as np
import torch
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


CAMERAS = ("global_d455", "wrist_d435_1")


class PiperImageDataset(BaseImageDataset):
    def __init__(self, dataset_dir, horizon, n_obs_steps, pad_before, pad_after, val_ratio=.1, seed=42):
        self.horizon, self.n_obs_steps = horizon, n_obs_steps
        self.pad_before, self.pad_after = pad_before, pad_after
        if not 1 <= n_obs_steps <= horizon or not 0 <= pad_before < horizon or not 0 <= pad_after < horizon:
            raise ValueError("Invalid sequence length or padding")
        paths = sorted(Path(dataset_dir).glob("episode_*.hdf5"))
        if not paths or not 0 <= val_ratio < 1:
            raise ValueError("Expected episode HDF5 files and 0 <= val_ratio < 1")
        nval = min(len(paths)-1, max(1, round(len(paths)*val_ratio))) if val_ratio else 0
        val_ids = set(np.random.default_rng(seed).permutation(len(paths))[:nval])
        train = [p for i,p in enumerate(paths) if i not in val_ids]
        self.val_files = [p for i,p in enumerate(paths) if i in val_ids]
        self.train_files = train
        self._index(train)

    def _index(self, paths):
        self.windows = []
        for path in paths:
            with h5py.File(path, "r") as f:
                length = len(f["action"])
            for start in range(-self.pad_before, length-self.horizon+self.pad_after+1):
                self.windows.append((path, start, length))

    def __len__(self):
        return len(self.windows)

    def get_validation_dataset(self):
        dataset = copy(self)
        dataset._index(self.val_files)
        return dataset

    def get_normalizer(self, **kwargs):
        values = {"qpos": [], "action": []}
        for path in self.train_files:
            with h5py.File(path, "r") as f:
                values["qpos"].append(f["observations/qpos"][:])
                values["action"].append(f["action"][:])
        norm = LinearNormalizer()
        norm.fit({k: np.concatenate(v) for k, v in values.items()}, last_n_dims=1, mode="limits")
        for camera in CAMERAS:
            norm[camera] = SingleFieldLinearNormalizer.create_identity()
        return norm

    def __getitem__(self, index):
        path, start, length = self.windows[index]
        def window(dataset, steps):
            ids = np.clip(np.arange(start, start+steps), 0, length-1)
            block = dataset[ids[0]:ids[-1]+1]
            return torch.from_numpy(block[ids-ids[0]])
        with h5py.File(path, "r") as f:
            obs = {"qpos": window(f["observations/qpos"], self.n_obs_steps)}
            for cam in CAMERAS:
                image = window(f["observations/images/"+cam], self.n_obs_steps)
                obs[cam] = image.permute(0, 3, 1, 2).float() / 255
            return {"obs": obs, "action": window(f["action"], self.horizon)}

import os

import h5py
import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from analysis.inputs import CONTEXT, stack_samples


class ImitationDataset(Dataset):
    def __init__(self, load_path):
        """
        Args:
            load_path: str, path to the hdf5 file for lazy loading
        """
        self.load_path = load_path
        self.actions = {}
        with h5py.File(self.load_path, "r") as f:
            self.run_indices = f["run_indices"][:]
            for key in list(f.keys()):
                if "_actions" in key:
                    self.actions[key] = f[key][:]
        self.load_file = None

    def __len__(self):
        return self.run_indices.shape[0]

    def __getitem__(self, idx):
        if self.load_file is None:
            self.load_file = h5py.File(self.load_path, "r")

        run_id = self.run_indices[idx]
        frames = self.load_file[f"run_{run_id[1]}_frames"][run_id[0]]
        action = self.actions[f"run_{run_id[1]}_actions"][run_id[0]]
        frames = torch.from_numpy(frames).float()
        if self.load_file[f"run_{run_id[1]}_frames"].dtype == np.uint8:
            frames = frames / 255.0  # stored as uint8: same floats as ppo_study's
        item = {
            "frames": frames,
            "target_action": torch.from_numpy(action).float(),
        }
        return item


class ImitationDataModule(pl.LightningDataModule):
    """
    Pytorch lightning datamodule for predicting actions from frames.
    """

    def __init__(
        self, lazy_load_dir, batch_size, num_workers, n_frames=4, downsample=4
    ):
        """_
        Args:
            lazy_load_dir: path of the directory containing the training
                and validation hdf5 lazy loading files
            batch_size: int, batch size
            num_workers: int, number of workers
            n_frames: int, number of frames used by the PPO
            downsample: int, downsample factor of the PPO
        """
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_frames = n_frames
        self.downsample = downsample
        self.tng_path = os.path.join(lazy_load_dir, "tng_data.h5")
        self.val_path = os.path.join(lazy_load_dir, "val_data.h5")

    def setup(self, stage):
        pass

    @staticmethod
    def make_lazy_loading_file(
        data_preproc_path,
        lazy_load_path,
        data_list,
    ):
        """Generate a HDF5 file to be used by a dataloader for lazy loading.

        Args:
            data_preproc_path: str, path to the inputs file of a subject
                (`analysis.inputs`), one group per repetition
            lazy_load_path: str, path to the HDF5 to create
            data_list: list of str, list of the repetitions to use.

        Frames are stored as uint8 (the dataset divides them by 255), a quarter of
        the size of ppo_study's float32 frames for the same values.
        """
        data_file = h5py.File(data_preproc_path, "r")
        with h5py.File(lazy_load_path, "w") as lazy_load_file:
            run_indices = []
            for i, run_name in tqdm(
                enumerate(data_list), desc="Creating lazy load file"
            ):
                frames = stack_samples(data_file[run_name]["gray"][:], as_uint8=True)
                actions = data_file[run_name]["actions"][CONTEXT:]
                lazy_load_file.create_dataset(f"run_{i}_frames", data=frames)
                lazy_load_file.create_dataset(f"run_{i}_actions", data=actions)
                run_indices += list(zip(list(range(len(frames))), [i] * len(frames)))
            run_indices = np.array(run_indices)
            lazy_load_file.create_dataset("run_indices", data=run_indices)

    def train_dataloader(self):
        tng_dataset = ImitationDataset(
            self.tng_path,
        )
        return DataLoader(
            tng_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        val_dataset = ImitationDataset(
            self.val_path,
        )
        return DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
        )

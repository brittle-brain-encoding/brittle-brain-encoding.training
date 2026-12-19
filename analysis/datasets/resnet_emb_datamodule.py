import os
from math import ceil
from pathlib import Path

import h5py
import joblib
import numpy as np
import pytorch_lightning as pl
import torch
from sklearn.decomposition import IncrementalPCA
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet152_Weights, resnet152
from tqdm import tqdm

from analysis import release
from analysis.inputs import CONTEXT, stack_samples


def raw_frames(gamelogs_dir, inputs_file, name):
    """Raw RGB frames (n, 3, H, W) of a repetition, decoded from its release video.

    ppo_study read them from its emulator replay HDF5 (`frames`, same layout).
    """
    video = Path(gamelogs_dir) / inputs_file[name].attrs["video"]
    frames = release.read_video(video)[: inputs_file[name]["gray"].shape[0]]
    return np.moveaxis(frames, -1, 1)


class ResnetEmbDataset(Dataset):
    def __init__(self, load_path):
        """
        Args:
            load_path: str, path to the hdf5 file for lazy loading
        """
        self.load_path = load_path
        self.h5_groups = []
        self.idx_shift = {}
        shift = 0
        self.embs = {}
        with h5py.File(self.load_path, "r") as load_file:
            h5_group_names = sorted([key for key in load_file.keys()])
            for name in h5_group_names:
                self.idx_shift[name] = shift
                n_samples = load_file[name]["frames"].len()
                self.h5_groups += [name] * n_samples
                shift += n_samples
                self.embs[name] = load_file[name]["embs"][:]

        self.length = shift
        self.load_file = None

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.load_file is None:
            self.load_file = h5py.File(self.load_path, "r")

        h5_group = self.h5_groups[idx]
        shift = self.idx_shift[h5_group]
        frame_id = idx - shift
        frames = self.load_file[h5_group]["frames"][frame_id]
        resnet_emb = self.embs[h5_group][frame_id]
        frames = torch.from_numpy(frames).float()
        if self.load_file[h5_group]["frames"].dtype == np.uint8:
            frames = frames / 255.0  # stored as uint8: same floats as ppo_study's
        item = {
            "frames": frames,
            "resnet_emb": torch.from_numpy(resnet_emb).float(),
        }
        return item


class ResnetEmbDataModule(pl.LightningDataModule):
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
        self.tng_path = os.path.join(lazy_load_dir, "train.h5")
        self.val_path = os.path.join(lazy_load_dir, "validation.h5")

    def setup(self, stage):
        pass

    @staticmethod
    def make_lazy_loading_file(
        data_path,
        preproc_path,
        lazy_load_path,
        data_list,
        layer_name,
        resnet_ckpt_path,
        pca=None,
        n_pca=None,
        device="cuda",
        batch_size=1024,
        max_samples=None,
        min_pca_samples=1000,
    ):
        """Generate a HDF5 file to be used by a dataloader for lazy loading.

        Args:
            data_path: str, the release's `mario/gamelogs` directory (raw frames are
                decoded from its videos; ppo_study read them from an HDF5 file)
            preproc_path: str, path to the inputs file of a subject (`analysis.inputs`)
            lazy_load_path: str, path to the HDF5 to create
            data_list: list of str, list of the HDF5 dataset paths in the data file to
                use.
            layer_name: name of the resnet layer to extract the activations from
            resnet_ckpt_path: path to the checkpoint file of the resnet weights
            pca: pca object to apply to the activations if not None, otherwise fit a new pca
            n_pca: int, number of pca components to use when fitting a new pca
            device: str, torch device to use for the resnet
            batch_size: int, frames per ResNet forward pass (ppo_study: 1024, fixed)
            max_samples: int, keep only the first samples of each repetition (run-smoke);
                None keeps all, as ppo_study did
            min_pca_samples: int, a repetition with fewer embeddings does not enter
                the PCA fit (ppo_study: 1000, fixed)

        """
        data_file = h5py.File(preproc_path, "r")
        resnet = resnet152()
        resnet.load_state_dict(torch.load(resnet_ckpt_path, map_location=device, weights_only=True))
        resnet.to(device)
        resnet.eval()
        torch.set_grad_enabled(False)
        preprocess_resnet = ResNet152_Weights.IMAGENET1K_V2.transforms()
        activations = []

        def make_hook(name):
            def hook(model, input, output):
                bs = output.shape[0]
                activations.append(output.detach().cpu().numpy().reshape(bs, -1))

            return hook

        for name, module in resnet.named_modules():
            if name == layer_name:
                module.register_forward_hook(make_hook(name))

        lazy_load_dir = Path(lazy_load_path).parent

        if pca is None:
            pca = IncrementalPCA(n_pca)
            pca_run_list = sorted(data_list)[
                -len(data_list) // 5 :
            ]  # only last 20% of runs
            for data_h5_group in tqdm(pca_run_list, desc="Fitting incremental PCA"):
                frames = raw_frames(data_path, data_file, data_h5_group)[:max_samples]
                for i in range(0, frames.shape[0], 2 * batch_size):
                    batch = torch.from_numpy(frames[i : i + 2 * batch_size]).to(device)
                    batch = preprocess_resnet(batch)[::2]  # only one every two samples
                    _ = resnet(batch)
                embs_run = np.concatenate(activations)
                activations.clear()
                if embs_run.shape[0] < min_pca_samples:
                    continue
                if embs_run.shape[0] > 3000:
                    k = ceil(embs_run.shape[0] / 3000)
                    chunk_size = ceil(embs_run.shape[0] / k)
                    for i in range(
                        0, embs_run.shape[0], chunk_size
                    ):  # only fit with chunks of max size 3000 to avoid OOM errors
                        pca.partial_fit(embs_run[i : i + chunk_size])
                else:
                    pca.partial_fit(embs_run)
                joblib.dump(
                    pca, lazy_load_dir / f"{layer_name}_partial_pca-{n_pca}.joblib"
                )

        with h5py.File(lazy_load_path, "w") as lazy_load_file:
            for data_h5_group in tqdm(data_list, desc="Exctracting activations"):
                preproc_frames = stack_samples(data_file[data_h5_group]["gray"][:], as_uint8=True)
                frames = raw_frames(data_path, data_file, data_h5_group)[CONTEXT:]
                preproc_frames, frames = preproc_frames[:max_samples], frames[:max_samples]
                for i in range(0, frames.shape[0], batch_size):
                    batch = torch.from_numpy(frames[i : i + batch_size]).to(device)
                    batch = preprocess_resnet(batch)
                    _ = resnet(batch)
                embs_run = np.concatenate(activations)
                activations.clear()
                group = lazy_load_file.create_group(data_h5_group)
                group.create_dataset(
                    "frames",
                    data=preproc_frames,
                )
                group.create_dataset(
                    "embs",
                    data=pca.transform(embs_run),
                )
                del embs_run
        return pca

    def train_dataloader(self):
        tng_dataset = ResnetEmbDataset(
            self.tng_path,
        )
        return DataLoader(
            tng_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        val_dataset = ResnetEmbDataset(
            self.val_path,
        )
        return DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )

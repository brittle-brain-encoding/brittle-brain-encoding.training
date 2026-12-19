"""Train the Imitation and ResNet proxy models of one subject.

ppo_study's scripts/train_imitation.py, train_resnet_emb.py and
make_resnet_emb_lazyload.py at bf6acb9, with Hydra replaced by explicit
arguments. The lazy-load files live in `lazy_load_dir` (node-local scratch on a
cluster). ppo_study had no script to build the Imitation lazy-load files
(`tng_data.h5`, `val_data.h5`): `make_imitation_lazyload` does it with
`ImitationDataModule.make_lazy_loading_file`, as its CLAUDE.md describes.
"""

import json
import shutil
from pathlib import Path

import h5py
import joblib
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from analysis.datasets import ImitationDataModule, ResnetEmbDataModule
from analysis.datasets.splitting import CATEGORIES
from analysis.models import ImitationModel, ResnetProxyModel


def make_imitation_lazyload(inputs_path, split_path, lazy_load_dir):
    """Write tng_data.h5 and val_data.h5 for one subject (skipped when present)."""
    lazy_load_dir = Path(lazy_load_dir)
    lazy_load_dir.mkdir(parents=True, exist_ok=True)
    split = json.load(open(split_path))
    for name, key in (("tng_data.h5", "training"), ("val_data.h5", "validation")):
        if not (lazy_load_dir / name).is_file():
            ImitationDataModule.make_lazy_loading_file(
                inputs_path, lazy_load_dir / name, split[key])


def train_imitation(cfg, lazy_load_dir, split_path, out_dir):
    """Train one subject's Imitation model; return the best validation loss."""
    seed_everything(cfg.seed, workers=True)
    # Plain values, not OmegaConf objects: Lightning saves them in the checkpoint's
    # hyperparameters, and torch's weights-only loader refuses OmegaConf types.
    model = ImitationModel(**OmegaConf.to_container(cfg.model.params, resolve=True))
    datamodule = ImitationDataModule(
        lazy_load_dir=lazy_load_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(split_path, out_dir)
    callbacks = [
        ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            save_last=True,
            save_weights_only=True,
            save_top_k=cfg.save_top_k,
            every_n_epochs=1,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=out_dir, name="")
    trainer = Trainer(
        logger=tb_logger,
        callbacks=callbacks,
        val_check_interval=cfg.val_check_interval,
        deterministic=True,
        **OmegaConf.to_container(cfg.trainer, resolve=True),
    )
    trainer.fit(model, datamodule)
    return model.best_val_loss


def make_resnet_lazyload(cfg, gamelogs_dir, inputs_path, split_path, resnet_ckpt,
                         lazy_load_dir, device):
    """Write train/validation/test/ood.h5 with PCA-reduced ResNet-152 embeddings."""
    lazy_load_dir = Path(lazy_load_dir)
    lazy_load_dir.mkdir(parents=True, exist_ok=True)
    split = json.load(open(split_path))
    with h5py.File(inputs_path, "r") as data_file:
        ood_data_list = [
            run
            for run in data_file.keys()
            if CATEGORIES["remaining"][0] in run or CATEGORIES["remaining"][1] in run
        ]
    pca_path = lazy_load_dir / f"{cfg.resnet_layer}_pca-{cfg.n_pca}.joblib"
    pca = joblib.load(pca_path) if pca_path.is_file() else None
    lists = {"train": split["training"], "validation": split["validation"],
             "test": split["test"], "ood": ood_data_list}
    lists = {k: v[: cfg.max_runs] for k, v in lists.items()}  # max_runs: None keeps all
    for name, data_list in lists.items():
        out = lazy_load_dir / f"{name}.h5"
        if out.is_file():
            continue
        pca = ResnetEmbDataModule.make_lazy_loading_file(
            data_path=gamelogs_dir,
            preproc_path=inputs_path,
            lazy_load_path=out,
            data_list=data_list,
            layer_name=cfg.resnet_layer,
            pca=pca,
            n_pca=cfg.n_pca,
            device=device,
            resnet_ckpt_path=resnet_ckpt,
            batch_size=cfg.embed_batch_size,
            max_samples=cfg.max_samples,
            min_pca_samples=cfg.min_pca_samples,
        )
        if name == "train":
            joblib.dump(pca, pca_path)


def train_resnet(cfg, lazy_load_dir, split_path, out_dir):
    """Train one subject's ResNet proxy model; return the best validation loss."""
    seed_everything(cfg.seed, workers=True)
    model = ResnetProxyModel(**OmegaConf.to_container(cfg.model.params, resolve=True))
    datamodule = ResnetEmbDataModule(lazy_load_dir, cfg.batch_size, cfg.num_workers)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(split_path, out_dir)
    callbacks = [
        ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            save_last=True,
            save_top_k=cfg.save_top_k,
            every_n_epochs=1,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=out_dir, name="")
    trainer = Trainer(
        logger=tb_logger, callbacks=callbacks, deterministic=True,
        **OmegaConf.to_container(cfg.trainer, resolve=True),
    )
    trainer.fit(model, datamodule)
    return model.best_val_loss

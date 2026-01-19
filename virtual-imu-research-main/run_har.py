import torch
from lightning.pytorch.trainer import Trainer
from lightning.pytorch.callbacks import EarlyStopping

from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
import pandas as pd
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch import Trainer
import wandb
import sys
import os
from logging import getLogger

from src.plmodules.schedule_free import SchedulerFreeModelCheckpoint
from src.config_interactive_resolver import resolve_config
from src.data.real_world import RealWorldDataset, IMUSimDataset, GeneratedDataset
from src.plot import plot_real_each_axis
from src.plmodules.logger import create_tensorboard_logger, create_wandb_logger
from src.gpu import get_available_devices
from src.plmodules.har_base import DCLHAR, DCLSAHAR, HARBasePL
from src.utils.transform_distribution import apply_transform_distribution_xyz


torch.set_float32_matmul_precision('high')

logger = getLogger(__name__)
CUDA_DEVICE_ID = get_available_devices()


def collate_fn(x):
    """ collate_fn for DataLoader.

    Args:
        x (list): List of samples.
        - acc (torch.Tensor): Accelerometer data. shape=(window_size, n_placements, 3)
        - gyro (torch.Tensor): Gyroscope data. shape=(window_size, n_placements, 3)
        - label (torch.Tensor): Label data. shape=(window_size, )

    Returns:
        dict: Dictionary of stacked data.
        - x (torch.Tensor): Stacked sensor data. shape=(batch_size, 3 * 2 * n_placements, window_size, 1)
        - t (torch.Tensor): Stacked label data. shape=(batch_size, window_size)
    """
    acc = torch.stack([item["acc"] for item in x]) # (batch_size, window_size, n_placements, 3)
    gyro = torch.stack([item["gyro"] for item in x]) # (batch_size, window_size, n_placements, 3)
    label = torch.stack([item["label"] for item in x]) # (batch_size, window_size)

    window_size = acc.shape[1]
    n_placements = acc.shape[2]
    sensor_data = torch.cat([acc, gyro], dim=3) # (batch_size, window_size, n_placements, 6)
    sensor_data = sensor_data.permute(0, 3, 2, 1) # (batch_size, 6, n_placements, window_size)
    sensor_data = sensor_data.unsqueeze(4) # (batch_size, 6, n_placements, window_size, 1)
    sensor_data = sensor_data.reshape(-1, 6 * n_placements, window_size, 1) # (batch_size, 3 * 2 * n_placements, window_size, 1)

    # print(f"sensor_data: {sensor_data.shape}, label: {label.shape}")
    return {
        "x": sensor_data, 
        "t": label,
    }


def create_model(cfg: DictConfig, checkpoint_path: str | None = None) -> HARBasePL:
    if cfg.model.name == "DCL":
        model = DCLHAR
    elif cfg.model.name == "DCLSA":
        model = DCLSAHAR
    else:
        raise ValueError(f"Invalid model name: {cfg.model.name}")
    
    if checkpoint_path is not None:
        model = model.load_from_checkpoint(checkpoint_path=checkpoint_path, cfg=cfg)
    else:
        model = model(cfg=cfg)

    return model


def train(cfg: DictConfig, test: bool = False):
    train_datasets = {}
    dataset_names = []
    if "real_world" in cfg.experiment.dataset:
        train_dataset = RealWorldDataset(
            path=cfg.path.dataset.real_world,
            window_size=cfg.experiment.window_size,
            stride=cfg.experiment.window_stride.real,
            z_normalize=cfg.experiment.z_normalize,
            virtual_frame_rate=cfg.experiment.virtual_frame_rate,
            acc_unit_in=cfg.experiment.sensor_units.acc,
            gyro_unit_in=cfg.experiment.sensor_units.gyro,
            acc_unit_out=cfg.experiment.sensor_units.acc,
            gyro_unit_out=cfg.experiment.sensor_units.gyro,
            placements=cfg.experiment.sensor_placements,
            subjects=cfg.dataset.split.subjects.train,
        )
        logger.info(f"Train dataset (Real World): {len(train_dataset)} samples.")
        train_datasets["real_world"] = train_dataset
        dataset_names.append("RealWorld")
    if "imusim" in cfg.experiment.dataset:
        train_dataset_sim = IMUSimDataset(
            path=f"{cfg.path.dataset.amass}/imusim",
            window_size=cfg.experiment.window_size,
            stride=cfg.experiment.window_stride.virtual,
            z_normalize=cfg.experiment.z_normalize,
            virtual_frame_rate=cfg.experiment.virtual_frame_rate,
            acc_unit_in=cfg.experiment.sensor_units.acc,
            gyro_unit_in=cfg.experiment.sensor_units.gyro,
            acc_unit_out=cfg.experiment.sensor_units.acc,
            gyro_unit_out=cfg.experiment.sensor_units.gyro,
            placements=cfg.experiment.sensor_placements,
        )
        logger.info(f"Train dataset (IMU Sim): {len(train_dataset_sim)} samples.")
        if "real_world" in train_datasets:
            train_dataset_sim.apply_distribution_params(train_datasets["real_world"].get_distribution_params())
        train_datasets["imusim"] = train_dataset_sim
        dataset_names.append("IMUSim")
    if "generated" in cfg.experiment.dataset:
        train_dataset_gen = GeneratedDataset(
            path=f"{cfg.path.dataset.amass}/imusim",
            former_checkpoint_paths=[cfg.experiment.resume_from_checkpoint.former.acc, cfg.experiment.resume_from_checkpoint.former.gyro],
            latter_checkpoint_paths=[],
            window_size=cfg.experiment.window_size,
            stride=cfg.experiment.window_stride.virtual,
            z_normalize=cfg.experiment.z_normalize,
            root="",
            virtual_frame_rate=cfg.experiment.virtual_frame_rate,
            acc_unit_in=cfg.experiment.sensor_units.acc,
            gyro_unit_in=cfg.experiment.sensor_units.gyro,
            acc_unit_out=cfg.experiment.sensor_units.acc,
            gyro_unit_out=cfg.experiment.sensor_units.gyro,
            placements=cfg.experiment.sensor_placements,
        )
        logger.info(f"Train dataset (Generated): {len(train_dataset_gen)} samples.")
        if "real_world" in train_datasets:
            train_dataset_gen.apply_distribution_params(train_datasets["real_world"].get_distribution_params())
        train_datasets["generated"] = train_dataset_gen
        dataset_names.append("Gen")
    
    if len(train_datasets.keys()) > 1:
        train_dataset = ConcatDataset(list(train_datasets.values()))
        logger.info(f"Train dataset: {len(train_dataset)} samples.")
    else:
        train_dataset = train_datasets[list(train_datasets.keys())[0]]


    val_dataset = RealWorldDataset(
        path=cfg.path.dataset.real_world,
        window_size=cfg.experiment.window_size,
        stride=cfg.experiment.window_size,
        z_normalize=cfg.experiment.z_normalize,
        virtual_frame_rate=cfg.experiment.virtual_frame_rate,
        acc_unit_in=cfg.experiment.sensor_units.acc,
        gyro_unit_in=cfg.experiment.sensor_units.gyro,
        acc_unit_out=cfg.experiment.sensor_units.acc,
        gyro_unit_out=cfg.experiment.sensor_units.gyro,
        placements=cfg.experiment.sensor_placements,
        subjects=cfg.dataset.split.subjects.val,
    )
    logger.info(f"Validation dataset: {len(val_dataset)} samples.")

    test_dataset = RealWorldDataset(
        path=cfg.path.dataset.real_world,
        window_size=cfg.experiment.window_size,
        stride=cfg.experiment.window_size,
        z_normalize=cfg.experiment.z_normalize,
        virtual_frame_rate=cfg.experiment.virtual_frame_rate,
        acc_unit_in=cfg.experiment.sensor_units.acc,
        gyro_unit_in=cfg.experiment.sensor_units.gyro,
        acc_unit_out=cfg.experiment.sensor_units.acc,
        gyro_unit_out=cfg.experiment.sensor_units.gyro,
        placements=cfg.experiment.sensor_placements,
        subjects=cfg.dataset.split.subjects.test,
    )
    logger.info(f"Test dataset: {len(test_dataset)} samples.")


    train_loader = DataLoader(train_dataset, batch_size=cfg.experiment.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.experiment.batch_size, collate_fn=collate_fn, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=cfg.experiment.batch_size, collate_fn=collate_fn, num_workers=4)

    model = create_model(cfg)

    callbacks = []
    checkpoint_callback = SchedulerFreeModelCheckpoint(
        monitor=cfg.experiment.early_stopping.monitor,
        dirpath=cfg.path.output.model,
        filename='{epoch}-{val_loss:.5f}-{val_f1:.5f}',
        save_top_k=1,
        mode=cfg.experiment.early_stopping.mode,
    )
    callbacks.append(checkpoint_callback)

    early_stop_callback = EarlyStopping(
        monitor=cfg.experiment.early_stopping.monitor,
        min_delta=cfg.experiment.early_stopping.min_delta,
        patience=cfg.experiment.early_stopping.patience,
        verbose=False,
        mode=cfg.experiment.early_stopping.mode
    )

    if not cfg.experiment.early_stopping.disabled:
        callbacks.append(early_stop_callback)

    loggers = []
    if cfg.logging.use_tensorboard:
        loggers.append(create_tensorboard_logger(cfg))
    if cfg.logging.use_wandb:
        dataset_name = "+".join(dataset_names)
        loggers.append(create_wandb_logger(OmegaConf.merge(cfg, {"dataset": {"name": dataset_name}})))

    trainer = Trainer(
        accelerator="gpu",
        devices=[int(CUDA_DEVICE_ID.split(":")[-1])],
        max_epochs=cfg.experiment.epochs.maximum,
        min_epochs=cfg.experiment.epochs.minimum,
        logger=loggers,
        callbacks=callbacks,
    )

    trainer.fit(model, train_loader, val_loader)

    if not test:
        return
    
    model = create_model(cfg, checkpoint_path=checkpoint_callback.best_model_path)
    trainer.test(model, test_loader)

    


def test(cfg: DictConfig):
    test_dataset = RealWorldDataset(
        path=cfg.path.dataset.real_world,
        window_size=cfg.experiment.window_size,
        stride=cfg.experiment.window_size,
        z_normalize=cfg.experiment.z_normalize,
        virtual_frame_rate=cfg.experiment.virtual_frame_rate,
        acc_unit_in=cfg.experiment.sensor_units.acc,
        gyro_unit_in=cfg.experiment.sensor_units.gyro,
        acc_unit_out=cfg.experiment.sensor_units.acc,
        gyro_unit_out=cfg.experiment.sensor_units.gyro,
        placements=cfg.experiment.sensor_placements,
        subjects=cfg.dataset.split.subjects.test,
    )
    logger.info(f"Test dataset: {len(test_dataset)} samples.")

    test_loader = DataLoader(test_dataset, batch_size=cfg.experiment.batch_size, collate_fn=collate_fn, num_workers=4)

    model = create_model(cfg, checkpoint_path=cfg.experiment.resume_from_checkpoint)

    trainer = Trainer(
        accelerator="gpu",
        devices=[int(CUDA_DEVICE_ID.split(":")[-1])],
    )

    trainer.test(model, test_loader)



@hydra.main(config_path="configs", config_name="run_har", version_base="1.1")
def main(cfg: DictConfig):
    if cfg.debug:
        cfg = OmegaConf.merge(cfg, cfg.debug_params)

    resolve_config(cfg)

    assert cfg.metadata.name is not None, "Experiment name must be specified."

    if cfg.experiment.mode == "train":
        train(cfg)
    elif cfg.experiment.mode == "train/test":
        train(cfg, test=True)
    elif cfg.experiment.mode == "test":
        test(cfg)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"An error occurred during the execution of the script: {e}")
        wandb.finish(exit_code=1)
        sys.exit(1)
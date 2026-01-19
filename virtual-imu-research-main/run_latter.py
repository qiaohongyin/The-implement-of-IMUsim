import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, DictConfig
import torch
from lightning.pytorch.trainer import Trainer
from lightning.pytorch.callbacks import EarlyStopping
import os
import re
from logging import getLogger

import wandb
import sys

from src.plmodules.schedule_free import SchedulerFreeModelCheckpoint
from src.plmodules.logger import create_tensorboard_logger, create_wandb_logger
from src.plmodules.gat import SensorForecastGATPL
from src.plmodules.update_hop_skip_sampler_callback import ScheduledUpdateHopSkipSamplerCallback
from src.data.datamodules.mig_har import MIGHARDatasetPL
from src.plot import plot_graph_from_data
from src.config_interactive_resolver import resolve_config
from src.gpu import get_available_devices

torch.set_float32_matmul_precision('high')

logger = getLogger(__name__)
CUDA_DEVICE_ID = get_available_devices()


def get_checkpoint_path(cfg: DictConfig):
    checkpoint_dir = f"{cfg.path.output.model}/{cfg.experiment.name}"
    checkpoint_paths = os.listdir(checkpoint_dir)
    val_losses = [float(re.findall(r"val_loss=(\d+\.\d+)", path)[0]) for path in checkpoint_paths]
    best_checkpoint = checkpoint_paths[val_losses.index(min(val_losses))]

    best_checkpoint_path = f"{checkpoint_dir}/{best_checkpoint}"
    return best_checkpoint_path


def train(cfg: DictConfig, test: bool = False):
    run_dir = HydraConfig.get().run.dir
    OmegaConf.save(cfg, f"{run_dir}/config.yaml", resolve=True)

    datamodule = MIGHARDatasetPL(cfg)

    model = SensorForecastGATPL(cfg, datamodule.train_dataset.z_norm_params)
    
    callbacks = []
    checkpoint_callback = SchedulerFreeModelCheckpoint(
        monitor=cfg.experiment.early_stopping.monitor,
        dirpath=cfg.path.output.model,
        filename='{epoch}-{val_loss:.5f}',
        save_top_k=1,
        mode=cfg.experiment.early_stopping.mode,
    )
    callbacks.append(checkpoint_callback)


    if not cfg.experiment.early_stopping.disabled:
        early_stop_callback = EarlyStopping(
            monitor=cfg.experiment.early_stopping.monitor,
            min_delta=cfg.experiment.early_stopping.min_delta,
            patience=cfg.experiment.early_stopping.patience,
            verbose=False,
            mode=cfg.experiment.early_stopping.mode
        )
        callbacks.append(early_stop_callback)

    if cfg.experiment.graph_sampler == "hop_skip_sampler":
        hop_skip_callback = ScheduledUpdateHopSkipSamplerCallback(
            train_loader=datamodule.train_dataloader(),
            val_loader=datamodule.val_dataloader(),
            epochs=[5, 10, 15, 20, 25, 30, 35, 40, 45], # TODO: implement this in config
            num_hops=[2, 3, 4, 5, 6, 7, 8, 9, 10],
            num_nodes=[8, 7, 6, 5, 4, 4, 3, 3, 3],
        )
        callbacks.append(hop_skip_callback)

    loggers = []
    if cfg.logging.use_tensorboard:
        loggers.append(create_tensorboard_logger(cfg))
    if cfg.logging.use_wandb:
        loggers.append(create_wandb_logger(cfg))

    # plot first 5 graphs
    for i, batch in enumerate(datamodule.train_dataloader()):
        if i > 5:
            break
        logger.info(f"Plotting #{i} graph in train dataloader")
        plot_graph_from_data(cfg, batch, f"{cfg.path.output.figures}/graph/train/graph_{i}.png")

    for i, batch in enumerate(datamodule.test_dataloader()):
        if i > 5:
            break
        logger.info(f"Plotting #{i} graph in test dataloader")
        plot_graph_from_data(cfg, batch, f"{cfg.path.output.figures}/graph/test/graph_{i}.png")


    trainer = Trainer(
        accelerator="gpu",
        devices=[int(CUDA_DEVICE_ID.split(":")[-1])],
        max_epochs=cfg.experiment.epochs.maximum,
        min_epochs=cfg.experiment.epochs.minimum,
        logger=loggers,
        callbacks=callbacks,
    )

    if cfg.experiment.resume_from_checkpoint is not None:
        if cfg.experiment.resume_from_checkpoint == "best":
            best_checkpoint_path = get_checkpoint_path(cfg)
        else:
            best_checkpoint_path = cfg.experiment.resume_from_checkpoint
        logger.info(f"Resuming from checkpoint: {best_checkpoint_path}")
        trainer.fit(model, datamodule, ckpt_path=best_checkpoint_path)
    else:
        trainer.fit(model, datamodule)

    logger.info("Finish training!")

    if not test:
        return
    
    logger.info("Start testing!")
    model = SensorForecastGATPL.load_from_checkpoint(
        checkpoint_callback.best_model_path, 
        cfg=cfg,
        z_norm_params=datamodule.train_dataset.z_norm_params,
    #     distribution_params_val=datamodule.val_dataset.get_distribution_params(),
    #     distribution_params_test=datamodule.test_dataset.get_distribution_params(),
    )
    trainer.test(model, datamodule)
    logger.info("Finish testing!")

    return


def test(cfg: DictConfig):
    run_dir = HydraConfig.get().run.dir
    OmegaConf.save(cfg, f"{run_dir}/config.yaml", resolve=True)
    
    checkpoint_path = cfg.experiment.resume_from_checkpoint

    exp_name = checkpoint_path.split("/")[-2]
    original_cfg_path = f"{cfg.path.output.root}/exp-latter/{exp_name}/hydra/config.yaml"
    logger.info(f"Loading former config from {original_cfg_path}")
    original_cfg = OmegaConf.load(original_cfg_path)

    datamodule = MIGHARDatasetPL(original_cfg)

    loggers = []
    if cfg.logging.use_wandb:
        loggers.append(create_wandb_logger(cfg))
    
    trainer = Trainer(
        accelerator="gpu",
        devices=[int(CUDA_DEVICE_ID.split(":")[-1])],
        logger=loggers,
        enable_checkpointing=False,
    )

    logger.info(f"Resuming from checkpoint: {checkpoint_path}")

    model = SensorForecastGATPL.load_from_checkpoint(
        checkpoint_path, 
        cfg=original_cfg,
        z_norm_params=datamodule.train_dataset.z_norm_params,
        # distribution_params_val=datamodule.val_dataset.get_distribution_params(),
        # distribution_params_test=datamodule.test_dataset.get_distribution_params(),
    )

    trainer.test(model, datamodule)

    logger.info("Finish testing!")



@hydra.main(config_path="configs", config_name="run_latter", version_base="1.1")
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
    elif cfg.experiment.mode == "sweep":
        raise NotImplementedError("Sweep is not implemented yet.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"An error occurred during the execution of the script: {e}")
        wandb.finish(exit_code=1)
        sys.exit(1)
import torch
from lightning.pytorch.trainer import Trainer
from lightning.pytorch.callbacks import EarlyStopping
from src.plmodules.schedule_free import SchedulerFreeModelCheckpoint

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, DictConfig
from logging import getLogger

import wandb
import sys

from src.plmodules.logger import create_tensorboard_logger, create_wandb_logger, get_run_name, get_run_tags, WANDB_PROJECT_NAME
from src.plmodules.dclsa import DCLSAPL
from src.data.datamodules.total_capture import TotalCaptureDataModule
from src.config_interactive_resolver import resolve_config
from src.gpu import get_available_devices

torch.set_float32_matmul_precision('high')

logger = getLogger(__name__)
CUDA_DEVICE_ID = get_available_devices()


def get_monitor_metric_name(cfg: DictConfig):
    if cfg.model.output.acc and cfg.model.output.gyro:
        return "val_RMSE/sum"
    elif cfg.model.output.acc:
        return "val_RMSE/acc"
    elif cfg.model.output.gyro:
        return "val_RMSE/gyro"
    else:
        raise ValueError("At least one of acc or gyro must be enabled.")

def train(cfg: DictConfig, test: bool = False):
    run_dir = HydraConfig.get().run.dir
    OmegaConf.save(cfg, f"{run_dir}/config.yaml", resolve=True)

    datamodule = TotalCaptureDataModule(cfg)

    model = DCLSAPL(
        cfg=cfg, 
        z_norm_params=datamodule.train_dataset.z_norm_params,
        distribution_params_val=datamodule.val_dataset.get_distribution_params(),
        distribution_params_test=datamodule.test_dataset.get_distribution_params(),
    )
    
    callbacks = []
    checkpoint_callback = SchedulerFreeModelCheckpoint(
        monitor=get_monitor_metric_name(cfg),
        dirpath=cfg.path.output.model,
        filename='{epoch}-{val_loss:.5f}',
        save_top_k=1,
        mode=cfg.experiment.early_stopping.mode,
    )
    callbacks.append(checkpoint_callback)

    early_stop_callback = EarlyStopping(
        monitor=get_monitor_metric_name(cfg),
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
        loggers.append(create_wandb_logger(cfg))

    trainer = Trainer(
        accelerator="gpu",
        devices=[int(CUDA_DEVICE_ID.split(":")[-1])],
        max_epochs=cfg.experiment.epochs.maximum,
        min_epochs=cfg.experiment.epochs.minimum,
        logger=loggers,
        callbacks=callbacks,
    )

    if cfg.experiment.resume_from_checkpoint is not None:
        checkpoint_path = cfg.experiment.resume_from_checkpoint
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        trainer.fit(model, datamodule, ckpt_path=checkpoint_path)
    else:
        trainer.fit(model, datamodule)

    logger.info("Finish training!")

    if not test:
        return
    
    logger.info("Start testing!")
    model = DCLSAPL.load_from_checkpoint(
        checkpoint_callback.best_model_path, 
        cfg=cfg, 
        z_norm_params=datamodule.train_dataset.z_norm_params,
        distribution_params_val=datamodule.val_dataset.get_distribution_params(),
        distribution_params_test=datamodule.test_dataset.get_distribution_params(),
    )
    trainer.test(model, datamodule)
    logger.info("Finish testing!")

    return


def test(cfg: DictConfig):
    run_dir = HydraConfig.get().run.dir
    OmegaConf.save(cfg, f"{run_dir}/config.yaml", resolve=True)

    checkpoint_path = cfg.experiment.resume_from_checkpoint

    exp_name = checkpoint_path.split("/")[-2]
    former_cfg_path = f"{cfg.path.output.root}/exp-former/{exp_name}/hydra/config.yaml"
    logger.info(f"Loading former config from {former_cfg_path}")
    cfg_former = OmegaConf.load(former_cfg_path)

    datamodule = TotalCaptureDataModule(cfg_former)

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
    
    model = DCLSAPL.load_from_checkpoint(
        checkpoint_path, 
        cfg=cfg_former, 
        z_norm_params=datamodule.train_dataset.z_norm_params,
        distribution_params_val=datamodule.val_dataset.get_distribution_params(),
        distribution_params_test=datamodule.test_dataset.get_distribution_params(),
    )

    trainer.test(model, datamodule)

    logger.info("Finish testing!")



def sweep(cfg: DictConfig):
    sweep_config = OmegaConf.to_container(cfg.sweep.configs, resolve=True)
    if cfg.sweep.id is None:
        sweep_id = wandb.sweep(sweep_config, project=WANDB_PROJECT_NAME)  # type: ignore
    else:
        sweep_id = cfg.sweep.id

    def wrapper(cfg: DictConfig):
        run = wandb.init(project=WANDB_PROJECT_NAME)
        config = wandb.config
        dotlist = [f"{k}={v}" for k, v in config.items()]
        sweep_params = OmegaConf.from_dotlist(dotlist)
        cfg = OmegaConf.merge(cfg, sweep_params)

        run.name = get_run_name(cfg)
        run.tags = ["sweep", *get_run_tags(cfg)]
        run.config.update(OmegaConf.to_container(cfg, resolve=True))

        try:
            train(cfg, test=True)
        except Exception as e:
            logger.exception(f"An error occurred during the execution of the script: {e}")
            wandb.finish(exit_code=1)
            sys.exit(1)
        
    wandb.agent(sweep_id, function=lambda: wrapper(cfg), project=WANDB_PROJECT_NAME, count=1)

@hydra.main(config_path="configs", config_name="run_former", version_base="1.1")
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
        sweep(cfg)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"An error occurred during the execution of the script: {e}")
        wandb.finish(exit_code=1)
        sys.exit(1)
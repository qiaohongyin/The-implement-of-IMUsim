from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from omegaconf import OmegaConf, DictConfig


WANDB_PROJECT_NAME = "virtual-imu"


def get_run_name(cfg: DictConfig) -> str:
    run_name = f"{cfg.metadata.name}-{cfg.metadata.timestamp}_{cfg.env.hostname}"
    return run_name


def get_run_tags(cfg: DictConfig) -> list[str]:
    tags = [
        cfg.metadata.name,
        cfg.model.name,
        cfg.dataset.name,
        *(["debug"] if cfg.debug else []),
    ]
    return tags

def create_tensorboard_logger(cfg: DictConfig):
    tb_logger = TensorBoardLogger(
        save_dir=cfg.path.output.logs.tensorboard,
        name=cfg.metadata.name,
        version=f"{cfg.metadata.timestamp}_{cfg.env.hostname}",
    )
    return tb_logger


def create_wandb_logger(cfg: DictConfig):
    wandb_logger = WandbLogger(
        project=WANDB_PROJECT_NAME,
        name=get_run_name(cfg),
        save_dir=cfg.path.output.logs.wandb,
        tags=get_run_tags(cfg),
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    return wandb_logger
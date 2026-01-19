from omegaconf import DictConfig

from logging import getLogger
from src.models.dclsa import DCLSA, FormerInputConfig, FormerOutputConfig
from src.plmodules.former_base import FormerBasePL
from src.utils.get_rotation_dim import get_rotation_dim

system_logger = getLogger(__name__)

class DCLSAPL(FormerBasePL):
    def __init__(
            self, 
            cfg: DictConfig, 
            z_norm_params: dict = {},
            distribution_params_val: dict = {},
            distribution_params_test: dict = {},
        ):
        super().__init__(cfg, z_norm_params, distribution_params_val, distribution_params_test)


    def create_model(self, cfg: DictConfig):
        rotation_dim = get_rotation_dim(cfg.experiment.rotation_format)

        return DCLSA(
            input_config=FormerInputConfig.from_config(cfg),
            output_config=FormerOutputConfig.from_config(cfg),
            rotation_dim=rotation_dim,
            conv_kernel_size=cfg.model.conv_kernel_size,
            conv_channels=cfg.model.conv_channels,
            lstm_layers=cfg.model.lstm_layers,
            bidirectional=cfg.model.bidirectional,
            dropout=cfg.model.dropout,
            attention_heads=cfg.model.attention_heads,
            linear_channels=cfg.model.linear_channels,
            skip_connection=cfg.model.skip_connection,
        )

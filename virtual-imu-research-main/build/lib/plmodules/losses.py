import torch.nn as nn
from omegaconf import DictConfig

from typing import Literal


from ..loss.losses import RMSELoss, STFTLossXYZ, MultiResolutionSTFTLossXYZ


def create_criterion(loss_fn: Literal["MAE", "MSE", "RMSE", "STFT", "MultiResSTFT" "Huber"], cfg: DictConfig) -> nn.Module:
    if loss_fn == "MAE":
        return nn.L1Loss()
    elif loss_fn == "MSE":
        return nn.MSELoss()
    elif loss_fn == "RMSE":
        return RMSELoss()
    elif loss_fn == "STFT":
        return STFTLossXYZ(
            fft_size=cfg.experiment.stft_params.fft_size,
            shift_size=cfg.experiment.stft_params.shift_size,
            win_length=cfg.experiment.stft_params.win_length,
            sc_weight=cfg.experiment.loss_weights.stft.spectral, 
            mag_weight=cfg.experiment.loss_weights.stft.magnitude,
        )
    elif loss_fn == "MultiResSTFT":
        return MultiResolutionSTFTLossXYZ(
            fft_sizes=cfg.experiment.stft_params.fft_sizes,
            shift_sizes=cfg.experiment.stft_params.shift_sizes,
            win_lengths=cfg.experiment.stft_params.win_lengths,
            sc_weight=cfg.experiment.loss_weights.stft.spectral, 
            mag_weight=cfg.experiment.loss_weights.stft.magnitude,
        )
    elif loss_fn == "Huber":
        return nn.HuberLoss()
    else:
        raise ValueError(f"Unknown loss function: {loss_fn}")
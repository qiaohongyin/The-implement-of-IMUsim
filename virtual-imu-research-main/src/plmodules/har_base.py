import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.functional import accuracy as accuracy_score
from torchmetrics.functional.classification import multiclass_f1_score
from torchmetrics.classification import MulticlassConfusionMatrix
import matplotlib.pyplot as plt
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from wandb import Table, Image
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from dataclasses import dataclass

from typing import get_args
from logging import getLogger

from ..data.real_world import REAL_WORLD_LABELS
from ..models.dcl_har import DeepConvLSTM, DeepConvLSTMSelfAttn
from .schedule_free import SchedulerFreeLightningModule

system_logger = getLogger(__name__)


class HARBasePL(SchedulerFreeLightningModule):
    def __init__(
            self, 
            cfg: DictConfig, 
        ):
        super().__init__()

        self.num_sensors = len(cfg.experiment.sensor_placements)
        if cfg.dataset.name == "RealWorld":
            self.classes: list[str] = list(get_args(REAL_WORLD_LABELS))
        else:
            raise ValueError(f"Unknown dataset name: {cfg.dataset.name}")

        self.num_classes = len(self.classes)

        self.model = self.create_model()

        self.criterion = self.init_criterion()

        self.val_outputs = []
        self.val_targets = []

        self.test_outputs = []
        self.test_targets = []


    def create_model(self):
        raise NotImplementedError


    def forward(self, x):
        return self.model(x)


    def init_criterion(self):
        criterion = torch.nn.CrossEntropyLoss()
        return criterion


    def calc_accuracy(self, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Returns accuracy score.

        Args:
            y (torch.Tensor): logit tensor. shape=(BATCH, CLASS, TIME), dtype=torch.float
            t (torch.Tensor): target tensor. shape=(BATCH, TIME), dtype=torch.long

        Returns:
            torch.Tensor: _description_
        """
        preds = F.softmax(y, dim=1)
        (batch_size, num_classes, window_size) = preds.size()
        preds_flat = preds.permute(1, 0, 2).reshape(
            num_classes, batch_size * window_size
        )
        t_flat = t.reshape(-1)

        # FIXME: I want to use macro average score.
        # ignore_index = num_classes - 1
        acc = accuracy_score(
            preds_flat.transpose(0, 1),
            t_flat,
            task="multiclass",
            average="weighted",
            num_classes=num_classes,
            # ignore_index=ignore_index,
        )
        return acc


    def training_step(self, batch, batch_idx):
        x = batch["x"] # (B, C, T, 1)
        t = batch["t"] # (B, T)

        y_hat = self(x) # (B, N_CLASSES, T, 1)
        y_hat = y_hat.squeeze(3) # (B, N_CLASSES, T)
        acc = self.calc_accuracy(y_hat[:, :, -1:], t[:, -1:])
        
        loss = self.criterion(y_hat[:, :, -1], t[:, -1])

        self.log("train_loss", loss)
        self.log("train_acc", acc)
        return loss
    

    def validation_step(self, batch, batch_idx):
        x = batch["x"] # (B, C, T, 1)
        t = batch["t"] # (B, T)

        y_hat = self(x) # (B, N_CLASSES, T, 1)
        y_hat = y_hat.squeeze(3) # (B, N_CLASSES, T)

        acc = self.calc_accuracy(y_hat[:, :, -1:], t[:, -1:])
        
        loss = self.criterion(y_hat[:, :, -1], t[:, -1])

        self.val_outputs.append(y_hat)
        self.val_targets.append(t)

        self.log("val_loss", loss)
        self.log("val_acc", acc)
        return loss


    def on_validation_epoch_end(self) -> None:
        val_outputs = torch.cat(self.val_outputs, dim=0) # (B, N_CLASSES, T)
        val_targets = torch.cat(self.val_targets, dim=0) # (B, T)
        val_outputs = val_outputs[:, :, -1:] # (B, N_CLASSES, 1)
        val_targets = val_targets[:, -1:] # (B, 1)
        self.val_outputs = []
        self.val_targets = []
    
        batch_size = val_outputs.size(0)
        num_classes = val_outputs.size(1)
        window_size = val_outputs.size(2)

        val_outputs = val_outputs.permute(0, 2, 1).reshape(batch_size * window_size, -1) # (B * T, N_CLASSES)
        val_targets = val_targets.reshape(-1) # (B * T)

        # calc macro f1 score
        f1_score = multiclass_f1_score(val_outputs, val_targets, num_classes=num_classes, average="macro")
        self.log("val_f1", f1_score)


    def test_step(self, batch, batch_idx):
        x = batch["x"] # (B, C, T, 1)
        t = batch["t"] # (B, T)

        y_hat = self(x) # (B, N_CLASSES, T, 1)
        y_hat = y_hat.squeeze(3) # (B, N_CLASSES, T)

        loss = self.criterion(y_hat[:, :, -1], t[:, -1])

        acc = self.calc_accuracy(y_hat[:, :, -1:], t[:, -1:])

        self.test_outputs.append(y_hat)
        self.test_targets.append(t)

        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss
    

    def on_test_epoch_end(self) -> None:
        test_outputs = torch.cat(self.test_outputs, dim=0) # (B, N_CLASSES, T)
        test_targets = torch.cat(self.test_targets, dim=0) # (B, T)
        test_outputs = test_outputs[:, :, -1:] # (B, N_CLASSES, 1)
        test_targets = test_targets[:, -1:] # (B, 1)
        self.test_outputs = []
        self.test_targets = []

        batch_size = test_outputs.size(0)
        num_classes = test_outputs.size(1)
        window_size = test_outputs.size(2)

        test_outputs = test_outputs.permute(0, 2, 1).reshape(batch_size * window_size, -1) # (B * T, N_CLASSES)
        test_targets = test_targets.reshape(-1) # (B * T)

        # calc macro f1 score
        f1_score = multiclass_f1_score(test_outputs, test_targets, num_classes=num_classes, average="macro")
        self.log("test_f1", f1_score)

        metric = MulticlassConfusionMatrix(num_classes=num_classes).to(self.device)
        metric.update(test_outputs, test_targets)
        fig1, ax1 = metric.plot(cmap="Purples", labels=self.classes)

        metric_norm = MulticlassConfusionMatrix(num_classes=num_classes, normalize="true").to(self.device)
        metric_norm.update(test_outputs, test_targets)
        fig2, ax2 = metric_norm.plot(cmap="Purples", labels=self.classes)

        confusion_matrix = metric.compute().cpu().numpy()
        matrix_df = pd.DataFrame(confusion_matrix, index=self.classes, columns=self.classes)

        for logger in self.loggers:
            if isinstance(logger, TensorBoardLogger):
                pass
            elif isinstance(logger, WandbLogger):
                logger.experiment.log({"confusion_matrix/num": Image(fig1, caption="Confusion Matrix")})
                logger.experiment.log({"confusion_matrix/normalized": Image(fig2, caption="Confusion Matrix (Normalized)")})
                logger.experiment.log({"confusion_matrix/table": Table(dataframe=matrix_df.reset_index())})

        


class DCLHAR(HARBasePL):
    def create_model(self):
        model = DeepConvLSTM(
            in_ch=self.num_sensors * 6, # acc + gyro
            num_classes=self.num_classes,
        )
        return model
    

class DCLSAHAR(HARBasePL):
    def create_model(self):
        model = DeepConvLSTMSelfAttn(
            in_ch=self.num_sensors * 6, # acc + gyro
            num_classes=self.num_classes,
            num_attn_heads=4,
        )
        return model
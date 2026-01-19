import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from wandb import Table, Image
from omegaconf import DictConfig, OmegaConf
import pandas as pd
from dataclasses import dataclass

from logging import getLogger

from .schedule_free import SchedulerFreeLightningModule
from .losses import create_criterion
from ..plot import plot_real_vs_virtual_each_axis
from ..utils.transform_distribution import apply_transform_distribution_xyz

system_logger = getLogger(__name__)


@dataclass
class FormerInputConfig:
    acc: int = 1
    gyro: int = 1
    joint_rotation: int = 0
    trajectory_pos: int = 0
    trajectory_rot: int = 0
    relative_pos: int = 0
    root_translation: bool = False
    ground_distance: bool = False

    @staticmethod
    def from_config(cfg: DictConfig):
        return FormerInputConfig(
            acc=int(cfg.model.input.acc),
            gyro=int(cfg.model.input.gyro),
            joint_rotation=int(cfg.model.input.joint_rotation),
            trajectory_pos=int(cfg.model.input.trajectory_pos),
            trajectory_rot=int(cfg.model.input.trajectory_rot),
            relative_pos=int(cfg.model.input.get("relative_pos", 0)),
            root_translation=cfg.model.input.get("root_translation", False),
            ground_distance=cfg.model.input.get("ground_distance", False),
        )

@dataclass
class FormerOutputConfig:
    acc: int = 1
    gyro: int = 1

    @staticmethod
    def from_config(cfg: DictConfig):
        return FormerOutputConfig(
            acc=int(cfg.model.output.acc),
            gyro=int(cfg.model.output.gyro),
        )


class FormerBasePL(SchedulerFreeLightningModule):
    def __init__(
            self, 
            cfg: DictConfig, 
            z_norm_params: dict = {},
            distribution_params_val: dict = {},
            distribution_params_test: dict = {},
        ):
        super().__init__()

        self.prediction_type = cfg.experiment.prediction_type

        self.predict_multiple_sensors = max(cfg.model.output.acc, cfg.model.output.gyro) > 1
        self.sensor_count = cfg.dataset.sensors.count if self.predict_multiple_sensors else 1

        self.window_size = cfg.experiment.window_size

        self.input_config = FormerInputConfig.from_config(cfg)
        self.output_config = FormerOutputConfig.from_config(cfg)

        self.lr = cfg.experiment.lr
        self.weight_decay = cfg.experiment.weight_decay
        
        if len(cfg.dataset.split.get("sensors", {}).get("test", [])) > 0:
            self.placements_for_test = OmegaConf.to_container(cfg.dataset.split.sensors.test, resolve=True)
        else:
            self.placements_for_test = list(cfg.dataset.sensors.placements.keys())

        self.model = self.create_model(cfg)

        criterion_names = cfg.experiment.loss_func.split("+")
        self.criterions: dict[str, nn.Module] = {loss_fn: create_criterion(loss_fn, cfg) for loss_fn in criterion_names}
        self.loss_alpha = cfg.experiment.loss_weights.alpha

        self.is_normalized = cfg.experiment.z_normalize
        self.z_norm_params = z_norm_params
        self.distribution_params_val = distribution_params_val
        self.distribution_params_test = distribution_params_test
        self.acc_unit = cfg.experiment.sensor_units.acc
        self.gyro_unit = cfg.experiment.sensor_units.gyro

        self.validation_outputs: list[dict[str, np.ndarray]] = []
        self.test_outputs: list[dict[str, np.ndarray]] = []

        self.save_fig_dir = cfg.path.output.figures


    def setup(self, stage):
        for criterion in self.criterions.values():
            criterion.to(self.device)

        self.z_norm_params = {k: torch.tensor(v, device=self.device) for k, v in self.z_norm_params.items()}

        return super().setup(stage)


    def create_model(self, cfg: DictConfig) -> nn.Module:
        raise NotImplementedError
    

    def calculate_loss(
            self, 
            real_acc: torch.Tensor, 
            real_gyro: torch.Tensor, 
            output_acc: torch.Tensor | None, 
            output_gyro: torch.Tensor | None,
            prefix: str = "loss"
        ) -> dict[str, torch.Tensor]:
        """
        Calculate loss for sensor data (acc and gyro)

        Args:
            real_acc: (batch_size, window_size, feature_dim)
            real_gyro: (batch_size, window_size, feature_dim)
            output_acc: (batch_size, window_size, feature_dim)
            output_gyro: (batch_size, window_size, feature_dim)

        Returns:
            losses: dict of losses

        """
        acc_loss_sum, gyro_loss_sum = 0, 0
        use_acc, use_gyro = output_acc is not None, output_gyro is not None
        losses = {}
        
        if use_acc:
            for fn_name, criterion in self.criterions.items():
                acc_loss = criterion(output_acc, real_acc)
                losses[f"{prefix}/acc_{fn_name}"] = acc_loss
                acc_loss_sum += acc_loss
            losses[f"{prefix}/acc"] = acc_loss_sum

        if use_gyro:
            for fn_name, criterion in self.criterions.items():
                gyro_loss = criterion(output_gyro, real_gyro)
                losses[f"{prefix}/gyro_{fn_name}"] = gyro_loss
                gyro_loss_sum += gyro_loss
            losses[f"{prefix}/gyro"] = gyro_loss_sum

        losses[prefix] = self.loss_alpha * acc_loss_sum + (1 - self.loss_alpha) * gyro_loss_sum
        return losses



    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        predicted = self.model(batch)
        output = { **batch }
        if self.output_config.acc > 0:
            output_acc = predicted["acc"] # (batch_size, window_size, n_sensors, 3)

            if self.prediction_type == "residual" and self.input_config.acc > 0:
                output_acc = batch["virtual_acc"] + output_acc
            
            output["output_acc"] = output_acc
        
        if self.output_config.gyro > 0:
            output_gyro = predicted["gyro"] # (batch_size, window_size, n_sensors, 3)

            if self.prediction_type == "residual" and self.input_config.gyro > 0:
                output_gyro = batch["virtual_gyro"] + output_gyro
            
            output["output_gyro"] = output_gyro

        return output
    

    def denormalize(self, output: dict[str, np.ndarray]) -> dict[str, np.ndarray]:        
        real_acc_mean = self.z_norm_params["real_acc_mean"]
        real_acc_std = self.z_norm_params["real_acc_std"]
        real_gyro_mean = self.z_norm_params["real_gyro_mean"]
        real_gyro_std = self.z_norm_params["real_gyro_std"]
        virtual_acc_mean = self.z_norm_params["virtual_acc_mean"]
        virtual_acc_std = self.z_norm_params["virtual_acc_std"]
        virtual_gyro_mean = self.z_norm_params["virtual_gyro_mean"]
        virtual_gyro_std = self.z_norm_params["virtual_gyro_std"]

        denormalized_output = {
            **output,
            "real_acc": output["real_acc"] * real_acc_std + real_acc_mean,
            "real_gyro": output["real_gyro"] * real_gyro_std + real_gyro_mean,
            "virtual_acc": output["virtual_acc"] * virtual_acc_std + virtual_acc_mean,
            "virtual_gyro": output["virtual_gyro"] * virtual_gyro_std + virtual_gyro_mean,
            **({"output_acc": output["output_acc"] * real_acc_std + real_acc_mean} if "output_acc" in output else {}),
            **({"output_gyro": output["output_gyro"] * real_gyro_std + real_gyro_mean} if "output_gyro" in output else {}),
        }

        return denormalized_output


    def training_step(self, batch, batch_idx):

        output: dict = self(batch)

        losses = self.calculate_loss(output["real_acc"], output["real_gyro"], output.get("output_acc"), output.get("output_gyro"), prefix="train_loss")

        for k, v in losses.items():
            self.log(k, v)

        return losses["train_loss"]


    def validation_step(self, batch, batch_idx):
        
        output = self(batch)

        losses = self.calculate_loss(
            output["real_acc"], output["real_gyro"], output.get("output_acc"), output.get("output_gyro"), prefix="val_loss"
        )

        for k, v in losses.items():
            self.log(k, v)

        if self.is_normalized:
            output = self.denormalize(output)

        placement_idx = None if self.predict_multiple_sensors else output["placement_idx"]
        self.validation_outputs.append({
            "real_acc": output["real_acc"].cpu().numpy(),
            "real_gyro": output["real_gyro"].cpu().numpy(),
            "virtual_acc": output["virtual_acc"].cpu().numpy(),
            "virtual_gyro": output["virtual_gyro"].cpu().numpy(),
            **({"output_acc": output["output_acc"].cpu().numpy()} if "output_acc" in output else {}),
            **({"output_gyro": output["output_gyro"].cpu().numpy()} if "output_gyro" in output else {}),
            "placement_idx": placement_idx.cpu().numpy() if placement_idx is not None else None,
        })

        return losses["val_loss"]
    

    def on_validation_epoch_end(self) -> None:
        outputs = concat_outputs(self.validation_outputs)
        outputs = apply_distribution_params(outputs, self.distribution_params_val, self.predict_multiple_sensors)
        val_rmse_df = get_test_rmse_df(outputs, self.predict_multiple_sensors, self.placements_for_test)

        if self.output_config.acc > 0:
            self.log("val_RMSE/acc", val_rmse_df["acc-predicted"]["all"])
            self.log("val_RMSE/acc_transformed", val_rmse_df["acc-predicted-transformed"]["all"])
        if self.output_config.gyro > 0:
            self.log("val_RMSE/gyro", val_rmse_df["gyro-predicted"]["all"])
            self.log("val_RMSE/gyro_transformed", val_rmse_df["gyro-predicted-transformed"]["all"])
        if self.output_config.acc > 0 and self.output_config.gyro > 0:
            self.log("val_RMSE/sum", val_rmse_df["acc-predicted"]["all"] + val_rmse_df["gyro-predicted"]["all"])
            self.log("val_RMSE/sum_transformed", val_rmse_df["acc-predicted-transformed"]["all"] + val_rmse_df["gyro-predicted-transformed"]["all"])

        # free memory of `self.validation_outputs`
        for output in self.validation_outputs:
            for k, v in output.items():
                del v
        self.validation_outputs = []

    
    def test_step(self, batch, batch_idx):
            
        output = self(batch)

        losses = self.calculate_loss(
            output["real_acc"], output["real_gyro"], output.get("output_acc"), output.get("output_gyro"), prefix="test_loss"
        )

        for k, v in losses.items():
            self.log(k, v)

        if self.is_normalized:
            output = self.denormalize(output)

        placement_idx = None if self.predict_multiple_sensors else output["placement_idx"]
        self.test_outputs.append({
            "real_acc": output["real_acc"].cpu().numpy(),
            "real_gyro": output["real_gyro"].cpu().numpy(),
            "virtual_acc": output["virtual_acc"].cpu().numpy(),
            "virtual_gyro": output["virtual_gyro"].cpu().numpy(),
            **({"output_acc": output["output_acc"].cpu().numpy()} if "output_acc" in output else {}),
            **({"output_gyro": output["output_gyro"].cpu().numpy()} if "output_gyro" in output else {}),
            "placement_idx": placement_idx.cpu().numpy() if placement_idx is not None else None,
        })

        return losses["test_loss"]

    
    def on_test_epoch_end(self) -> None:
        system_logger.info("Test epoch end")
        system_logger.info("RMSE calculating...")

        outputs = concat_outputs(self.test_outputs)
        outputs = apply_distribution_params(outputs, self.distribution_params_test, self.predict_multiple_sensors)
        test_rmse_df = get_test_rmse_df(outputs, self.predict_multiple_sensors, self.placements_for_test)

        if self.output_config.acc > 0:
            self.log("test_RMSE/acc", test_rmse_df["acc-predicted"]["all"])
            self.log("test_RMSE/acc_transformed", test_rmse_df["acc-predicted-transformed"]["all"])
        if self.output_config.gyro > 0:
            self.log("test_RMSE/gyro", test_rmse_df["gyro-predicted"]["all"])
            self.log("test_RMSE/gyro_transformed", test_rmse_df["gyro-predicted-transformed"]["all"])
        if self.output_config.acc > 0 and self.output_config.gyro > 0:
            self.log("test_RMSE/sum", test_rmse_df["acc-predicted"]["all"] + test_rmse_df["gyro-predicted"]["all"])
            self.log("test_RMSE/sum_transformed", test_rmse_df["acc-predicted-transformed"]["all"] + test_rmse_df["gyro-predicted-transformed"]["all"])
        
        for logger in self.loggers:
            if isinstance(logger, TensorBoardLogger):
                headers = []
                if self.output_config.acc > 0:
                    headers.append(f"Acc [{self.acc_unit}]")
                if self.output_config.gyro > 0:
                    headers.append(f"Gyro [{self.gyro_unit}]")
                markdown_header = ", ".join(headers) + "\n\n"
                logger.experiment.add_text(f"RMSE", markdown_header + test_rmse_df.to_markdown(), global_step=self.global_step)
            elif isinstance(logger, WandbLogger):
                logger.experiment.log({f"RMSE": Table(dataframe=test_rmse_df)}, step=self.global_step)

        system_logger.info("Prediction plots rendering...")

        figs, paths = plot_n_outputs(self.test_outputs, self.predict_multiple_sensors, self.placements_for_test, num_plots=10, save_dir=self.save_fig_dir)
        for logger in self.loggers:
            if isinstance(logger, TensorBoardLogger):
                for i, fig in enumerate(figs):
                    logger.experiment.add_figure(f"prediction_plots/#{i}", fig, global_step=self.global_step)
            elif isinstance(logger, WandbLogger):
                for i, path in enumerate(paths):
                    logger.experiment.log({f"prediction_plots/#{i}": Image(path, caption=f"Prediction plot {i}")}, step=self.global_step)

        system_logger.info("All done!")



def calculate_RMSE(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """ Calculate RMSE for tensors

    Args:
        y_true: (batch_size, window_size, n_sensors, 3)
        y_pred: (batch_size, window_size, n_sensors, 3)

    Returns:
        RMSE: float
    """

    return torch.sqrt(torch.mean((y_true - y_pred) ** 2))


def calculate_RMSE_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """ Calculate RMSE for numpy arrays

    Args:
        y_true: (n_samples, window_size, n_sensors, 3)
        y_pred: (n_samples, window_size, n_sensors, 3)

    Returns:
        RMSE: float
    """

    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def concat_outputs(outputs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    use_acc = "output_acc" in outputs[0]
    use_gyro = "output_gyro" in outputs[0]
    has_placement_idx = "placement_idx" in outputs[0]

    real_acc = np.concatenate([x["real_acc"] for x in outputs], axis=0) # (n_samples, window_size, n_sensors, 3)
    real_gyro = np.concatenate([x["real_gyro"] for x in outputs], axis=0)
    virtual_acc = np.concatenate([x["virtual_acc"] for x in outputs], axis=0)
    virtual_gyro = np.concatenate([x["virtual_gyro"] for x in outputs], axis=0)
    
    if use_acc:
        output_acc = np.concatenate([x["output_acc"] for x in outputs], axis=0)
    if use_gyro:
        output_gyro = np.concatenate([x["output_gyro"] for x in outputs], axis=0)

    return {
        "real_acc": real_acc,
        "real_gyro": real_gyro,
        "virtual_acc": virtual_acc,
        "virtual_gyro": virtual_gyro,
        **({"output_acc": output_acc} if use_acc else {}),
        **({"output_gyro": output_gyro} if use_gyro else {}),
        **({"placement_idx": np.concatenate([x["placement_idx"] for x in outputs], axis=0)} if has_placement_idx else {}),
    }


def apply_distribution_params(
        outputs: dict[str, np.ndarray],
        distribution_params: dict[str, np.ndarray],
        predict_multiple_sensors: bool,
    ) -> dict[str, np.ndarray]:

    for modal in ["acc", "gyro"]:
        output_key = f"output_{modal}"

        if not output_key in outputs or not modal in distribution_params:
            continue
            
        output_signal = outputs[output_key].copy() # (n_samples, window_size, n_sensors, 3)
        window_size = output_signal.shape[1]
        n_sensors = distribution_params[modal].shape[0]

        if predict_multiple_sensors:
            for p in range(n_sensors):
                output_signal_p = output_signal[:, :, p].reshape(-1, 3) # (n_samples * window_size, 3)
                output_signal_p = apply_transform_distribution_xyz(output_signal_p, distribution_params[modal][p])
                output_signal[:, :, p] = output_signal_p.reshape(-1, window_size, 3)
        else:
            placement_idx = outputs["placement_idx"] # (n_samples, )
            for p in range(n_sensors):
                mask = placement_idx == p # (n_samples, )
                output_signal_p = output_signal[mask].reshape(-1, 3) # (n_samples * window_size, 3)
                output_signal_p = apply_transform_distribution_xyz(output_signal_p, distribution_params[modal][p])
                output_signal[mask] = output_signal_p.reshape(-1, window_size, 1, 3)
        outputs[f"{output_key}_transformed"] = output_signal # (n_samples, window_size, n_sensors, 3)

    return outputs


def get_test_rmse_df(
        outputs: dict[str, np.ndarray],
        predict_multiple_sensors: bool,
        placements: list[str],
    ) -> pd.DataFrame:
    use_acc = "output_acc" in outputs
    use_gyro = "output_gyro" in outputs

    real_acc = outputs["real_acc"] # (n_samples, window_size, n_sensors, 3)
    real_gyro = outputs["real_gyro"]
    virtual_acc = outputs["virtual_acc"]
    virtual_gyro = outputs["virtual_gyro"]
    output_acc = outputs.get("output_acc", np.zeros_like(real_acc))
    output_gyro = outputs.get("output_gyro", np.zeros_like(real_gyro))
    output_acc_trans = outputs.get("output_acc_transformed", np.zeros_like(real_acc))
    output_gyro_trans = outputs.get("output_gyro_transformed", np.zeros_like(real_gyro))

    rmse_acc_baselines, rmse_gyro_baselines = {}, {}
    rmse_acc_preds, rmse_gyro_preds = {}, {}
    rmse_acc_preds_transformed, rmse_gyro_preds_transformed = {}, {}

    if predict_multiple_sensors:
        for i, p in enumerate(placements):
            rmse_acc_baselines[p] = calculate_RMSE_np(real_acc[:, :, i], virtual_acc[:, :, i])
            rmse_gyro_baselines[p] = calculate_RMSE_np(real_gyro[:, :, i], virtual_gyro[:, :, i])
            rmse_acc_preds[p] = calculate_RMSE_np(real_acc[:, :, i], output_acc[:, :, i])
            rmse_gyro_preds[p] = calculate_RMSE_np(real_gyro[:, :, i], output_gyro[:, :, i])
            rmse_acc_preds_transformed[p] = calculate_RMSE_np(real_acc[:, :, i], output_acc_trans[:, :, i])
            rmse_gyro_preds_transformed[p] = calculate_RMSE_np(real_gyro[:, :, i], output_gyro_trans[:, :, i])
    else:
        placement_idx = outputs["placement_idx"] # (n_samples, )
        for i, p in enumerate(placements):
            mask = placement_idx == i
            rmse_acc_baselines[p] = calculate_RMSE_np(real_acc[mask], virtual_acc[mask])
            rmse_gyro_baselines[p] = calculate_RMSE_np(real_gyro[mask], virtual_gyro[mask])
            rmse_acc_preds[p] = calculate_RMSE_np(real_acc[mask], output_acc[mask])
            rmse_gyro_preds[p] = calculate_RMSE_np(real_gyro[mask], output_gyro[mask])
            rmse_acc_preds_transformed[p] = calculate_RMSE_np(real_acc[mask], output_acc_trans[mask])
            rmse_gyro_preds_transformed[p] = calculate_RMSE_np(real_gyro[mask], output_gyro_trans[mask])

    rmse_acc_baselines["all"] = calculate_RMSE_np(real_acc, virtual_acc)
    rmse_gyro_baselines["all"] = calculate_RMSE_np(real_gyro, virtual_gyro)
    rmse_acc_preds["all"] = calculate_RMSE_np(real_acc, output_acc)
    rmse_gyro_preds["all"] = calculate_RMSE_np(real_gyro, output_gyro)
    rmse_acc_preds_transformed["all"] = calculate_RMSE_np(real_acc, output_acc_trans)
    rmse_gyro_preds_transformed["all"] = calculate_RMSE_np(real_gyro, output_gyro_trans)

    df = pd.DataFrame({
        "acc-baseline": rmse_acc_baselines,
        "acc-predicted": rmse_acc_preds,
        "acc-predicted-transformed": rmse_acc_preds_transformed,
        "gyro-baseline": rmse_gyro_baselines,
        "gyro-predicted": rmse_gyro_preds,
        "gyro-predicted-transformed": rmse_gyro_preds_transformed,
    })

    if not use_acc:
        df = df.drop(columns=["acc-baseline", "acc-predicted", "acc-predicted-transformed"])
    if not use_gyro:
        df = df.drop(columns=["gyro-baseline", "gyro-predicted", "gyro-predicted-transformed"])

    df.insert(0, "placement", df.index)
    return df


def plot_n_outputs(
        outputs: list[dict[str, np.ndarray]],
        predict_multiple_sensors: bool,
        placements: list[str],
        num_plots: int,
        save_dir: str,
    ):
    num_batches = len(outputs)
    num_placements = len(placements)

    if predict_multiple_sensors:
        indices = np.array([[i, j, k] for i in range(num_batches) for j in range(outputs[i]["real_acc"].shape[0]) for k in range(num_placements)])
    else:
        indices = np.array([[i, j] for i in range(num_batches) for j in range(outputs[i]["real_acc"].shape[0])])

    use_acc = "output_acc" in outputs[0]
    use_gyro = "output_gyro" in outputs[0]

    # randomly sample num_plots indices
    rng = np.random.default_rng(42)
    selected_indices = rng.choice(indices, size=num_plots, replace=False)

    figs: list[plt.Figure] = []
    file_paths: list[str] = []
    for idx in selected_indices:
        batch: dict = outputs[idx[0]]

        if predict_multiple_sensors:
            real_acc = batch["real_acc"][idx[1], :, idx[2]] # (n_samples, window_size, n_placements, 3) -> (window_size, 3)
            real_gyro = batch["real_gyro"][idx[1], :, idx[2]]
            output_acc = batch["output_acc"][idx[1], :, idx[2]] if use_acc else None
            output_gyro = batch["output_gyro"][idx[1], :, idx[2]] if use_gyro else None
            placement_idx = idx[2]
        else:
            real_acc = batch["real_acc"][idx[1], :, 0] # (n_samples, window_size, 1, 3) -> (window_size, 3)
            real_gyro = batch["real_gyro"][idx[1], :, 0]
            output_acc = batch["output_acc"][idx[1], :, 0] if use_acc else None
            output_gyro = batch["output_gyro"][idx[1], :, 0] if use_gyro else None
            placement_idx = batch["placement_idx"][idx[1]]

        title = f"B{idx[0]}-S{idx[1]}-P{placement_idx}\t{placements[placement_idx]}\t"
        rmses = []
        if use_acc:
            rmses.append(f"RMSE/acc: {calculate_RMSE_np(real_acc, output_acc):.4f}")
        if use_gyro:
            rmses.append(f"RMSE/gyro: {calculate_RMSE_np(real_gyro, output_gyro):.4f}")
        title = (title + ", ".join(rmses)).expandtabs()
        file_path = f"{save_dir}/B{idx[0]}-S{idx[1]}-P{placement_idx}.png"
        fig = plot_real_vs_virtual_each_axis(
            real_acc, real_gyro, output_acc, output_gyro, title=title, file_path=file_path
        )

        figs.append(fig)
        file_paths.append(file_path)

    return figs, file_paths

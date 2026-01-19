import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from wandb import Image
from torch_geometric.data import Data
from omegaconf import DictConfig
from logging import getLogger

from .schedule_free import SchedulerFreeLightningModule
from .losses import create_criterion
from ..models.gat import SensorConvGAT
from ..plot import plot_real_vs_virtual_each_axis, plot_real_each_axis, plot_graph, plot_heatmap_graph
from ..utils.get_rotation_dim import get_rotation_dim

system_logger = getLogger(__name__)

class SensorForecastGATPL(SchedulerFreeLightningModule):
    def __init__(self, cfg: DictConfig, z_norm_params: dict = {}):
        super().__init__()

        rotation_dim = get_rotation_dim(cfg.experiment.rotation_format)

        self.model = SensorConvGAT(
            sensor_dim=cfg.model.sensor_dim,
            sensor_pos_dim=3,
            sensor_pos_hidden_dim=cfg.model.sensor_pos_hidden_dim,
            edge_dim=rotation_dim + 1,
            edge_hidden_dim=cfg.model.edge_hidden_dim,
            window_size=cfg.experiment.window_size,
            conv_channels=cfg.model.conv_channels,
            conv_kernel_size=cfg.model.conv_kernel_size,
            gat_heads=cfg.model.gat_heads,
            dropout=cfg.model.dropout,
            skip_connection=cfg.model.skip_connection,
        )
        self.lr = cfg.experiment.lr

        criterion_names = cfg.experiment.loss_func.split("+")
        self.criterions: dict[str, nn.Module] = {loss_fn: create_criterion(loss_fn, cfg) for loss_fn in criterion_names}
        self.loss_alpha = cfg.experiment.loss_weights.alpha

        self.test_outputs: list[dict[str, np.ndarray]] = []
        self.save_fig_dir = cfg.path.output.figures
        tpose_vertices = np.load(cfg.path.smpl.t_pose)["vertices"]
        self.sensor_positions = {p: np.mean(tpose_vertices[vertices], axis=0) for p, vertices in cfg.dataset.sensors.placements.items()}
        
        self.is_normalized = cfg.experiment.z_normalize
        self.z_norm_params = z_norm_params


    def setup(self, stage):
        for criterion in self.criterions.values():
            criterion.to(self.device)

        self.z_norm_params = {k: torch.tensor(v, device=self.device) for k, v in self.z_norm_params.items()}

        return super().setup(stage)


    def calculate_loss(
            self, 
            y_hat: torch.Tensor, 
            y: torch.Tensor, 
            mask: torch.Tensor, 
            prefix="loss",
        ) -> dict[str, torch.Tensor]:
        """
        Calculate loss for masked nodes
        Args:
            y_hat (n_nodes, 2 * 3, window_size): predicted node attributes
            y (n_nodes, 2 * 3, window_size): ground truth node attributes
            mask (n_nodes, ): mask for nodes
            prefix (str): prefix for loss names
        Returns:
            losses (dict): dictionary of losses
        """
        y = y.permute(0, 2, 1) # (n_nodes, window_size, 2 * 3)
        y_hat = y_hat.permute(0, 2, 1)

        y_acc = y[mask, :, None, :3] # (n_nodes, window_size, 1, 3)
        y_gyro = y[mask, :, None, 3:]
        y_hat_acc = y_hat[mask, :, None, :3]
        y_hat_gyro = y_hat[mask, :, None, 3:]
    
        acc_loss_sum, gyro_loss_sum = 0, 0
        # use_acc, use_gyro = output_acc is not None, output_gyro is not None
        losses = {}
        
        # if use_acc:
        for fn_name, criterion in self.criterions.items():
            acc_loss = criterion(y_hat_acc, y_acc)
            losses[f"{prefix}/acc_{fn_name}"] = acc_loss
            acc_loss_sum += acc_loss
        losses[f"{prefix}/acc"] = acc_loss_sum

        # if use_gyro:
        for fn_name, criterion in self.criterions.items():
            gyro_loss = criterion(y_hat_gyro, y_gyro)
            losses[f"{prefix}/gyro_{fn_name}"] = gyro_loss
            gyro_loss_sum += gyro_loss
        losses[f"{prefix}/gyro"] = gyro_loss_sum

        losses[prefix] = self.loss_alpha * acc_loss_sum + (1 - self.loss_alpha) * gyro_loss_sum
        return losses


    def forward(self, data: Data) -> torch.Tensor:
        return self.model(data)


    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        acc_mean = self.z_norm_params["acc_mean"] # (1, 3, 1)
        acc_std = self.z_norm_params["acc_std"] # (1, 3, 1)
        gyro_mean = self.z_norm_params["gyro_mean"] # (1, 3, 1)
        gyro_std = self.z_norm_params["gyro_std"] # (1, 3, 1)

        denormalized_y = y.clone() # (n_nodes, 2 * 3, window_size)
        denormalized_y[:, :3] = denormalized_y[:, :3] * acc_std + acc_mean
        denormalized_y[:, 3:] = denormalized_y[:, 3:] * gyro_std + gyro_mean

        return denormalized_y
    
    
    def training_step(self, batch, batch_idx):
        data = mask_nodes(batch)
        y_hat = self.model(data)
        y_hat = y_hat.reshape(data.y.shape) # (n_nodes, 2 * 3, window_size)

        losses = self.calculate_loss(y_hat, data.y, data.mask, prefix="train_loss")
        
        batch_size = data.mask.shape[0]
        for key, value in losses.items():
            self.log(key, value, batch_size=batch_size)

        return losses["train_loss"]


    def validation_step(self, batch, batch_idx):
        data = mask_nodes(batch)
        y_hat = self.model(data)
        y_hat = y_hat.reshape(data.y.shape) # (n_nodes, 2 * 3, window_size)
        y = data.y
        
        losses = self.calculate_loss(y_hat, y, data.mask, prefix="val_loss")

        batch_size = data.mask.shape[0]
        for key, value in losses.items():
            self.log(key, value, batch_size=batch_size)

        if self.is_normalized:
            y_hat = self.denormalize(y_hat)
            y = self.denormalize(y)

        acc_rmse = calculate_RMSE(y[data.mask, :3], y_hat[data.mask, :3])
        gyro_rmse = calculate_RMSE(y[data.mask, 3:], y_hat[data.mask, 3:])
        self.log('val_RMSE/acc', acc_rmse, batch_size=batch_size)
        self.log('val_RMSE/gyro', gyro_rmse, batch_size=batch_size)
        self.log('val_RMSE/sum', acc_rmse + gyro_rmse, batch_size=batch_size)

        return losses["val_loss"]


    def test_step(self, batch, batch_idx):
        data = mask_nodes(batch)
        y_hat = self.model(data)
        y_hat = y_hat.reshape(data.y.shape)
        y = data.y

        losses = self.calculate_loss(y_hat, y, data.mask, prefix="test_loss")

        batch_size = data.mask.shape[0]
        for key, value in losses.items():
            self.log(key, value, batch_size=batch_size)

        if self.is_normalized:
            y_hat = self.denormalize(y_hat)
            y = self.denormalize(y)
        
        acc_rmse = calculate_RMSE(y[data.mask, :3], y_hat[data.mask, :3])
        gyro_rmse = calculate_RMSE(y[data.mask, 3:], y_hat[data.mask, 3:])
        self.log('test_RMSE/acc', acc_rmse, batch_size=batch_size)
        self.log('test_RMSE/gyro', gyro_rmse, batch_size=batch_size)
        self.log('test_RMSE/sum', acc_rmse + gyro_rmse, batch_size=batch_size)

        self.test_outputs.append({
            "y_hat": y_hat.detach().cpu().numpy(), # (n_nodes, 2 * 3, window_size)
            "y": y.detach().cpu().numpy(), # (n_nodes, 2 * 3, window_size)
            "pos": data.pos.detach().cpu().numpy(), # (n_nodes, 3)
            "mask": data.mask.detach().cpu().numpy(), # (n_nodes, )
            "edge_index": data.edge_index.detach().cpu().numpy(), # (2, n_edges)
            "node_sensor_labels": data.node_sensor_labels.detach().cpu().numpy(), # (n_nodes, )
        })

        return losses["test_loss"]
    

    def on_test_epoch_end(self) -> None:
        system_logger.info("Test epoch end")
        system_logger.info("Prediction plots rendering...")

        figs_all = plot_n_outputs(self.sensor_positions, self.test_outputs, num_plots=5, save_dir=self.save_fig_dir)
        for logger in self.loggers:
            if isinstance(logger, TensorBoardLogger):
                for i, figs in enumerate(figs_all):
                    for name, fig, _ in figs:
                        logger.experiment.add_figure(f"prediction_plots_{i}/{name}", fig, global_step=self.global_step)
            elif isinstance(logger, WandbLogger):
                for i, figs in enumerate(figs_all):
                    for name, _, path in figs:
                        logger.experiment.log({f"prediction_plots_{i}/{name}": Image(path, caption=f"Prediction plot #{i}: {name}")}, step=self.global_step)

        system_logger.info("RMSE heatmap rendering...")
        fig = plot_rmse_heatmap(self.sensor_positions, self.test_outputs, save_dir=self.save_fig_dir)
        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                logger.experiment.log({"rmse_heatmap/acc": Image(fig[2], caption="RMSE heatmap for acc")}, step=self.global_step)

        fig = plot_rmse_heatmap(self.sensor_positions, self.test_outputs, save_dir=self.save_fig_dir, modal="gyro")
        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                logger.experiment.log({"rmse_heatmap/gyro": Image(fig[2], caption="RMSE heatmap for gyro")}, step=self.global_step)

        system_logger.info("All done!")


def mask_nodes(data: Data) -> Data:
    """
    Mask nodes in the graph data
    Args:
        data: Data object
    Returns:
        masked_data: Data object
    """

    mask = data.mask
    masked_data = Data(x=data.x.clone(), edge_index=data.edge_index, edge_attr=data.edge_attr, y=data.y.clone(), pos=data.pos.clone(), node_sensor_labels=data.node_sensor_labels.clone())  
    masked_data.x[mask] = 0 # mask node attributes

    masked_data.mask = mask
    
    return masked_data


def plot_n_outputs(
        sensor_positions: dict[int, np.ndarray],
        outputs: list[dict[str, np.ndarray]],
        num_plots: int,
        save_dir: str,
    ) -> list[list[tuple[str, plt.Figure, str]]]:
    
    sensor_positions = np.array([sensor_positions[p] for p in sorted(sensor_positions.keys())])
    num_batches = len(outputs)

    # get indices of outputs with masked nodes
    indices = np.array([[i, j] for i in range(num_batches) for j in range(outputs[i]["y_hat"].shape[0]) if np.sum(outputs[i]["mask"][j]) > 0])

    # randomly sample num_plots indices
    rng = np.random.default_rng(42)
    selected_indices = rng.choice(indices, size=num_plots, replace=False)

    results: list[list[tuple[str, plt.Figure, str]]] = []

    for idx in selected_indices:
        batch: dict[str, np.ndarray] = outputs[idx[0]]

        connected_nodes = get_connected_nodes(batch["edge_index"], idx[1])
        masked_nodes = np.array([idx[1]] + [node for node in connected_nodes if np.sum(batch["mask"][node]) > 0])
        masked_nodes = np.unique(masked_nodes)
        unmasked_nodes = np.array([node for node in connected_nodes if np.sum(batch["mask"][node]) == 0])
        unmasked_nodes = np.unique(unmasked_nodes)
        result: list[tuple[str, plt.Figure, str]] = []

        graph_dir = f"{save_dir}/B{idx[0]}-S{idx[1]}"
        fig = plot_graph(sensor_positions, batch["edge_index"], batch["node_sensor_labels"], batch["mask"], file_path=f"{graph_dir}/graph.png")
        result.append(("graph", fig, f"{graph_dir}/graph.png"))

        for node in masked_nodes:
            real_acc = batch["y"][node, :3].T # (window_size, 3)
            real_gyro = batch["y"][node, 3:].T # (window_size, 3)
            output_acc = batch["y_hat"][node, :3].T # (window_size, 3)
            output_gyro = batch["y_hat"][node, 3:].T
            sensor_label = batch["node_sensor_labels"][node] # (1, )

            title = f"B{idx[0]}-S{idx[1]}-#{sensor_label}-masked\t"
            rmses = []
            rmses.append(f"RMSE/acc: {calculate_RMSE_np(real_acc, output_acc):.4f}")
            rmses.append(f"RMSE/gyro: {calculate_RMSE_np(real_gyro, output_gyro):.4f}")
            title = (title + ", ".join(rmses)).expandtabs()
            file_path = f"{graph_dir}/#{sensor_label}-masked.png"
            fig = plot_real_vs_virtual_each_axis(
                real_acc, real_gyro, output_acc, output_gyro, title=title, file_path=file_path
            )
            result.append((f"#{sensor_label}-masked", fig, file_path))

        for node in unmasked_nodes:
            real_acc = batch["y"][node, :3].T # (window_size, 3)
            real_gyro = batch["y"][node, 3:].T # (window_size, 3)
            sensor_label = batch["node_sensor_labels"][node] # (1, )

            title = f"B{idx[0]}-S{idx[1]}-#{sensor_label}-unmasked"
            file_path = f"{graph_dir}/#{sensor_label}-unmasked.png"
            fig = plot_real_each_axis(real_acc, real_gyro, title=title, file_path=file_path)
            result.append((f"#{sensor_label}-unmasked", fig, file_path))

        results.append(result)

    return results


def plot_rmse_heatmap(
        sensor_positions: dict[int, np.ndarray],
        outputs: list[dict[str, np.ndarray]],
        save_dir: str,
        modal: str = "acc",
    ) -> tuple[str, plt.Figure, str]:

    rmse_dict: dict[int, list[float]] = {}
    ground_truth_labels = []

    for output in outputs:
        mask = output["mask"] # (n_nodes, )
        y_hat = output["y_hat"] # (n_nodes, 2 * 3, window_size)
        y = output["y"] # (n_nodes, 2 * 3, window_size)
        node_sensor_labels = output["node_sensor_labels"] # (n_nodes, )

        y_hat = y_hat[mask]
        y = y[mask]
        sensor_labels = node_sensor_labels[mask].astype(int).tolist()
        ground_truth_labels.append(node_sensor_labels[~mask])

        for i, sensor_label in enumerate(sensor_labels):
            if sensor_label not in rmse_dict:
                rmse_dict[sensor_label] = []

            if modal == "acc":
                rmse_value = calculate_RMSE_np(y[i, :3], y_hat[i, :3])
            elif modal == "gyro":
                rmse_value = calculate_RMSE_np(y[i, 3:], y_hat[i, 3:])
            else:
                raise ValueError(f"Unknown modal: {modal}")

            rmse_dict[sensor_label].append(rmse_value)

    sensor_positions = np.array([sensor_positions[p] for p in sorted(sensor_positions.keys())])
    rmses = {key: np.mean(rmse_dict[key]) for key in rmse_dict.keys()}
    ground_truth_labels = np.unique(np.concatenate(ground_truth_labels))
    file_path = f"{save_dir}/rmse_heatmap.png"

    fig = plot_heatmap_graph(
        sensor_positions=sensor_positions, 
        values=rmses, 
        ground_truths=ground_truth_labels,
        file_path=file_path,
        color_bar_label="RMSE " + ("[rad/s]" if modal == "gyro" else "[m/s^2]"),
    )

    return ("rmse_heatmap", fig, file_path)


def calculate_RMSE(real: torch.Tensor, pred: torch.Tensor) -> float:
    return torch.sqrt(torch.mean((real - pred) ** 2))


def calculate_RMSE_np(real: np.ndarray, pred: np.ndarray) -> float:
    return np.sqrt(np.mean((real - pred) ** 2))


def get_connected_nodes(edge_index: np.ndarray, start_node: int) -> np.ndarray:
    result = [start_node]
    nodes = [start_node]

    while len(nodes) > 0:
        node = nodes.pop()
        connected = edge_index[1, edge_index[0] == node]

        for c in connected:
            if c not in result:
                result.append(c)
                nodes.append(c)

    return np.unique(result)

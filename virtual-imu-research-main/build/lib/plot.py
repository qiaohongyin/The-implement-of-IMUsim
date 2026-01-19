import matplotlib
matplotlib.use('Agg')

from omegaconf import DictConfig
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx

import os

from typing import Literal


def apply_transform_based_on_pose(vertices: np.ndarray, scale: int = 10) -> np.ndarray:
    """ Apply transformation based on pose
    Args:
        vertices: (n_vertices, 3) array

    Returns:
        transformed_vertices: (n_vertices, 3) array
    """
    new_vertices = vertices.copy()
    z_center = np.median(vertices[:, 2])
    front_mask = vertices[:, 2] >= z_center # front: z >= 0, back: z < 0
    back_mask = ~front_mask
    
    new_vertices[back_mask, 2] = -1 # back: set z = -1
    new_vertices[front_mask, 2] = 1 # front: set z = 1

    new_vertices[front_mask, 0] = -vertices[front_mask, 1] # front: x -> -y
    new_vertices[front_mask, 1] = vertices[front_mask, 0] # front: y -> x
    new_vertices[front_mask, 0] -= np.min(new_vertices[front_mask, 0])  # front: shift x-axis to positive
    new_vertices[front_mask, 0] += np.median(new_vertices[front_mask, 0])
    new_vertices[front_mask, 1] -= np.median(new_vertices[front_mask, 1]) # front: shift y-axis to center

    new_vertices[back_mask, 0] = vertices[back_mask, 1] # back: x -> y
    new_vertices[back_mask, 1] = vertices[back_mask, 0] # back: y -> x
    new_vertices[back_mask, 0] -= np.max(new_vertices[back_mask, 0]) # back: shift x-axis to negative
    new_vertices[back_mask, 0] -= np.median(new_vertices[back_mask, 0])
    new_vertices[back_mask, 1] -= np.median(new_vertices[back_mask, 1]) # back: shift y-axis to center

    new_vertices[:, 0] *= 2 # stretch x-axis
    new_vertices *= scale

    return new_vertices


def apply_transform_based_on_pose_vertical(vertices: np.ndarray, scale: int = 10) -> np.ndarray:
    """ Apply transformation based on pose (vertical)
    Args:
        vertices: (n_vertices, 3) array

    Returns:
        transformed_vertices: (n_vertices, 3) array
    """
    new_vertices = vertices.copy()
    z_center = np.median(vertices[:, 2])
    front_mask = vertices[:, 2] >= z_center # front: z >= 0, back: z < 0
    back_mask = ~front_mask
    
    new_vertices[back_mask, 2] = -1 # back: set z = -1
    new_vertices[front_mask, 2] = 1 # front: set z = 1

    new_vertices[front_mask, 0] -= np.min(new_vertices[front_mask, 0])  # front: shift x-axis to positive
    new_vertices[front_mask, 0] += np.median(new_vertices[front_mask, 0]) # front: shift x-axis right

    new_vertices[back_mask, 0] -= np.max(new_vertices[back_mask, 0]) # back: shift x-axis to negative
    new_vertices[back_mask, 0] -= np.median(new_vertices[back_mask, 0]) # back: shift x-axis left

    new_vertices[:, 0] *= 2 # stretch x-axis
    new_vertices *= scale

    return new_vertices


def plot_graph_from_data(cfg: DictConfig, data: Data, file_path: str = "./graph.png"):
    # create directory if specified and does not exist
    if not os.path.exists(os.path.dirname(file_path)):
        os.makedirs(os.path.dirname(file_path))
    # plot graph
    g = to_networkx(data)
    plt.figure(figsize=(22, 10))

    tpose = np.load(cfg.path.smpl.t_pose)
    positions = tpose["vertices"]
    # cfg.dataset.sensors.placements.items()
    positions = [np.mean(positions[vertices], axis=0) for vertices in cfg.dataset.sensors.placements.values()]
    vertices = apply_transform_based_on_pose(np.array(positions), scale=100) # (n_sensors, 3)
    plt.scatter(vertices[:, 0], vertices[:, 1], c="gray", s=50)
    
    pos = {i: vertices[data.node_sensor_labels[i], :2] for i in range(data.num_nodes)}
    labels = {i: f"{data.node_sensor_labels[i]}" for i in range(data.num_nodes)}
    nx.draw(g, pos, labels=labels, with_labels=True, node_color="yellow")

    # align the text center
    back_center_x = np.median(vertices[vertices[:, 2] < 0], axis=0)[0]
    front_center_x = np.median(vertices[vertices[:, 2] > 0], axis=0)[0]
    bottom_y = np.min(vertices[:, 1])
    plt.text(back_center_x, bottom_y - 10, "Back", fontsize=50, ha="center", va="top")
    plt.text(front_center_x, bottom_y - 10, "Front", fontsize=50, ha="center", va="top")

    plt.savefig(file_path)
    plt.close()


def plot_graph(
        sensor_positions: np.ndarray,
        edge_index: np.ndarray,
        sensor_labels: np.ndarray,
        mask: np.ndarray | None = None,
        file_path: str | None = None,
        figsize: tuple = (20, 10),
    ) -> plt.Figure:
    """ Plot graph with sensor positions and edges between sensors
    Args:
        `sensor_positions`: (n_sensors_all, 3) array
        `edge_index`: (2, n_edges) array
        `sensor_labels`: (n_sensors,) array
        `mask`: (n_sensors,) array
        `file_path`: str | None
        `figsize`: tuple

    Returns:
        fig: matplotlib figure
    """

    g = nx.Graph()
    g.add_edges_from(edge_index.T)

    fig = plt.figure(figsize=figsize)
    
    vertices = apply_transform_based_on_pose(sensor_positions, scale=100) # (n_sensors, 3)
    plt.scatter(vertices[:, 0], vertices[:, 1], c="gray", s=50)
    
    pos = {i: vertices[sensor_labels[i], :2] for i in range(len(sensor_labels))}

    labels = {i: f"{sensor_labels[i]}" for i in range(len(sensor_labels))}
    if mask is not None:
        color_map = {i: "r" if mask[i] else "yellow" for i in range(len(mask))}
        colors = [color_map[node] for node in g.nodes]
    else:
        colors = "yellow"

    nx.draw(g, pos, labels=labels, with_labels=True, node_color=colors)

    # align the text center
    back_center_x = np.median(vertices[vertices[:, 2] < 0], axis=0)[0]
    front_center_x = np.median(vertices[vertices[:, 2] > 0], axis=0)[0]
    bottom_y = np.min(vertices[:, 1])
    plt.text(back_center_x, bottom_y - 10, "Back", fontsize=50, ha="center", va="top")
    plt.text(front_center_x, bottom_y - 10, "Front", fontsize=50, ha="center", va="top")

    fig.tight_layout()

    if file_path is not None:
        if not os.path.exists(os.path.dirname(file_path)):
            os.makedirs(os.path.dirname(file_path))
        plt.savefig(file_path)
        plt.close()

    return fig


def plot_sensor(
        data: np.ndarray, 
        modal: Literal["acc", "gyro"], 
        ax: plt.Axes = None, 
        figsize: tuple = (10, 4),
        title: str = None
    ):
    """
    Plot sensor data
    Args:
        data: (n_frames, 3) array
        modal: "acc" or "gyro"
        ax: matplotlib axis
    """
    assert modal in ["acc", "gyro"], f"modal must be either 'acc' or 'gyro', but got {modal}"
    assert data.ndim == 2, f"Data must have 2 dimensions, but got {data.ndim}"
    assert data.shape[1] == 3, f"Data must have 3 columns, but got {data.shape[1]}"

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)

    for i, axis, color in zip(range(3), ["x", "y", "z"], ["r", "g", "b"]):
        ax.plot(data[:, i], label=f"{axis}", color=color)

    if title is not None:
        ax.set_title(title)

    ax.set_xlabel("Frame")
    ax.set_ylabel(f"{modal.upper()}")
    

def plot_real_vs_virtual(
        real_acc: np.ndarray,
        real_gyro: np.ndarray,
        virtual_acc: np.ndarray,
        virtual_gyro: np.ndarray,
        figsize: tuple = (20, 8), 
        title: str | None = None,
        file_path: str | None = None,
    ) -> plt.Figure:
    

    fig, axs = plt.subplots(2, 2, figsize=figsize)

    plot_sensor(real_acc, "acc", ax=axs[0, 0], title="Real Acc")
    plot_sensor(real_gyro, "gyro", ax=axs[0, 1], title="Real Gyro")
    plot_sensor(virtual_acc, "acc", ax=axs[1, 0], title="Virtual Acc")
    plot_sensor(virtual_gyro, "gyro", ax=axs[1, 1], title="Virtual Gyro")

    if title is not None:
        fig.suptitle(title)

    plt.tight_layout()

    if file_path is not None:
        if not os.path.exists(os.path.dirname(file_path)):
            os.makedirs(os.path.dirname(file_path))
        plt.savefig(file_path)

    return fig


def plot_real_vs_virtual_each_axis(
        real_acc: np.ndarray, # (n_frames, 3)
        real_gyro: np.ndarray, # (n_frames, 3)
        virtual_acc: np.ndarray | None, # (n_frames, 3)
        virtual_gyro: np.ndarray | None, # (n_frames, 3)
        figsize: tuple = (14, 6), # (2*7, 3*2) 
        title: str | None = None,
        file_path: str | None = None,
    ) -> plt.Figure:
    
    axis = ["x", "y", "z"]
    real_colors = ["r", "g", "b"]
    virtual_colors = ["m", "y", "c"]

    use_acc = virtual_acc is not None
    use_gyro = virtual_gyro is not None
    row_count = int(use_acc) + int(use_gyro)
    figsize = (int(figsize[0] / 2 * row_count), figsize[1])
    fig, axes = plt.subplots(3, row_count, figsize=figsize)

    for i, axis, real_color, virtual_color in zip(range(3), axis, real_colors, virtual_colors):
        if use_acc:
            ax_acc = axes[i, 0] if use_gyro else axes[i]
            ax_acc.plot(real_acc[:, i], label="Real", color=real_color)
            ax_acc.plot(virtual_acc[:, i], label="Virtual", color=virtual_color)
            ax_acc.set_title(f"Acc: {axis}")
            if i == 2:
                ax_acc.set_xlabel("Frame")
            else:
                ax_acc.set_xticks([])

        if use_gyro:
            ax_gyro = axes[i, 1] if use_acc else axes[i]
            ax_gyro.plot(real_gyro[:, i], label="Real", color=real_color)
            ax_gyro.plot(virtual_gyro[:, i], label="Virtual", color=virtual_color)
            ax_gyro.set_title(f"Gyro: {axis}")
            if i == 2:
                ax_gyro.set_xlabel("Frame")
            else:
                ax_gyro.set_xticks([])

    if title is not None:
        fig.suptitle(title)

    plt.tight_layout()

    if file_path is not None:
        if not os.path.exists(os.path.dirname(file_path)):
            os.makedirs(os.path.dirname(file_path))
        plt.savefig(file_path)
        plt.close()

    return fig


def plot_real_each_axis(
        real_acc: np.ndarray, # (n_frames, 3)
        real_gyro: np.ndarray, # (n_frames, 3)
        figsize: tuple = (14, 6), # (2*7, 3*6) 
        title: str | None = None,
        file_path: str | None = None,
    ) -> plt.Figure:
    
    axis = ["x", "y", "z"]
    real_colors = ["r", "g", "b"]

    figsize = (int(figsize[0]), figsize[1])
    fig, axes = plt.subplots(3, 2, figsize=figsize)

    for i, axis, real_color in zip(range(3), axis, real_colors):
        ax_acc = axes[i, 0]
        ax_acc.plot(real_acc[:, i], label="Real", color=real_color)
        ax_acc.set_title(f"Acc: {axis}")
        if i == 2:
            ax_acc.set_xlabel("Frame")
        else:
            ax_acc.set_xticks([])

        ax_gyro = axes[i, 1]
        ax_gyro.plot(real_gyro[:, i], label="Real", color=real_color)
        ax_gyro.set_title(f"Gyro: {axis}")
        if i == 2:
            ax_gyro.set_xlabel("Frame")
        else:
            ax_gyro.set_xticks([])

    if title is not None:
        fig.suptitle(title)

    plt.tight_layout()

    if file_path is not None:
        if not os.path.exists(os.path.dirname(file_path)):
            os.makedirs(os.path.dirname(file_path))
        plt.savefig(file_path)
        plt.close()

    return fig


def plot_heatmap_graph(
        sensor_positions: np.ndarray,
        values: dict[int, float],
        ground_truths: list[int] | np.ndarray,
        file_path: str | None = None,
        figsize: tuple = (20, 10),
        color_bar_label: str = "RMSE [m/s^2]",
        cmap: str = "magma_r",
    ) -> plt.Figure:
    """ Plot graph with sensor positions and values as heatmap
    Args:
        `sensor_positions`: (n_sensors_all, 3) array
        `rmses`: {sensor_idx: rmse}
        `file_path`: str | None
        `figsize`: tuple

    Returns:
        fig: matplotlib figure
    """

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111)
    
    vertices = apply_transform_based_on_pose_vertical(sensor_positions, scale=100) # (n_sensors, 3)

    color_values = [values[i] if i in values else 0 for i in range(len(sensor_positions))]

    ax.scatter(vertices[:, 0], vertices[:, 1], c=color_values, s=75, cmap=plt.cm.get_cmap(cmap))

    truths = [(vertices[i, 0], vertices[i, 1]) for i in ground_truths]
    ax.scatter(*zip(*truths), c="yellow", s=100, edgecolors="black", linewidths=1)

    # add colorbar
    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label(color_bar_label, fontsize=25)
    cbar.ax.tick_params(labelsize=20)

    # align the text center
    back_center_x = np.median(vertices[vertices[:, 2] < 0], axis=0)[0]
    front_center_x = np.median(vertices[vertices[:, 2] > 0], axis=0)[0]
    bottom_y = np.min(vertices[:, 1])
    plt.text(back_center_x, bottom_y - 10, "Back", fontsize=50, ha="center", va="top")
    plt.text(front_center_x, bottom_y - 10, "Front", fontsize=50, ha="center", va="top")
    
    # hide x and y axis
    fig.gca().axes.get_xaxis().set_visible(False)
    fig.gca().axes.get_yaxis().set_visible(False)

    fig.tight_layout()

    if file_path is not None:
        if not os.path.exists(os.path.dirname(file_path)):
            os.makedirs(os.path.dirname(file_path))
        plt.savefig(file_path)
        plt.close()

    return fig
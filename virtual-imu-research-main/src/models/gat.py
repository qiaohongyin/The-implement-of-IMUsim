import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from torch_geometric.data import Data


class SensorConvGAT(nn.Module):
    def __init__(
            self, 
            sensor_dim: int = 6, 
            sensor_pos_dim: int = 3,
            sensor_pos_hidden_dim: int = 16,
            edge_dim: int = 9 + 1,
            edge_hidden_dim: int = 64,
            window_size: int = 1000, 
            conv_channels: list[int] = [64, 128], 
            conv_kernel_size: int = 3,
            gat_heads: int = 8,
            dropout: float = 0.0,
            skip_connection: bool = True,
        ):

        super().__init__()
        self.window_size = window_size
        self.sensor_dim = sensor_dim

        self.relu = nn.ReLU()

        # 1D Conv for temporal feature extraction
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=sensor_dim, out_channels=conv_channels[0], kernel_size=conv_kernel_size, padding=conv_kernel_size//2),
            nn.BatchNorm1d(conv_channels[0]),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=conv_channels[0], out_channels=conv_channels[1], kernel_size=conv_kernel_size, padding=conv_kernel_size//2),
            nn.BatchNorm1d(conv_channels[1]),
            nn.ReLU(),
        )

        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=conv_channels[1], out_channels=sensor_dim, kernel_size=conv_kernel_size, padding=conv_kernel_size//2),
            nn.BatchNorm1d(sensor_dim),
            nn.ReLU(),
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, edge_hidden_dim),
            nn.ReLU(),
            nn.Linear(edge_hidden_dim, edge_hidden_dim),
            nn.ReLU(),
        )

        self.pos_encoder = nn.Sequential(
            nn.Linear(sensor_pos_dim, sensor_pos_hidden_dim),
            nn.ReLU(),
            nn.Linear(sensor_pos_hidden_dim, sensor_pos_hidden_dim),
            nn.ReLU(),
        )
        
        # GAT for graph processing
        node_dim = window_size * sensor_dim + sensor_pos_hidden_dim
        self.gat1 = GATConv(
            in_channels=node_dim, # (n_features, n_nodes) 
            out_channels=node_dim, 
            edge_dim=edge_hidden_dim,
            heads=gat_heads[0],
            dropout=dropout,
            residual=skip_connection,
            concat=False,
        )
        self.gat2 = GATConv(
            in_channels=node_dim, 
            out_channels=node_dim,
            edge_dim=edge_hidden_dim,
            heads=gat_heads[1],
            dropout=dropout,
            residual=skip_connection,
            concat=False,
        )

        self.gat3 = GATConv(
            in_channels=node_dim, 
            out_channels=window_size * sensor_dim,
            edge_dim=edge_hidden_dim,
            heads=gat_heads[2],
            dropout=dropout,
            residual=skip_connection,
            concat=False,
        )


    def forward(self, data: Data) -> torch.Tensor:
        x = data.x  # (n_nodes, 2 * 3, window_size)
        edge_index = data.edge_index # (2, n_edges)
        edge_attr = data.edge_attr # (n_edges, edge_dim)
        pos = data.pos # (n_nodes, sensor_pos_dim)

        x = self.conv1(x) # (n_nodes, conv_channels[0], window_size)
        x = self.conv2(x) # (n_nodes, conv_channels[1], window_size)
        x = self.conv3(x) # (n_nodes, sensor_dim, window_size)

        pos = self.pos_encoder(pos) # (n_nodes, sensor_pos_hidden_dim)

        edge_attr = self.edge_encoder(edge_attr) # (n_edges, edge_hidden_dim)

        x = x.reshape(-1, self.sensor_dim * self.window_size) # (n_nodes, node_dim * window_size)
        x = torch.cat([x, pos], dim=1) # (n_nodes, node_dim * window_size + sensor_pos_hidden_dim)

        x = self.gat1(x, edge_index, edge_attr) # (n_nodes, node_dim * window_size + sensor_pos_hidden_dim)
        x = self.relu(x)
        
        x = self.gat2(x, edge_index, edge_attr)
        x = self.relu(x)

        x = self.gat3(x, edge_index, edge_attr) # (n_nodes, node_dim * window_size)

        return x
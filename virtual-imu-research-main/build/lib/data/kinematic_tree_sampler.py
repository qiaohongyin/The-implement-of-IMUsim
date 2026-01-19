import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Dataset as pygDataset
from typing import Literal

from .latter_dataset import create_edge_attr
from .hop_skip_sampler import create_nhop_matrix

KINEMATIC_TREE_NODE = Literal["PELVIS", "STERNUM", "LEFT_SHOULDER", "LEFT_UPPER_ARM", "LEFT_FOREARM", "RIGHT_SHOULDER", "RIGHT_UPPER_ARM", "RIGHT_FOREARM", "LEFT_UPPER_LEG", "LEFT_LOWER_LEG", "RIGHT_UPPER_LEG", "RIGHT_LOWER_LEG"]
# KINEMATIC_TREE: dict[KINEMATIC_TREE_NODE, list[KINEMATIC_TREE_NODE]] = {
#     "PELVIS": ["STERNUM", "LEFT_UPPER_LEG", "RIGHT_UPPER_LEG"],
#     "STERNUM": ["PELVIS", "LEFT_SHOULDER", "RIGHT_SHOULDER"],
#     "LEFT_SHOULDER": ["STERNUM", "LEFT_UPPER_ARM"],
#     "LEFT_UPPER_ARM": ["LEFT_SHOULDER", "LEFT_FOREARM"],
#     "LEFT_FOREARM": ["LEFT_UPPER_ARM"],
#     "RIGHT_SHOULDER": ["STERNUM", "RIGHT_UPPER_ARM"],
#     "RIGHT_UPPER_ARM": ["RIGHT_SHOULDER", "RIGHT_FOREARM"],
#     "RIGHT_FOREARM": ["RIGHT_UPPER_ARM"],
#     "LEFT_UPPER_LEG": ["PELVIS", "LEFT_LOWER_LEG"],
#     "LEFT_LOWER_LEG": ["LEFT_UPPER_LEG"],
#     "RIGHT_UPPER_LEG": ["PELVIS", "RIGHT_LOWER_LEG"],
#     "RIGHT_LOWER_LEG": ["RIGHT_UPPER_LEG"],
# }


class KinematicTreeSampler(DataLoader, Dataset):

    def __init__(
            self, 
            dataset: pygDataset,
            num_subgraph_in_batch: int,
            num_steps_in_epoch: int,
            node_sensors_map: dict[KINEMATIC_TREE_NODE, list[int] | int],
            max_nhop: int = 10,
            num_workers: int = 0,
            **kwargs,
        ):
        kwargs.pop('dataset', None)
        kwargs.pop('collate_fn', None)

        self._batch_size = num_subgraph_in_batch
        self.num_steps = num_steps_in_epoch

        self._dataset = dataset
        self.num_graphs = len(dataset)
        self.node_num = dataset[0].num_nodes
        edge_index = dataset[0].edge_index

        self.max_nhop = max_nhop
        self.n_hop_matrix = create_nhop_matrix(self.node_num, edge_index, self.max_nhop + 1) # (n_nodes, n_nodes)

        self.node_sensors_map = {node: torch.tensor(node_sensors_map[node], dtype=torch.long) for node in node_sensors_map}
        self.sensor_counts = {node: len(node_sensors_map[node]) for node in node_sensors_map}

        sensor_nodes = torch.cat(list(self.node_sensors_map.values()), dim=0).unique() # (n_sensor_nodes, )
        self.not_sensor_nodes = torch.tensor([i for i in range(self.node_num) if i not in sensor_nodes], dtype=torch.long) # (n_not_sensor_nodes, )

        super().__init__(self, batch_size=1, collate_fn=self._collate, num_workers=num_workers, **kwargs)

    def __len__(self):
        return self.num_steps


    def _get_node_sensor_map_random(self) -> dict[KINEMATIC_TREE_NODE, int]:
        selected_sensors_idx = {node: torch.randint(0, self.sensor_counts[node], (1, )).item() for node in self.node_sensors_map}
        return {node: self.node_sensors_map[node][selected_sensors_idx[node]] for node in self.node_sensors_map}


    def _get_center_nodes(self, n_center_nodes: int) -> torch.Tensor:
        perm = torch.randperm(self.not_sensor_nodes.size(0))
        return self.not_sensor_nodes[perm[:n_center_nodes]] # (n_center_nodes, )


    def get_k_nearest_sensor(
            self, 
            center_node: int, 
            node_sensor_map: dict[KINEMATIC_TREE_NODE, int],
            k: int = 4,
        ) -> int:
        
        nhop_matrix = self.n_hop_matrix
        nhops = nhop_matrix[center_node] # (n_nodes, ): count of hops from center_node to each node
        
        sensor_nodes_idx = torch.tensor(list(node_sensor_map.values()), dtype=torch.long)

        nhops = nhops[sensor_nodes_idx] # (n_sensor_nodes, )
        nearest_sensor_idx = torch.argsort(nhops) # (n_sensor_nodes, )
        
        return sensor_nodes_idx[nearest_sensor_idx[:k]] # (k, )


    def __getitem__(self, idx):
        graph_idx = torch.randint(0, self.num_graphs, (1, )).item()
        node_sensor_map = self._get_node_sensor_map_random()
        center_nodes = self._get_center_nodes(self._batch_size) # (B, )
        
        sensor_idx = []
        edge_index = []
        for center_node in center_nodes:
            sensors = self.get_k_nearest_sensor(center_node, node_sensor_map, k=4)
            sensor_idx.append(sensors)
            edge_index.extend([(center_node, sensor) for sensor in sensors])

        sensor_idx = torch.cat(sensor_idx, dim=0) # (n_sensor_nodes, )
        node_idx = torch.cat([center_nodes, sensor_idx], dim=0).unique() # (n_nodes, )

        edge_index = torch.tensor(edge_index, dtype=torch.long).t() # (2, n_edges)
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1) # (2, 2 * n_edges) for undirected graph

        center_mask = torch.tensor([i in center_nodes for i in node_idx], dtype=torch.bool) # (n_nodes, )

        return graph_idx, node_idx, edge_index, center_mask


    def _collate(self, data_list):
        assert len(data_list) == 1

        graph_idx, node_idx, edge_index, center_mask = data_list[0]
        graph_data = self._dataset[graph_idx]

        sensor_positions = graph_data.pos
        sensor_rotations_matrix = graph_data.sensor_rotations

        data = graph_data.__class__()

        data.num_nodes = node_idx.size(0)
        data.edge_attr = create_edge_attr(edge_index, sensor_positions, sensor_rotations_matrix)

        node_idx_map = torch.full((self.node_num, ), -1, dtype=torch.long)
        node_idx_map[node_idx] = torch.arange(node_idx.size(0))
        data.edge_index = node_idx_map[edge_index]

        for key, item in graph_data:
            if key in ['num_nodes', 'edge_index', 'edge_attr']:
                continue
            elif key in ['x', 'y', 'pos', 'node_sensor_labels']:
                data[key] = item[node_idx]
            else:
                data[key] = item

        data.mask = center_mask

        return data
    

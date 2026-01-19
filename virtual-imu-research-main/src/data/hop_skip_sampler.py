import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Dataset as pygDataset


from .latter_dataset import create_edge_attr

class HopSkipSampler(DataLoader, Dataset):

    def __init__(
            self, 
            dataset: pygDataset, 
            num_subgraph_in_batch: int, 
            num_steps_in_epoch: int,
            nodes_per_hop: int = 4,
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

        self.n_hop = 1
        self.max_nodes_per_hop = nodes_per_hop
        self.current_min_nodes_per_hop = nodes_per_hop

        super().__init__(self, batch_size=1, collate_fn=self._collate, num_workers=num_workers, **kwargs)

    def __len__(self):
        return self.num_steps


    def get_nhop_nodes_from(self, center_node: int, nhop: int) -> torch.Tensor:
        return torch.arange(self.node_num)[self.n_hop_matrix[center_node] == nhop]
    
    def update_nhop(self, n_hop: int):
        assert 1 <= n_hop and n_hop <= self.max_nhop, f"n_hop should be in [1, {self.max_nhop}] but got {n_hop}"
        self.n_hop = n_hop

    def update_min_nodes_per_hop(self, min_nodes_per_hop: int):
        assert 1 <= min_nodes_per_hop and min_nodes_per_hop <= self.max_nodes_per_hop, f"min_nodes_per_hop should be in [1, {self.max_nodes_per_hop}] but got {min_nodes_per_hop}"
        self.current_min_nodes_per_hop = min_nodes_per_hop

    def __getitem__(self, idx):
        graph_idx = torch.randint(0, self.num_graphs, (1, )).item()
        nhop = torch.randint(1, self.n_hop + 1, (1, )).item()
        center_nodes = torch.randint(0, self.node_num, (self._batch_size, )) # (B, )

        nhop_nodes = [self.get_nhop_nodes_from(center_node, nhop) for center_node in center_nodes]
        node_counts = torch.randint(self.current_min_nodes_per_hop, self.max_nodes_per_hop + 1, (self._batch_size, ))
        sample_nodes = [torch.randperm(nhop_nodes[i].shape[0])[:node_counts[i]] for i in range(self._batch_size)]
        nhop_nodes = [nhop_nodes[i][sample_nodes[i]] for i in range(self._batch_size)] # list of (num_nodes, ), len = B

        node_idx = torch.cat([center_nodes] + nhop_nodes, dim=0).unique() # (num_nodes, )
        center_mask = torch.tensor([i in center_nodes for i in node_idx], dtype=torch.bool) # (num_nodes, )

        edge_index = [[center_nodes[b], nhop_nodes[b][i]] for b in range(self._batch_size) for i in range(nhop_nodes[b].shape[0])]
        edge_index = torch.tensor(edge_index, dtype=torch.long).T # (2, E)
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1) # (2, 2 * num_edges) for undirected graph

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
        data.edge_index = node_idx_map[edge_index] # (2, 2 * num_edges)

        for key, item in graph_data:
            if key in ['num_nodes', 'edge_index', 'edge_attr']:
                continue
            elif key in ['x', 'y', 'pos', 'node_sensor_labels']:
                data[key] = item[node_idx] # (num_nodes, ...)
            else:
                data[key] = item

        data.mask = center_mask # (num_nodes, )

        return data
    

def create_nhop_matrix(n_nodes: int, edge_index: torch.Tensor, n_hops: int) -> torch.Tensor:
    """
    Create n-hop matrix
    Args:
        n_nodes: number of nodes in the graph
        edge_index: (2, E) array
        n_hops: number of hops to consider
    Returns:
        nhop_matrix: (n_nodes, n_nodes) array
    """
    nhop_matrix = torch.full((n_nodes, n_nodes), float('inf'))

    for node in range(n_nodes):
        nhop_matrix[node, node] = 0

    for node, j in edge_index.T:
        nhop_matrix[node, j] = 1
        nhop_matrix[j, node] = 1

    for hop in range(1, n_hops):
        for node in range(n_nodes):
            nhop_adj = nhop_matrix[node] == hop # (n_nodes, )
            adj_matrix = nhop_matrix[nhop_adj] # (nhop_nodes, n_nodes)
            if adj_matrix.size(0) == 0:
                continue
            minhop_from_node = torch.min(adj_matrix, dim=0).values + hop # (n_nodes, )
            nhop_matrix[node] = torch.min(nhop_matrix[node], minhop_from_node)

    return nhop_matrix
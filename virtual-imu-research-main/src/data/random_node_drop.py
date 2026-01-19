import torch
from torch_geometric.transforms import BaseTransform
from torch_geometric.data import Data

from ..plot import plot_graph

class RandomNodeDrop(BaseTransform):

    def __init__(self, drop_rate: float = 0.25):
        self.drop_rate = drop_rate
        self.first = True

    def forward(self, data: Data) -> Data:
        x, y, pos = data.x, data.y, data.pos # (n_nodes, 2 * window_size * 3), (n_nodes, 2 * window_size * 3), (n_nodes, 3)
        edge_index, edge_attr = data.edge_index, data.edge_attr # (2, n_edges), (n_edges, 9 + 1)
        sensor_labels = data.node_sensor_labels # (n_nodes, )

        keep_mask = torch.rand(data.num_nodes) > self.drop_rate # mask is True for nodes to keep
        drop_mask = ~keep_mask

        if self.first:
            plot_graph(data, "original_graph.png")

        #     print(f"x.shape: {x.shape}, y.shape: {y.shape}, pos.shape: {pos.shape}")
        #     print(f"edge_index.shape: {edge_index.shape}, edge_attr.shape: {edge_attr.shape}")
        #     print("edge_index:")
        #     print(edge_index.T)
        
        # Update edge_index
        num_edges = edge_index.shape[1]
        kept_edge_mask = keep_mask[edge_index[0]] & keep_mask[edge_index[1]] # mask is True if both nodes are kept
        new_edge_indices = [edge_index[:, kept_edge_mask]]
        new_edge_attrs = [edge_attr[kept_edge_mask]]
        for dropped_node in torch.arange(data.num_nodes)[drop_mask]:
            # print(f"dropped_node: {dropped_node}")

            edge_mask_from = edge_index[0] == dropped_node # mask is True if edge goes to dropped node
            edge_mask_to = edge_index[1] == dropped_node # mask is True if edge goes from dropped node

            if edge_mask_from.sum() == 0 or edge_mask_to.sum() == 0:
                continue

            # print(f"edge_mask_from.shape: {edge_mask_from.shape}, edge_mask_to.shape: {edge_mask_to.shape}")

            edge_pos_from = torch.arange(num_edges)[edge_mask_from] # edge indices coming from dropped node
            edge_pos_to = torch.arange(num_edges)[edge_mask_to] # edge indices going to dropped node

            new_edge_pos = torch.cartesian_prod(edge_pos_from, edge_pos_to).T # (2, n_edges)
            new_edge_pos_from = new_edge_pos[1] # index=1 means the edge is going to the dropped node
            new_edge_pos_to = new_edge_pos[0] # index=0 means the edge is coming from the dropped node

            new_edge_mask = keep_mask[edge_index[0, new_edge_pos_from]] & keep_mask[edge_index[1, new_edge_pos_to]] # mask is True if both nodes are kept
            
            if new_edge_mask.sum() == 0:
                continue

            new_edge_pos_from = new_edge_pos_from[new_edge_mask]
            new_edge_pos_to = new_edge_pos_to[new_edge_mask]

            new_edge_index = torch.stack([edge_index[0, new_edge_pos_from], edge_index[1, new_edge_pos_to]]) # (2, n_edges)

            new_edge_rot_from = edge_attr[new_edge_pos_from, :9].view(-1, 3, 3) # (n_edges, 3, 3)
            new_edge_rot_to = edge_attr[new_edge_pos_to, :9].view(-1, 3, 3) # (n_edges, 3, 3)
            new_edge_rot = (new_edge_rot_from @ new_edge_rot_to).view(-1, 9)

            print(f"pos.shape: {pos.shape}, new_edge_index.shape: {new_edge_index.shape}")
            if self.first:
                print(f"\ndropped_node: {dropped_node}")
                print(f"new_edge_pos f{new_edge_pos.shape}:")
                print(new_edge_pos.T)
                print(f"new_edge_index f{new_edge_index.shape}:")
                print(new_edge_index.T)
                    
            new_edge_dist = torch.norm(pos[new_edge_index[0]] - pos[new_edge_index[1]], dim=1).view(-1, 1) # (n_edges, 1)
            
            new_edge_attr = torch.cat([new_edge_rot, new_edge_dist], dim=1) # (n_edges, 9 + 1)

            new_edge_indices.append(new_edge_index)
            new_edge_attrs.append(new_edge_attr)


        new_edge_indices = torch.concat(new_edge_indices, dim=1) # (2, n_edges)
        new_edge_attrs = torch.concat(new_edge_attrs, dim=0)

        # re-index edge_index
        new_edge_indices = torch.unique(new_edge_indices, dim=1)
        new_edge_indices, _ = new_edge_indices.sort(dim=1)


        # if self.first:
        #     print("\nedge_index:")
        #     print(edge_index.T)
        #     print("\ndropped nodes:")
        #     print(torch.arange(data.num_nodes)[drop_mask])
        #     print("\nnew_edge_indices:")
        #     print(new_edge_indices.T)

            
        new_edge_indices = remap_edge_index(new_edge_indices)

        x = x[keep_mask]
        y = y[keep_mask]
        pos = pos[keep_mask]
        sensor_labels = sensor_labels[keep_mask]

        new_data = Data(x=x, y=y, pos=pos, edge_index=new_edge_indices, edge_attr=new_edge_attrs, node_sensor_labels=sensor_labels)

        if self.first:
            plot_graph(new_data, "dropped_graph.png")
        self.first = False

        return new_data
    

def remap_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
    """
    Remap edge index to new node indices
    Args:
        edge_index: (2, E) edge index
        node_map: (N, ) node mapping
    Returns:
        remapped_edge_index: (2, E) remapped edge index
    """
    unique_nodes = torch.unique(edge_index)
    new_index_map = torch.zeros(edge_index.max() + 1, dtype=torch.long)
    new_index_map[unique_nodes] = torch.arange(unique_nodes.size(0))

    remapped_edge_index = new_index_map[edge_index]

    return remapped_edge_index



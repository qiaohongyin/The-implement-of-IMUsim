import numpy as np

from .normalize_smplx_vertices import normalize_coords_with_each_frame_body_orientation
from ..simulation import get_central_triangle


def get_relative_positions(
        smpl_vertices: np.ndarray,
        sensor_placement_map: dict[int, list[int]],
) -> np.ndarray:
    """ Get relative positions of sensors.

        Args:
            smpl_vertices (n_frames, n_vertices, xyz): SMPL vertices. The last dimension should be xyz (3).
            sensor_placement_map (dict[int, list[int]]): sensor placement map.

        Returns:
            np.ndarray: (n_frames, n_sensors, 3)
    """
    smpl_vertices = normalize_coords_with_each_frame_body_orientation(smpl_vertices) # (n_frames, n_vertices, 3)
    result = []
    for vertex_ids in sensor_placement_map.values():
        vertex_ids = get_central_triangle(vertex_ids)
        center_position = smpl_vertices[:, vertex_ids].mean(axis=1) # (n_frames, 3)
        result.append(center_position)

    return np.stack(result, axis=1) # (n_frames, n_sensors, 3)

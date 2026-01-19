import numpy as np
from . import SMPLX_VERTEX_NUM, SMPLX_VIDS


def get_ground_distance(
        vertices: np.ndarray,
):
        """ Get ground distance of vertices.
        
        Args:
                vertices (np.ndarray): (n_frames, n_vertices, 3)
        
        Returns:
                np.ndarray: (n_frames, 2)
        """
        assert vertices.shape[1] == SMPLX_VERTEX_NUM, f"The shape of vertices should be (n_frames, {SMPLX_VERTEX_NUM}, 3) but got {vertices.shape}."
        
        ground_z = np.median(vertices.min(axis=1), axis=0)[2] # scalar
        r_sole_z = vertices[:, SMPLX_VIDS["R_Sole"]].min(axis=1)[:, 2] # (n_frames,)
        l_sole_z = vertices[:, SMPLX_VIDS["L_Sole"]].min(axis=1)[:, 2] # (n_frames,)

        r_dist = r_sole_z - ground_z # (n_frames,)
        l_dist = l_sole_z - ground_z

        return np.stack([r_dist, l_dist], axis=1) # (n_frames, 2)
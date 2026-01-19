import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R


def calculate_rotation_offset(
        real_signal: np.ndarray, 
        virtual_signal: np.ndarray,
        window_size: int = 10,
        normalize: bool = True,
    ) -> R:
    """ Calculate rotation offset between real and virtual signals.
        
        Args:
            real_signal (n_frames, 3): real signal.
            virtual_signal (n_frames, 3): virtual signal.
            window_size (int): window size for moving average.

        Returns:
            rotation_offset (scipy.spatial.transform.Rotation): rotation offset.
    """
    assert real_signal.shape == virtual_signal.shape
    assert real_signal.shape[1] == 3

    # smoothing signals with moving average
    real_signal = pd.DataFrame(real_signal, columns=["x", "y", "z"]).rolling(window=window_size, min_periods=1, center=True).mean().values
    virtual_signal = pd.DataFrame(virtual_signal, columns=["x", "y", "z"]).rolling(window=window_size, min_periods=1, center=True).mean().values

    # normalize signals
    if normalize:
        real_signal = real_signal / np.linalg.norm(real_signal, axis=1)[:, None]
        virtual_signal = virtual_signal / np.linalg.norm(virtual_signal, axis=1)[:, None]

    return R.align_vectors(real_signal, virtual_signal)[0]

def get_local_orientation(three_vertices: np.ndarray) -> np.ndarray:
    """ Calculate local orientation matrix of the triangle with three vertices.
        
        Args:
            three_vertices (n_frames, 3, xyz): three vertices of the triangle.

        Returns:
            rotation (n_frames, 3, 3): local orientation matrix.
    """

    # calculate edge vectors
    v1 = three_vertices[:, 1] - three_vertices[:, 0]
    v2 = three_vertices[:, 2] - three_vertices[:, 0]

    # normalize vectors and handle zero-length edges
    v1_norm = np.linalg.norm(v1, axis=1)
    v2_norm = np.linalg.norm(v2, axis=1)
    v1[v1_norm > 0] /= v1_norm[v1_norm > 0][:, np.newaxis]
    v2[v2_norm > 0] /= v2_norm[v2_norm > 0][:, np.newaxis]

    # calculate normal vector and local orthogonal axes
    normal = np.cross(v1, v2)
    normal_norm = np.linalg.norm(normal, axis=1)
    normal[normal_norm > 0] /= normal_norm[normal_norm > 0][:, np.newaxis]

    # construct local coordinate system
    v3 = np.cross(normal, v1)
    v3_norm = np.linalg.norm(v3, axis=1)
    v3[v3_norm > 0] /= v3_norm[v3_norm > 0][:, np.newaxis]

    # combine vectors to form rotation matrices
    local_axes = np.stack([v1, v3, normal], axis=2)  # (n_frames, 3, 3)

    return local_axes
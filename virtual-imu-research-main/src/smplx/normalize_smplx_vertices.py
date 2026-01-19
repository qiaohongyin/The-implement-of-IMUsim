import numpy as np
from . import SMPLX_VIDS, SMPLX_VERTEX_NUM


def get_rotation_matrix_for_normalizing_orientations(vertices: np.ndarray) -> np.ndarray:
    """ Get rotation matrix for normalizing orientation of SMPL-X model each frame.

    Args:
        vertices (np.ndarray): (n_frames, n_vertices, 3)

    Returns:
        np.ndarray: (n_frames, 3, 3)

    Examples:
        ```python
        >>> vertices = np.random.rand(10, 10475, 3) # (n_frames, n_vertices, 3)
        >>> rotation_matrix = get_rotation_matrix_for_normalizing_orientations(vertices)
        >>> rotation_matrix.shape
        (10, 3, 3)

        >>> vertices_normalized = vertices @ rotation_matrix
        >>> vertices_normalized.shape
        (10, 10475, 3)
        ```
    """

    horizontal_vec_shoulder = vertices[:, SMPLX_VIDS["R_Shoulder"]].mean(axis=1) - vertices[:, SMPLX_VIDS["L_Shoulder"]].mean(axis=1) # (n_frames, 3)
    horizontal_vec_hip = vertices[:, SMPLX_VIDS["R_Hip"]].mean(axis=1) - vertices[:, SMPLX_VIDS["L_Hip"]].mean(axis=1) # (n_frames, 3)
    horizontal_vec = (horizontal_vec_shoulder + horizontal_vec_hip)
    horizontal_vec = horizontal_vec / np.linalg.norm(horizontal_vec, axis=-1, keepdims=True)

    vertical_vec = np.repeat(np.array([[0, 0, 1]]), len(vertices), axis=0) # (n_frames, 3)

    forward_vec = np.cross(vertical_vec, horizontal_vec) # (n_frames, 3)
    forward_vec = forward_vec / np.linalg.norm(forward_vec, axis=-1, keepdims=True)

    new_horizontal_vec = np.cross(forward_vec, vertical_vec) # (n_frames, 3)
    new_horizontal_vec = new_horizontal_vec / np.linalg.norm(new_horizontal_vec, axis=-1, keepdims=True)
    
    rotation_matrix = np.stack([new_horizontal_vec, forward_vec, vertical_vec], axis=2) # (n_frames, 3, 3)

    return rotation_matrix # (n_frames, 3, 3)


def get_root_translation(vertices: np.ndarray) -> np.ndarray:
    """ Get root translation of SMPL-X model.

    Args:
        vertices (np.ndarray): (n_frames, n_vertices, 3)

    Returns:
        np.ndarray: (n_frames-1, 3)

    Examples:
        ```python
        >>> vertices = np.random.rand(10, 10475, 3) # (n_frames, n_vertices, 3)
        >>> root_pos_diff_rotated = get_root_translation(vertices)
        >>> root_pos_diff_rotated.shape
        (9, 3)
        ```
    """
    root_pos = vertices[:, SMPLX_VIDS["Pelvis"]].mean(axis=1) # (n_frames, 3)
    root_pos_diff = np.diff(root_pos, axis=0) # (n_frames-1, 3)

    rotation_matrix = get_rotation_matrix_for_normalizing_orientations(vertices) # (n_frames, 3, 3)

    root_pos_diff_rotated = root_pos_diff[:, None] @ rotation_matrix[:-1] # (n_frames-1, 3, 3) @ (n_frames-1, 3) -> (n_frames-1, 3)

    return root_pos_diff_rotated[:, 0]


def normalize_coords_with_initial_body_orientation(vertices: np.ndarray) -> np.ndarray:
    """ Normalize the coordinates of the vertices to be oriented along the forward direction of the initial frame.

    Args:
        vertices (np.ndarray): (n_frames, n_vertices, 3)

    Returns:
        np.ndarray: (n_frames, n_vertices, 3)
    """
    assert vertices.shape[1] == SMPLX_VERTEX_NUM, f"The shape of vertices should be (n_frames, {SMPLX_VERTEX_NUM}, 3) but got {vertices.shape}."
    initial_vertices = vertices[0:1] # (1, n_vertices, 3)
    rotation_matrix = get_rotation_matrix_for_normalizing_orientations(initial_vertices) # (1, 3, 3)

    center_pos = vertices[0, SMPLX_VIDS["Pelvis"]].mean(axis=0) # (3,)
    centered_vertices = vertices - center_pos[None, None, :] # (n_frames, n_vertices, 3)

    vertices = centered_vertices @ rotation_matrix # (n_frames, n_vertices, 3)

    return vertices


def normalize_coords_with_each_frame_body_orientation(vertices: np.ndarray) -> np.ndarray:
    """ Normalize the coordinates of the vertices to be oriented along the forward direction of each frame.

    Args:
        vertices (np.ndarray): (n_frames, n_vertices, 3)

    Returns:
        np.ndarray: (n_frames, n_vertices, 3)
    """
    assert vertices.shape[1] == SMPLX_VERTEX_NUM, f"The shape of vertices should be (n_frames, {SMPLX_VERTEX_NUM}, 3) but got {vertices.shape}."
    rotation_matrix = get_rotation_matrix_for_normalizing_orientations(vertices) # (n_frames, 3, 3)

    center_pos = vertices[:, SMPLX_VIDS["Pelvis"]].mean(axis=1) # (n_frames, 3)
    centered_vertices = vertices - center_pos[:, None, :] # (n_frames, n_vertices, 3)

    vertices = centered_vertices @ rotation_matrix # (n_frames, n_vertices, 3)

    return vertices
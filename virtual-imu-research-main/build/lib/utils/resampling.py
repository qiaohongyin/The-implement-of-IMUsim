import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


def resample_signals(
    signals: np.ndarray,
    src_frame_rate: int,
    dst_frame_rate: int,
    kind: str = "cubic",
) -> np.ndarray:
    """Resample signals.

    This function resamples the input signals from the source frame rate to the destination frame rate using linear interpolation.

    Args:
        `signals` (np.ndarray): Signals to resample. Shape: (n_frames, num_dim).
        `src_frame_rate` (int): Source frame rate.
        `dst_frame_rate` (int): Destination frame rate.

    Returns:
        np.ndarray: Resampled signals. Shape: (n_frames, num_dim).

    Example:
        ```python
        import numpy as np

        signals = np.random.rand(100, 2) # (n_frames, num_dim)
        src_frame_rate = 30
        dst_frame_rate = 60

        resampled_signals = resample_signals(signals, src_frame_rate, dst_frame_rate)
        >>> resampled_signals.shape
        (200, 2)
        ```
    """
    n_frames, num_dim = signals.shape

    src_timestamps = np.arange(n_frames) * (1 / src_frame_rate)
    dst_n_frames = int(n_frames * dst_frame_rate / src_frame_rate)
    dst_timestamps = np.arange(dst_n_frames) * (1 / dst_frame_rate)
    dst_timestamps = np.clip(dst_timestamps, 0, src_timestamps[-1])

    f = interp1d(src_timestamps, signals, kind=kind, axis=0)
    resampled_signals = f(dst_timestamps) # (dst_n_frames, num_dim)

    return resampled_signals


def resample_rotations_2d(
    rotations: np.ndarray,
    src_frame_rate: int,
    dst_frame_rate: int,
) -> np.ndarray:
    """Resample 2D rotations.

    This function resamples the input rotations from the source frame rate to the destination frame rate using linear interpolation.
    The input rotations are assumed to be 2D rotations in the form of a 3x3 matrix.

    Args:
        `rotations` (np.ndarray): Rotations to resample. Shape: (n_frames, num_dim, 3, 3).
        `src_frame_rate` (int): Source frame rate.
        `dst_frame_rate` (int): Destination frame rate.

    Returns:
        np.ndarray: Resampled rotations. Shape: (n_frames, num_dim, 3, 3).

    Example:
        ```python
        import numpy as np

        rotations = np.random.rand(100, 2, 3, 3) # (n_frames, num_dim, 3, 3)
        src_frame_rate = 30
        dst_frame_rate = 60

        resampled_rotations = resample_rotations_2d(rotations, src_frame_rate, dst_frame_rate)
        >>> resampled_rotations.shape
        (200, 2, 3, 3)
        ```
    """
    n_frames, num_dim = rotations.shape[:2]

    src_timestamps = np.arange(n_frames) * (1 / src_frame_rate)
    dst_n_frames = int(n_frames * dst_frame_rate / src_frame_rate)
    dst_timestamps = np.arange(dst_n_frames) * (1 / dst_frame_rate)
    dst_timestamps = np.clip(dst_timestamps, 0, src_timestamps[-1])

    resampled_rotations = np.zeros((dst_n_frames, num_dim, 3, 3))

    for i in range(num_dim):
        rotations_i = R.from_matrix(rotations[:, i].reshape(-1, 3, 3))
        slerp = Slerp(src_timestamps, rotations_i)
        resampled_rotations[:, i] = slerp(dst_timestamps).as_matrix().reshape(-1, 3, 3)

    return resampled_rotations
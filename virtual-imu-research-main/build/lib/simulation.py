from typing import Optional, Union
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

from imusim.maths.quaternions import Quaternion, QuaternionArray
from imusim.trajectories.splined import SplinedTrajectory
from imusim.platforms.imus import IdealIMU
from imusim.simulation.base import Simulation
from imusim.behaviours.imu import BasicIMUBehaviour

from .calculation import get_local_orientation


def rot_matrix_to_quat(r: np.array) -> QuaternionArray:
    """ Convert rotation matrix to quaternion.
        
        Args:
            r (n_frames, 3, 3): rotation matrix.

        Returns:
            quat (n_frames, 4): imusim.maths.quaternions.Quaternion object.
    """
    quats = R.from_matrix(r).as_quat() # (n_frames, xyzw)
    # quats = [Quaternion(q[3], q[0], q[1], q[2]) for q in quats]
    quats = quats[:, [3, 0, 1, 2]] # (n_frames, wxyz)
    return QuaternionArray(quats)


def get_position_and_orientation_of_single_triangle(
        smpl_vertices: np.ndarray,
        vertex_ids: Union[list[int], np.ndarray],
        moving_average_window: Optional[int] = None
) -> tuple[np.ndarray, np.ndarray]:
    """ Get center position and local orientation from vertices.

        Args:
            smpl_vertices (n_frames, n_vertices, xyz): SMPL vertices. The last dimension should be xyz (3).
            vertex_ids (list[int]): three vertex indices of SMPL mesh.

        Returns:
            center_position (n_frames, xyz): center position of three vertices.
            local_orientation (n_frames, 3, 3): local orientation of three vertices.
    """
    assert len(vertex_ids) == 3, "vertex_ids should have three elements."

    three_vertices = smpl_vertices[:, vertex_ids] # (n_frames, 3, xyz)

    if moving_average_window:
        three_vertices = three_vertices.reshape(three_vertices.shape[0], -1)
        three_vertices = pd.DataFrame(three_vertices).rolling(window=moving_average_window, min_periods=1, center=True).mean().values
        three_vertices = three_vertices.reshape(-1, 3, 3)

    center_position = np.mean(three_vertices, axis=1) # (n_frames, xyz)
    local_orientation = get_local_orientation(three_vertices) # (n_frames, 3, 3)

    return center_position, local_orientation


def get_position_and_orientation_of_triple_triangles(
        smpl_vertices: np.ndarray,
        vertex_ids_list: list[list[int]],
        moving_average_window: Optional[int] = None
) -> tuple[np.ndarray, np.ndarray]:
    """ Get center position and local orientation from triple triangles.

        Args:
            smpl_vertices (n_frames, n_vertices, xyz): SMPL vertices. The last dimension should be xyz (3).
            vertex_ids_list (list[list[int]]): three vertex indices of SMPL mesh.
            moving_average_window (Optional[int]): window size for moving average filter.

        Returns:
            center_position (n_frames, xyz): center position of three vertices.
            local_orientation (n_frames, 3, 3): local orientation of three vertices.
    """

    assert len(vertex_ids_list) == 3, "vertex_ids_list should have three elements."
    assert len(vertex_ids_list[0]) == 3 and len(vertex_ids_list[1]) == 3 and len(vertex_ids_list[2]) == 3, "Each element of vertex_ids_list should have three elements."

    center_positions: list[np.ndarray] = []
    local_orientations: list[np.ndarray] = []
    for vertex_ids in vertex_ids_list:
        center_position, local_orientation = get_position_and_orientation_of_single_triangle(smpl_vertices, vertex_ids, moving_average_window)
        center_positions.append(center_position) # (n_frames, xyz)
        local_orientations.append(local_orientation) # (n_frames, 3, 3)

    center_position = np.mean(center_positions, axis=0) # (n_frames, xyz)

    local_orientations = np.array(local_orientations).transpose(1, 0, 2, 3) # (n_frames, 3, 3, 3)
    mean_orientations = [R.from_matrix(local_orientation).mean() for local_orientation in local_orientations] # list[R], (n_frames,)
    local_orientation = np.array([mean_orientation.as_matrix() for mean_orientation in mean_orientations]) # (n_frames, 3, 3)

    return center_position, local_orientation


def get_central_triangle(vertex_ids: list[list[int]] | np.ndarray) -> list[int]:
    """ Get central triangle from triple triangles.

        Args:
            vertex_ids (list[list[int]]): three vertex indices of SMPL mesh.

        Returns:
            central_triangle (list[int]): central triangle.
    """
    # return vertex_ids if it is already single triangle.
    if isinstance(vertex_ids, np.ndarray) and vertex_ids.ndim == 1: 
        return vertex_ids.tolist()
    if isinstance(vertex_ids[0], int):
        return vertex_ids
    if isinstance(vertex_ids[0], list) and len(vertex_ids) == 1:
        return vertex_ids[0]

    assert len(vertex_ids) == 3, "vertex_ids should have three elements."
    assert len(vertex_ids[0]) == 3 and len(vertex_ids[1]) == 3 and len(vertex_ids[2]) == 3, "Each element of vertex_ids should have three elements."

    vertex_ids = np.array(vertex_ids).flatten()
    uniques, unique_counts = np.unique(vertex_ids, return_counts=True)
    return uniques[unique_counts == 2].tolist()



def extract_virtual_imu(
        smpl_vertices: np.ndarray,
        sensor_placement_map: dict[Union[int, str], Union[list[list[int]], np.ndarray]],
        dt: float = 1 / 30, 
        sampling_period = 1 / 100, 
        initialRotOffset: Optional[dict[int, R]] = None,
        moving_average_window: Optional[int] = None,
        use_triple_triangles: bool = False,
        verbose: bool = False
    ) -> dict[str, dict[str, np.ndarray]]:
    """ Extract virtual IMU data from given vertices.
        
        Args:
            smpl_vertices (n_frames, n_vertices, xyz): SMPL vertices. The last dimension should be xyz (3).
            sensor_placement_map (dict[Union[int, str], Union[list[int], np.ndarray]]): mapping between `sensor_name` and SMPL vertices. The keys are `sensor_name` or `sensor_id`. The values are three vertex indices of SMPL mesh.
            dt (float): time interval between frames in seconds.
            sampling_period (float): sampling period of virtual IMU in seconds.
            initialRotOffset (Optional[dict[int, R]]): initial rotation offset for each sensor.
            moving_average_window (Optional[int]): window size for moving average filter.
            use_triple_triangles (bool): use triple triangles if True.
            verbose (bool): print progress if True.

        Returns:
            result (dict): virtual IMU data. The keys are `"acc"` and `"gyro"`.
            - acc (dict): accelerometer data. The keys are `sensor_name`.
            - gyro (dict): gyroscope data. The keys are `sensor_name`.
            - position (dict): center position of three vertices. The keys are `sensor_name`.
            - orientation (dict): local orientation of three vertices. The keys are `sensor_name`.
    """
    timestamps = np.arange(0, len(smpl_vertices) * dt, dt)
    start_time, end_time = timestamps[0], timestamps[-1]
    
    sim = Simulation()
    result = {"acc": {}, "gyro": {}, "position": {}, "orientation": {}}

    imu_data: dict[Union[int, str], IdealIMU] = {}
    for sensor_id, vertex_ids in sensor_placement_map.items():

        if use_triple_triangles:
            center_position, local_orientation = get_position_and_orientation_of_triple_triangles(smpl_vertices, vertex_ids, moving_average_window)
        else:
            vertex_ids = get_central_triangle(vertex_ids)
            center_position, local_orientation = get_position_and_orientation_of_single_triangle(smpl_vertices, vertex_ids, moving_average_window)

        result["position"][sensor_id] = center_position
        result["orientation"][sensor_id] = local_orientation

        trajectory = SplinedTrajectory.fromArrays(
            time=timestamps,
            position=center_position.transpose(1, 0),
            rotation=rot_matrix_to_quat(local_orientation)
        )
        start_time = max(start_time, trajectory.startTime)
        end_time = min(end_time, trajectory.endTime)
 
        imu = IdealIMU(sim, trajectory)
        if initialRotOffset and sensor_id in initialRotOffset:
            rot = initialRotOffset[sensor_id]
            imu.accelerometer._rotationOffset = Quaternion(rot.as_quat()[3], *rot.as_quat()[:3])
            imu.gyroscope._rotationOffset = Quaternion(rot.as_quat()[3], *rot.as_quat()[:3])

        imu_data[sensor_id] = imu

        BasicIMUBehaviour(imu, samplingPeriod=sampling_period)

    sim.time = start_time
    sim.run(end_time, printProgress=verbose)
    
    
    for sensor_id, imu in imu_data.items():
        result["acc"][sensor_id] = imu.accelerometer.rawMeasurements.values.T
        result["gyro"][sensor_id] = imu.gyroscope.rawMeasurements.values.T

    return result
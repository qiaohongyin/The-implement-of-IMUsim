import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
import os
import pickle

from logging import getLogger

from ..sensor_unit import ACC_UNIT_TYPE, GYRO_UNIT_TYPE
from ..utils.get_rotation_dim import ROTATION_FORMAT
from .former_dataset import FormerDatasetBase, Sequence

logger = getLogger(__name__)


class TotalCaptureDataset(FormerDatasetBase):
    def __init__(
            self,
            path: str,
            sensor_placements_map: dict[str, list[int]],
            motion_frame_rate: int,
            sensor_frame_rate: int,
            virtual_frame_rate: int,
            acc_unit_in: ACC_UNIT_TYPE,
            gyro_unit_in: GYRO_UNIT_TYPE,
            use_triple_triangles: bool,
            root: str,
            predict_multiple_sensors: bool,
            z_normalize: bool,
            window_size: int,
            stride: int,
            rotation_format: ROTATION_FORMAT,
            calibrate_rotation: bool,
            transform_distribution: bool,
            subjects: list[str] = ["subject1"],
            ignore_sensor_placements: list[str] = [],
            acc_unit_out: ACC_UNIT_TYPE = "m/s^2",
            gyro_unit_out: GYRO_UNIT_TYPE = "rad/s",
            force_reload: bool = False,
            transform=None,
        ):

        super().__init__(
            path,
            sensor_placements_map,
            motion_frame_rate,
            sensor_frame_rate,
            virtual_frame_rate,
            acc_unit_in,
            gyro_unit_in,
            use_triple_triangles,
            root,
            predict_multiple_sensors,
            z_normalize,
            window_size,
            stride,
            rotation_format,
            calibrate_rotation,
            transform_distribution,
            subjects,
            ignore_sensor_placements,
            acc_unit_out,
            gyro_unit_out,
            force_reload,
            transform,
        )


    def read_real_data(self, subject: str) -> dict[str, Sequence]:

        sensor_files = os.listdir(f"{self.dataset_path}/sensors/{subject}")
        subject_data: dict[str, Sequence] = {}
        for sensor_file in sensor_files:
            logger.info(f"Loading {sensor_file}...")

            smpl_file = sensor_file.replace(".pkl", "_smpl.npz")
            if not os.path.exists(f"{self.dataset_path}/smpl_vertices/{subject}/{smpl_file}"):
                logger.info(f"{smpl_file} not found, skipping...")
                continue
            
            sensor_data = pickle.load(open(f"{self.dataset_path}/sensors/{subject}/{sensor_file}", "rb"))
            smpl_vertices = np.load(f"{self.dataset_path}/smpl_vertices/{subject}/{smpl_file}")
    
            acc_array = np.array([sensor_data[placement]["accel_xyz"] for placement in self.placements])
            acc_array = acc_array.transpose(1, 0, 2) # (n_placements, n_frames, xyz) -> (n_frames, n_placements, xyz)

            gyro_array = np.array([sensor_data[placement]["gyro_xyz"] for placement in self.placements])
            gyro_array = gyro_array.transpose(1, 0, 2)

            smpl_joints_rotvec = smpl_vertices["joints"][:, :24] # (n_frames, 24, xyz)
            former_data = Sequence(
                real_acc=acc_array,
                real_gyro=gyro_array,
                smpl_vertices=smpl_vertices["vertices"],
                smpl_joints=R.from_rotvec(smpl_joints_rotvec.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3),
            )

            session_name = sensor_file.split(".")[0]
            subject_data[session_name] = former_data

            logger.info(f"{subject}_{session_name} loaded: {len(acc_array)} frames.")

        return subject_data

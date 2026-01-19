import torch
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset
import os
from logging import getLogger

from ..sensor_unit import ACC_UNIT_TYPE, GYRO_UNIT_TYPE
from ..utils.get_rotation_dim import ROTATION_FORMAT
from ..utils.get_window_count import get_window_count, WindowIndex
from .former_dataset import FormerDatasetBase, Sequence
from .latter_dataset import LatterDatasetBase

logger = getLogger(__name__)


class MeidaiDataset(Dataset):
    def __init__(
            self,
            path: str,
            sensor_placements_map_former: dict[str, list[int]],
            sensor_positions_latter: np.ndarray, # (n_sensors, 3)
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
    ):
        self.subjects = subjects
        self.window_size = window_size
        self.stride = stride

        self.former_dataset = MeidaiDatasetFormer(
            path=path,
            sensor_placements_map=sensor_placements_map_former,
            motion_frame_rate=motion_frame_rate,
            sensor_frame_rate=sensor_frame_rate,
            virtual_frame_rate=virtual_frame_rate,
            acc_unit_in=acc_unit_in,
            gyro_unit_in=gyro_unit_in,
            use_triple_triangles=use_triple_triangles,
            root=root,
            predict_multiple_sensors=predict_multiple_sensors,
            z_normalize=z_normalize,
            window_size=window_size,
            stride=stride,
            rotation_format=rotation_format,
            calibrate_rotation=calibrate_rotation,
            transform_distribution=transform_distribution,
            subjects=subjects,
            ignore_sensor_placements=ignore_sensor_placements,
            acc_unit_out=acc_unit_out,
            gyro_unit_out=gyro_unit_out,
        )

        self.latter_dataset = MeidaiDatasetLatter(
            path=f"{path}/sensors",
            sensor_positions=sensor_positions_latter,
            window_size=window_size,
            stride=stride,
            real_frame_rate=sensor_frame_rate,
            virtual_frame_rate=virtual_frame_rate,
            acc_unit_in=acc_unit_in,
            gyro_unit_in=gyro_unit_in,
            root=root,
            z_normalize=z_normalize,
            subjects=subjects,
            acc_unit_out=acc_unit_out,
            gyro_unit_out=gyro_unit_out,
            rotation_format=rotation_format,
        )

        self.sync_windows()


    def sync_windows(self):
        dataset_former = self.former_dataset
        dataset_latter = self.latter_dataset
        window_indices_latter: list[WindowIndex] = []

        for subject in self.subjects:
            metadata = dataset_latter.meta_data_files[subject]
            sequences = metadata[dataset_latter.frame_rate_key]["sequences"]
            for seq in sequences:
                sequence_name = seq["path"].split("/")[-1].split(".")[0]
                key = f"{subject}_{sequence_name}"

                length_f = len(dataset_former.sequence_data[key].real_acc)
                window_count_f = get_window_count(length_f, self.window_size, self.stride)

                start_l, end_l, length_l = seq["start"], seq["end"], seq["length"]
                window_count_l = get_window_count(length_l, self.window_size, self.stride)

                assert window_count_f <= window_count_l # former windows should be less than or equal to latter windows
                offset = length_l - length_f

                starts = offset + start_l + np.arange(window_count_f) * self.stride
                ends = starts + self.window_size

                assert ends[-1] <= end_l

                window_indices_latter.extend([WindowIndex(subject, starts[w], ends[w]) for w in range(window_count_f)])

        self.latter_dataset.window_indices = window_indices_latter

        assert len(self.latter_dataset) == len(window_indices_latter)


    def __len__(self):
        return len(self.latter_dataset)


    def __getitem__(self, idx) -> dict[str, dict[str, np.ndarray]]:
        former_data = self.former_dataset._getitem_func_(idx)
        latter_data = self.latter_dataset[idx]

        return {
            "former": former_data,
            "latter": latter_data,
        }


class MeidaiDatasetFormer(FormerDatasetBase):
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

            subject_data: dict[str, Sequence] = {}
            sensor_files = os.listdir(f"{self.dataset_path}/sensors/{subject}")
            for sensor_file in sensor_files:
                logger.info(f"Loading {sensor_file}...")

                smpl_file = sensor_file.replace(".csv", "_smplx.npz")
                if not os.path.exists(f"{self.dataset_path}/smpl_vertices/{subject}/{smpl_file}"):
                    logger.info(f"{smpl_file} not found, skipping...")
                    continue
                
                sensor_data = pd.read_csv(f"{self.dataset_path}/sensors/{subject}/{sensor_file}")
                smpl_data = np.load(f"{self.dataset_path}/smpl_vertices/{subject}/{smpl_file}")
                smpl_vertices = smpl_data["vertices"]
                smpl_joints = smpl_data["joints"]
        
                acc_array = np.array([sensor_data[[f"{placement}_accx", f"{placement}_accy", f"{placement}_accz"]].values for placement in self.placements])
                acc_array = acc_array.transpose(1, 0, 2) # (n_placements, n_frames, xyz) -> (n_frames, n_placements, xyz)

                gyro_array = np.array([sensor_data[[f"{placement}_gyrox", f"{placement}_gyroy", f"{placement}_gyroz"]].values for placement in self.placements])
                gyro_array = gyro_array.transpose(1, 0, 2)

                sensor_duration = len(sensor_data) * (1 / self.sensor_frame_rate)
                motion_duration = len(smpl_vertices) * (1 / self.motion_frame_rate)

                if sensor_duration > motion_duration:
                    logger.info(f"Sensor data is longer than motion data: {sensor_duration:.2f}s -> {motion_duration:.2f}s.")
                    new_length = np.ceil(motion_duration * self.sensor_frame_rate).astype(int).item()
                    logger.info(f"Trimming sensor data: {len(acc_array)} -> {new_length} frames...")
                    acc_array = acc_array[:new_length] # (n_frames, n_placements, xyz)
                    gyro_array = gyro_array[:new_length]
                elif sensor_duration < motion_duration:
                    logger.info(f"Motion data is longer than sensor data: {motion_duration:.2f}s -> {sensor_duration:.2f}s.")
                    new_length = np.ceil(sensor_duration * self.motion_frame_rate).astype(int).item()
                    logger.info(f"Trimming motion data: {len(smpl_vertices)} -> {new_length} frames...")
                    smpl_vertices = smpl_vertices[:new_length] # (n_frames, n_vertices, xyz)
                    smpl_joints = smpl_joints[:new_length]

                smpl_joints_rotvec = smpl_joints[:, :24] # (n_frames, 24, xyz)
                former_data = Sequence(
                    real_acc=acc_array,
                    real_gyro=gyro_array,
                    smpl_vertices=smpl_vertices,
                    smpl_joints=R.from_rotvec(smpl_joints_rotvec.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3),
                )

                session_name = sensor_file.split(".")[0]
                subject_data[session_name] = former_data
                logger.info(f"{subject}_{session_name} loaded: {len(acc_array)} frames.")

            return subject_data


class MeidaiDatasetLatter(LatterDatasetBase):
    def __init__(
            self, 
            path: str,
            sensor_positions: np.ndarray, # (n_sensors, 3)
            window_size: int,
            stride: int,
            real_frame_rate: int,
            virtual_frame_rate: int,
            acc_unit_in: ACC_UNIT_TYPE,
            gyro_unit_in: GYRO_UNIT_TYPE,
            root: str,
            z_normalize: bool,
            subjects: list[str] = ["subject1"],
            acc_unit_out: ACC_UNIT_TYPE = "m/s^2",
            gyro_unit_out: GYRO_UNIT_TYPE = "rad/s",
            rotation_format: ROTATION_FORMAT = "matrix",
            transform=None, 
            pre_transform=None,
    ):
        super().__init__(
            path,
            sensor_positions,
            subjects,
            window_size,
            stride,
            real_frame_rate,
            virtual_frame_rate,
            acc_unit_in,
            gyro_unit_in,
            root,
            z_normalize,
            acc_unit_out,
            gyro_unit_out,
            rotation_format,
            transform,
            pre_transform,
        )


    def get_raw_filepaths_of(self, dataset_root, subject):
        subject_path = os.path.join(dataset_root, subject)
        return [os.path.join(subject_path, data_file) for data_file in os.listdir(subject_path)]
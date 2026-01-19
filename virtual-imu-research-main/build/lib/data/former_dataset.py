import torch
import numpy as np
from scipy.spatial.transform import Rotation as R
import os
import sys
import multiprocessing
import pickle

from logging import getLogger
from dataclasses import dataclass

from ..sensor_unit import get_acc_unit_scale, get_gyro_unit_scale, ACC_UNIT_TYPE, GYRO_UNIT_TYPE
from ..smplx.normalize_smplx_vertices import normalize_coords_with_initial_body_orientation, get_root_translation
from ..smplx.get_relative_positions import get_relative_positions
from ..smplx.get_ground_distance import get_ground_distance
from ..simulation import extract_virtual_imu
from ..calculation import calculate_rotation_offset
from ..utils.get_rotation_dim import ROTATION_FORMAT
from ..utils.transform_distribution import transform_distribution, get_transform_distribution_params
from ..utils.generate_unique_key_from_params import generate_unique_key_from_params
from ..utils.get_window_count import get_window_count, WindowIndex
from ..utils.resampling import resample_signals, resample_rotations_2d
from ..utils.init_multiprocessing import init_logger, get_multiprocessing_logger

logger = getLogger(__name__)


@dataclass
class Sequence:
    real_acc: np.ndarray
    """Real accelerometer data. Shape: (n_frames, n_placements, 3)"""
    real_gyro: np.ndarray
    """Real gyroscope data. Shape: (n_frames, n_placements, 3)"""

    smpl_joints: np.ndarray
    """SMPL joints. Shape: (n_frames, 24, 3, 3)"""
    smpl_vertices: np.ndarray
    """SMPL vertices. Shape: (n_frames, n_vertices, 3)"""

    virtual_acc: np.ndarray = None
    """Virtual accelerometer data. Shape: (n_frames, n_placements, 3)"""
    virtual_gyro: np.ndarray = None
    """Virtual gyroscope data. Shape: (n_frames, n_placements, 3)"""

    trajectory_positions: np.ndarray = None
    """Trajectory positions. Shape: (n_frames, n_placements, 3)"""
    trajectory_orientations: np.ndarray = None
    """Trajectory orientations. Shape: (n_frames, n_placements, 3, 3)"""
    relative_positions: np.ndarray = None
    """Relative positions. Shape: (n_frames, n_placements, 3)"""
    root_translation: np.ndarray = None
    """Root translations. Shape: (n_frames, 3)"""
    ground_distance: np.ndarray = None
    """Ground distances. Shape: (n_frames, 2)"""


@dataclass
class SimulationResult:
    key: str
    """Key of the sequence data."""
    acc: np.ndarray
    """Virtual Accelerometer data. Shape: (n_frames, n_placements, 3)"""
    gyro: np.ndarray
    """Virtual Gyroscope data. Shape: (n_frames, n_placements, 3)"""
    positions: np.ndarray
    """Position data. Shape: (n_frames, n_placements, 3)"""
    orientations: np.ndarray
    """Orientation data. Shape: (n_frames, n_placements, 3, 3)"""
    relative_positions: np.ndarray
    """Relative positions. Shape: (n_frames, n_placements, 3)"""
    root_translation: np.ndarray
    """Root translations. Shape: (n_frames, 3)"""
    ground_distance: np.ndarray
    """Ground distances. Shape: (n_frames, 2)"""

# @dataclass
# class FormerData:
#     real_acc: torch.Tensor
#     """Real accelerometer data. Shape: (window_size, n_placements, 3)"""
#     real_gyro: torch.Tensor
#     """Real gyroscope data. Shape: (window_size, n_placements, 3)"""
#     smpl_joints: torch.Tensor
#     """SMPL joints. Shape: (window_size, 24, 3, 3)"""
#     virtual_acc: torch.Tensor
#     """Virtual accelerometer data. Shape: (window_size, n_placements, 3)"""
#     virtual_gyro: torch.Tensor
#     """Virtual gyroscope data. Shape: (window_size, n_placements, 3)"""
#     trajectory_positions: torch.Tensor
#     """Trajectory positions. Shape: (window_size, n_placements, 3)"""
#     trajectory_orientations: torch.Tensor
#     """Trajectory orientations. Shape: (window_size, n_placements, 3, 3)"""


# @dataclass
# class FormerDataBatch:
#     real_acc: torch.Tensor
#     """Real accelerometer data. Shape: (batch_size, window_size, n_placements, 3)"""
#     real_gyro: torch.Tensor
#     """Real gyroscope data. Shape: (batch_size, window_size, n_placements, 3)"""
#     smpl_joints: torch.Tensor
#     """SMPL joints. Shape: (batch_size, window_size, 24, 3, 3)"""
#     virtual_acc: torch.Tensor
#     """Virtual accelerometer data. Shape: (batch_size, window_size, n_placements, 3)"""
#     virtual_gyro: torch.Tensor
#     """Virtual gyroscope data. Shape: (batch_size, window_size, n_placements, 3)"""
#     trajectory_positions: torch.Tensor
#     """Trajectory positions. Shape: (batch_size, window_size, n_placements, 3)"""
#     trajectory_orientations: torch.Tensor
#     """Trajectory orientations. Shape: (batch_size, window_size, n_placements, 3, 3)"""


class FormerDatasetBase(torch.utils.data.Dataset):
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
            subjects: list[str],
            ignore_sensor_placements: list[str] = [],
            acc_unit_out: ACC_UNIT_TYPE = "m/s^2",
            gyro_unit_out: GYRO_UNIT_TYPE = "rad/s",
            force_reload: bool = False,
            transform=None,
        ):
        
        # parameters used for preprocessing
        self.dataset_path = path
        self.sensor_placements_map = sensor_placements_map
        self.placements = list(self.sensor_placements_map.keys())
        self.motion_frame_rate = motion_frame_rate
        self.sensor_frame_rate = sensor_frame_rate
        self.virtual_frame_rate = virtual_frame_rate
        self.acc_unit_in: ACC_UNIT_TYPE = acc_unit_in
        self.acc_unit_out: ACC_UNIT_TYPE = acc_unit_out # this is not used for unique key generation
        self.gyro_unit_in: GYRO_UNIT_TYPE = gyro_unit_in
        self.gyro_unit_out: GYRO_UNIT_TYPE = gyro_unit_out # this is not used for unique key generation
        self.use_triple_triangles = use_triple_triangles
        self.root = root

        logger.info(f"Dataset key: {self.dataset_key}")

        # parameters not used for preprocessing
        self.predict_multiple_sensors = predict_multiple_sensors
        self.z_normalize: bool = z_normalize
        self.window_size: int = window_size
        self.stride: int = stride
        self.rotation_format: ROTATION_FORMAT = rotation_format
        self.calibrate_rotation = calibrate_rotation
        self.transform_distribution = transform_distribution

        self.subjects = subjects
        self.subject_sessions: dict[str, list[str]] = {}

        self.sequence_data: dict[str, Sequence] = {}
        """Data dictionary. Key: f"{subject}_{session}"""

        self.rotation_offsets: dict[str, dict[str, R]] = {}
        self.z_norm_params: dict[str, np.ndarray] = {}

        for subject in subjects:
            if not force_reload and os.path.exists(self.get_preprocessed_data_path(subject)):
                self.load_processed_data_of(subject)
            else:
                self.preprocess(subject)
                self.save_processed_data_of(subject)

        self.setup_windows()

        if len(ignore_sensor_placements) > 0:
            self._drop_placements(ignore_sensor_placements)

        self.apply_scaling()

        if self.calibrate_rotation:
            self.apply_calibrate_rotation()

        if self.transform_distribution:
            self.apply_transform_distribution()

        if self.z_normalize:
            self.apply_normalization()

        self.transform = transform


    @property
    def dataset_key(self) -> str:
        params = {
            "dataset_path": self.dataset_path,
            "sensor_placements_map": self.sensor_placements_map,
            "motion_frame_rate": self.motion_frame_rate,
            "sensor_frame_rate": self.sensor_frame_rate,
            "virtual_frame_rate": self.virtual_frame_rate,
            "acc_unit_in": self.acc_unit_in,
            "gyro_unit_in": self.gyro_unit_in,
            "use_triple_triangles": self.use_triple_triangles,
        }
        return generate_unique_key_from_params(params)


    @property
    def processed_dir(self) -> str:
        return os.path.join(self.root, self.dataset_key)
    

    def keys(self, subject: str | None = None) -> list[str]:
        if subject:
            return [f"{subject}_{s}" for s in self.subject_sessions[subject]]
        else:
            return list(self.sequence_data.keys())


    def get_preprocessed_data_path(self, subject: str) -> str:
        return f"{self.processed_dir}/{subject}.pkl"

    
    def preprocess(self, subject: str):
        logger.info(f"Preprocessing data for {subject}...")

        self.load_real_data(subject)
        self.resample_real_sensor_data(subject)
        self.resample_motion_data(subject)
        self.simulate_virtual_data(subject)
        self.align_data_lengths(subject)

        logger.info(f"Preprocessing done for {subject}.")

    def save_processed_data_of(self, subject: str):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

        data_path = self.get_preprocessed_data_path(subject)
        logger.info(f"Saving processed data of {subject} to {data_path}...")

        keys = self.keys(subject)

        pickle.dump({
            "subject_sessions": self.subject_sessions[subject],
            "real_acc": {key: self.sequence_data[key].real_acc for key in keys},
            "real_gyro": {key: self.sequence_data[key].real_gyro for key in keys},
            "virtual_acc": {key: self.sequence_data[key].virtual_acc for key in keys},
            "virtual_gyro": {key: self.sequence_data[key].virtual_gyro for key in keys},
            "trajectory_positions": {key: self.sequence_data[key].trajectory_positions for key in keys},
            "trajectory_orientations": {key: self.sequence_data[key].trajectory_orientations for key in keys},
            "relative_positions": {key: self.sequence_data[key].relative_positions for key in keys},
            "root_translation": {key: self.sequence_data[key].root_translation for key in keys},
            "ground_distance": {key: self.sequence_data[key].ground_distance for key in keys},
            "smpl_joints": {key: self.sequence_data[key].smpl_joints for key in keys},
            "smpl_vertices": {key: self.sequence_data[key].smpl_vertices for key in keys},
        }, open(data_path, "wb"))


    def load_processed_data_of(self, subject: str):
        data_path = self.get_preprocessed_data_path(subject)
        logger.info(f"Loading processed data from {data_path}...")
        data = pickle.load(open(data_path, "rb"))

        self.subject_sessions[subject] = data["subject_sessions"]

        for key in self.keys(subject):
            self.sequence_data[key] = Sequence(
                real_acc=data["real_acc"][key],
                real_gyro=data["real_gyro"][key],
                virtual_acc=data["virtual_acc"][key],
                virtual_gyro=data["virtual_gyro"][key],
                trajectory_positions=data["trajectory_positions"][key],
                trajectory_orientations=data["trajectory_orientations"][key],
                relative_positions=data["relative_positions"][key],
                root_translation=data["root_translation"][key],
                ground_distance=data["ground_distance"][key],
                smpl_joints=data["smpl_joints"][key],
                smpl_vertices=data["smpl_vertices"][key],
            )

        logger.info(f"Processed data loaded for {subject}.")


    def simulate_virtual_data(self, subject: str):
        # simulate virtual IMU data
        smpl_vertices = {key: self.sequence_data[key].smpl_vertices for key in self.keys(subject)}

        args = []
        for key, vertices in smpl_vertices.items():
            args.append((key, vertices, self.sensor_placements_map, self.motion_frame_rate, self.virtual_frame_rate, self.use_triple_triangles))

        worker_count = min(multiprocessing.cpu_count() - 4, len(args))
        with multiprocessing.Pool(worker_count, initializer=init_logger) as pool:
            results = pool.starmap(simulate_sequence_data, args)

        for result in results:
            key = result.key
            self.sequence_data[key].virtual_acc = result.acc
            self.sequence_data[key].virtual_gyro = result.gyro
            self.sequence_data[key].trajectory_positions = result.positions
            self.sequence_data[key].trajectory_orientations = result.orientations
            self.sequence_data[key].relative_positions = result.relative_positions
            self.sequence_data[key].root_translation = result.root_translation
            self.sequence_data[key].ground_distance = result.ground_distance


    def align_data_lengths(self, subject: str):
        sessions = self.subject_sessions[subject]
        # align the length of real and virtual data
        for key in [f"{subject}_{s}" for s in sessions]:
            min_length = min(len(self.sequence_data[key].real_acc), len(self.sequence_data[key].virtual_acc))
            self.sequence_data[key].real_acc = self.sequence_data[key].real_acc[-min_length:]
            self.sequence_data[key].real_gyro = self.sequence_data[key].real_gyro[-min_length:]
            self.sequence_data[key].virtual_acc = self.sequence_data[key].virtual_acc[-min_length:]
            self.sequence_data[key].virtual_gyro = self.sequence_data[key].virtual_gyro[-min_length:]
            self.sequence_data[key].trajectory_positions = self.sequence_data[key].trajectory_positions[-min_length:]
            self.sequence_data[key].trajectory_orientations = self.sequence_data[key].trajectory_orientations[-min_length:]
            self.sequence_data[key].smpl_joints = self.sequence_data[key].smpl_joints[-min_length:]



    def apply_calibrate_rotation(self):

        # calculate rotation offsets for each subject
        for key in self.keys():
            # concatenate all data: (sum of n_frames, n_placements, xyz)
            real_acc = self.sequence_data[key].real_acc # (n_frames, n_placements, xyz)
            real_gyro = self.sequence_data[key].real_gyro
            virtual_acc = self.sequence_data[key].virtual_acc
            virtual_gyro = self.sequence_data[key].virtual_gyro

            real_signal = np.concatenate([real_acc, real_gyro], axis=0) # (sum_frames, n_placements, xyz)
            virtual_signal = np.concatenate([virtual_acc, virtual_gyro], axis=0)

            rotations: dict[str, R] = {}
            for p, placement in enumerate(self.placements):
                real_signal_p = real_signal[:, p] # (sum_frames, xyz)
                virtual_signal_p = virtual_signal[:, p] # (sum_frames, xyz)
                rot = calculate_rotation_offset(real_signal_p, virtual_signal_p, window_size=1, normalize=False)

                rotations[placement] = rot

                if not self.calibrate_rotation:
                    continue

                virtual_acc_p = rot.apply(virtual_acc[:, p])
                virtual_gyro_p = rot.apply(virtual_gyro[:, p])
                
                self.sequence_data[key].virtual_acc[:, p] = virtual_acc_p
                self.sequence_data[key].virtual_gyro[:, p] = virtual_gyro_p
            
            self.rotation_offsets[key] = rotations


    def apply_transform_distribution(self):
        for key in self.keys():
            real_acc = self.sequence_data[key].real_acc # (n_frames, n_placements, xyz)
            real_gyro = self.sequence_data[key].real_gyro
            virtual_acc = self.sequence_data[key].virtual_acc
            virtual_gyro = self.sequence_data[key].virtual_gyro

            for p, placement in enumerate(self.placements):
                for i in range(3): # xyz
                    virtual_acc[:, p, i] = transform_distribution(virtual_acc[:, p, i], real_acc[:, p, i], num_percentiles=101)
                    virtual_gyro[:, p, i] = transform_distribution(virtual_gyro[:, p, i], real_gyro[:, p, i], num_percentiles=101)

            self.sequence_data[key].virtual_acc = virtual_acc
            self.sequence_data[key].virtual_gyro = virtual_gyro

        
    def get_distribution_params(self):
        n_placements = len(self.placements)
        real_acc_all = np.concatenate([self.sequence_data[key].real_acc for key in self.keys()], axis=0).reshape(-1, n_placements, 3) # (sum_frames, n_placements, xyz)
        real_gyro_all = np.concatenate([self.sequence_data[key].real_gyro for key in self.keys()], axis=0).reshape(-1, n_placements, 3) # (sum_frames, n_placements, xyz)

        params = {"acc": [], "gyro": []}

        for p in range(n_placements):
            real_acc_p = real_acc_all[:, p] # (sum_frames, xyz)
            real_gyro_p = real_gyro_all[:, p]

            params_p_acc, params_p_gyro = [], []
            for i in range(3):
                params_p_acc.append(get_transform_distribution_params(real_acc_p[:, i]))
                params_p_gyro.append(get_transform_distribution_params(real_gyro_p[:, i]))

            params["acc"].append(params_p_acc)
            params["gyro"].append(params_p_gyro)

        params["acc"] = np.array(params["acc"]) # (n_placements, 3, num_percentiles)
        params["gyro"] = np.array(params["gyro"])

        return params


    def load_real_data(self, subject: str):
        subject_data = self.read_real_data(subject)
        for session, data in subject_data.items():
            key = f"{subject}_{session}"
            self.sequence_data[key] = data

        self.subject_sessions[subject] = list(subject_data.keys())


    def read_real_data(self, subject: str) -> dict[str, Sequence]:
        """ Read real sensor data and SMPL data of the subject.
        This method must be implemented in the subclass.

        Args:
            subject (str): Subject name.

        Returns:
            dict[str, FormerData]: Dictionary containing real sensor data and SMPL data. Key should be `f"{session}"`.
        """
        raise NotImplementedError("read_real_data method must be implemented in the subclass.")
    

    def resample_real_sensor_data(self, subject: str):
        src_frame_rate = self.sensor_frame_rate
        dst_frame_rate = self.virtual_frame_rate

        if src_frame_rate == dst_frame_rate:
            return
        
        logger.info(f"Resampling real data of {subject} from {src_frame_rate}Hz to {dst_frame_rate}Hz...")

        n_placements = len(self.placements)
        sessions = self.subject_sessions[subject]

        for key in [f"{subject}_{s}" for s in sessions]:
            real_acc = self.sequence_data[key].real_acc # (n_frames, n_placements, xyz)
            real_gyro = self.sequence_data[key].real_gyro

            real_acc_resampled = resample_signals(real_acc.reshape(-1, n_placements * 3), src_frame_rate, dst_frame_rate)
            real_gyro_resampled = resample_signals(real_gyro.reshape(-1, n_placements * 3), src_frame_rate, dst_frame_rate)

            self.sequence_data[key].real_acc = real_acc_resampled.reshape(-1, n_placements, 3)
            self.sequence_data[key].real_gyro = real_gyro_resampled.reshape(-1, n_placements, 3)


    def resample_motion_data(self, subject: str):
        src_frame_rate = self.motion_frame_rate
        dst_frame_rate = self.virtual_frame_rate

        if src_frame_rate == dst_frame_rate:
            return
        
        logger.info(f"Resampling SMPL data of {subject} from {src_frame_rate}Hz to {dst_frame_rate}Hz...")

        sessions = self.subject_sessions[subject]

        for key in [f"{subject}_{s}" for s in sessions]:
            smpl_joints = self.sequence_data[key].smpl_joints # (n_frames, 24, 3, 3)
            resampled_joints = resample_rotations_2d(smpl_joints, src_frame_rate, dst_frame_rate)
            self.sequence_data[key].smpl_joints = resampled_joints # (new_n_frames, 24, 3, 3)

            smpl_vertices = self.sequence_data[key].smpl_vertices # (n_frames, n_vertices, 3)
            n_vertices = smpl_vertices.shape[1]
            resampled_vertices = resample_signals(smpl_vertices.reshape(-1, n_vertices * 3), src_frame_rate, dst_frame_rate)
            self.sequence_data[key].smpl_vertices = resampled_vertices.reshape(-1, n_vertices, 3) # (new_n_frames, n_vertices, 3)


    def setup_windows(self):
        window_indices = []
        for key in self.keys():
            window_count = get_window_count(len(self.sequence_data[key].real_acc), self.window_size, self.stride)
            for i in range(window_count):
                start_idx = i * self.stride
                end_idx = i * self.stride + self.window_size
                window_indices.append(WindowIndex(key, start_idx, end_idx))

        self.window_indices: list[WindowIndex] = window_indices


    def apply_normalization(self, z_norm_params: dict[str, np.ndarray] = None):
        self.z_normalize = True

        if self.z_norm_params:
            logger.info("Denormalizing data...")
            for key in self.keys():
                self.sequence_data[key].real_acc = self.sequence_data[key].real_acc * self.z_norm_params["real_acc_std"] + self.z_norm_params["real_acc_mean"]
                self.sequence_data[key].real_gyro = self.sequence_data[key].real_gyro * self.z_norm_params["real_gyro_std"] + self.z_norm_params["real_gyro_mean"]
                self.sequence_data[key].virtual_acc = self.sequence_data[key].virtual_acc * self.z_norm_params["virtual_acc_std"] + self.z_norm_params["virtual_acc_mean"]
                self.sequence_data[key].virtual_gyro = self.sequence_data[key].virtual_gyro * self.z_norm_params["virtual_gyro_std"] + self.z_norm_params["virtual_gyro_mean"]
                self.sequence_data[key].trajectory_positions = self.sequence_data[key].trajectory_positions * self.z_norm_params["trajectory_positions_std"] + self.z_norm_params["trajectory_positions_mean"]
                self.sequence_data[key].relative_positions = self.sequence_data[key].relative_positions * self.z_norm_params["relative_positions_std"] + self.z_norm_params["relative_positions_mean"]
                self.sequence_data[key].root_translation = self.sequence_data[key].root_translation * self.z_norm_params["root_translation_std"] + self.z_norm_params["root_translation_mean"]
                self.sequence_data[key].ground_distance = self.sequence_data[key].ground_distance * self.z_norm_params["ground_distance_std"] + self.z_norm_params["ground_distance_mean"]

        logger.info("Applying z-normalization...")

        if not z_norm_params:
            real_acc_all = np.concatenate([self.sequence_data[key].real_acc for key in self.keys()], axis=0).reshape(-1, 3) # (sum_frames * n_placements, xyz)
            real_acc_mean, real_acc_std = real_acc_all.mean(axis=0), real_acc_all.std(axis=0) # (xyz)
            
            real_gyro_all = np.concatenate([self.sequence_data[key].real_gyro for key in self.keys()], axis=0).reshape(-1, 3)
            real_gyro_mean, real_gyro_std = real_gyro_all.mean(axis=0), real_gyro_all.std(axis=0) # (xyz)

            virtual_acc_all = np.concatenate([self.sequence_data[key].virtual_acc for key in self.keys()], axis=0).reshape(-1, 3)
            virtual_acc_mean, virtual_acc_std = virtual_acc_all.mean(axis=0), virtual_acc_all.std(axis=0) # (xyz)

            virtual_gyro_all = np.concatenate([self.sequence_data[key].virtual_gyro for key in self.keys()], axis=0).reshape(-1, 3)
            virtual_gyro_mean, virtual_gyro_std = virtual_gyro_all.mean(axis=0), virtual_gyro_all.std(axis=0) # (xyz)

            trajectory_positions_all = np.concatenate([self.sequence_data[key].trajectory_positions for key in self.keys()], axis=0).reshape(-1, 3)
            trajectory_positions_mean, trajectory_positions_std = trajectory_positions_all.mean(axis=0), trajectory_positions_all.std(axis=0) # (xyz)

            relative_positions_all = np.concatenate([self.sequence_data[key].relative_positions for key in self.keys()], axis=0).reshape(-1, 3)
            relative_positions_mean, relative_positions_std = relative_positions_all.mean(axis=0), relative_positions_all.std(axis=0) # (xyz)

            root_translation_all = np.concatenate([self.sequence_data[key].root_translation for key in self.keys()], axis=0).reshape(-1, 3)
            root_translation_mean, root_translation_std = root_translation_all.mean(axis=0), root_translation_all.std(axis=0)

            ground_distance_all = np.concatenate([self.sequence_data[key].ground_distance for key in self.keys()], axis=0).reshape(-1, 2) # (sum_frames, 2)
            ground_distance_mean, ground_distance_std = ground_distance_all.mean(axis=0), ground_distance_all.std(axis=0) # (2,)

            self.z_norm_params: dict[str, np.ndarray] = {
                "real_acc_mean": real_acc_mean, # (xyz)
                "real_acc_std": real_acc_std,
                "real_gyro_mean": real_gyro_mean,
                "real_gyro_std": real_gyro_std,
                "virtual_acc_mean": virtual_acc_mean,
                "virtual_acc_std": virtual_acc_std,
                "virtual_gyro_mean": virtual_gyro_mean,
                "virtual_gyro_std": virtual_gyro_std,
                "trajectory_positions_mean": trajectory_positions_mean,
                "trajectory_positions_std": trajectory_positions_std,
                "relative_positions_mean": relative_positions_mean,
                "relative_positions_std": relative_positions_std,
                "root_translation_mean": root_translation_mean,
                "root_translation_std": root_translation_std,
                "ground_distance_mean": ground_distance_mean,
                "ground_distance_std": ground_distance_std,
            }
        else:
            real_acc_mean = z_norm_params["real_acc_mean"]
            real_acc_std = z_norm_params["real_acc_std"]
            real_gyro_mean = z_norm_params["real_gyro_mean"]
            real_gyro_std = z_norm_params["real_gyro_std"]
            virtual_acc_mean = z_norm_params["virtual_acc_mean"]
            virtual_acc_std = z_norm_params["virtual_acc_std"]
            virtual_gyro_mean = z_norm_params["virtual_gyro_mean"]
            virtual_gyro_std = z_norm_params["virtual_gyro_std"]
            trajectory_positions_mean = z_norm_params["trajectory_positions_mean"]
            trajectory_positions_std = z_norm_params["trajectory_positions_std"]
            relative_positions_mean = z_norm_params["relative_positions_mean"]
            relative_positions_std = z_norm_params["relative_positions_std"]
            root_translation_mean = z_norm_params["root_translation_mean"]
            root_translation_std = z_norm_params["root_translation_std"]
            ground_distance_mean = z_norm_params["ground_distance_mean"]
            ground_distance_std = z_norm_params["ground_distance_std"]

        for key in self.keys():
            self.sequence_data[key].real_acc = (self.sequence_data[key].real_acc - real_acc_mean) / real_acc_std
            self.sequence_data[key].real_gyro = (self.sequence_data[key].real_gyro - real_gyro_mean) / real_gyro_std
            self.sequence_data[key].virtual_acc = (self.sequence_data[key].virtual_acc - virtual_acc_mean) / virtual_acc_std
            self.sequence_data[key].virtual_gyro = (self.sequence_data[key].virtual_gyro - virtual_gyro_mean) / virtual_gyro_std
            self.sequence_data[key].trajectory_positions = (self.sequence_data[key].trajectory_positions - trajectory_positions_mean) / trajectory_positions_std
            self.sequence_data[key].relative_positions = (self.sequence_data[key].relative_positions - relative_positions_mean) / relative_positions_std
            self.sequence_data[key].root_translation = (self.sequence_data[key].root_translation - root_translation_mean) / root_translation_std
            self.sequence_data[key].ground_distance = (self.sequence_data[key].ground_distance - ground_distance_mean) / ground_distance_std


    def apply_scaling(self):
        logger.info(f"Applying scaling from [{self.acc_unit_in}] to [{self.acc_unit_out}] and [{self.gyro_unit_in}] to [{self.gyro_unit_out}]...")

        real_acc_scale = get_acc_unit_scale(from_unit=self.acc_unit_in, to_unit=self.acc_unit_out)
        real_gyro_scale = get_gyro_unit_scale(from_unit=self.gyro_unit_in, to_unit=self.gyro_unit_out)
        virtual_acc_scale = get_acc_unit_scale(from_unit="m/s^2", to_unit=self.acc_unit_out)
        virtual_gyro_scale = get_gyro_unit_scale(from_unit="rad/s", to_unit=self.gyro_unit_out)

        for key in self.keys():
            self.sequence_data[key].real_acc *= real_acc_scale
            self.sequence_data[key].real_gyro *= real_gyro_scale
            self.sequence_data[key].virtual_acc *= virtual_acc_scale
            self.sequence_data[key].virtual_gyro *= virtual_gyro_scale

        self.acc_unit_in = self.acc_unit_out
        self.gyro_unit_in = self.gyro_unit_out

    
    def _drop_placements(self, ignored: list[str]):
        placement_mask = [p not in ignored for p in self.placements]
        self.placements = [p for p in self.placements if p not in ignored]
        self.sensor_placements_map = {k: v for k, v in self.sensor_placements_map.items() if k not in ignored}

        for key in self.keys():
            self.sequence_data[key].real_acc = self.sequence_data[key].real_acc[:, placement_mask]
            self.sequence_data[key].real_gyro = self.sequence_data[key].real_gyro[:, placement_mask]
            self.sequence_data[key].virtual_acc = self.sequence_data[key].virtual_acc[:, placement_mask]
            self.sequence_data[key].virtual_gyro = self.sequence_data[key].virtual_gyro[:, placement_mask]
            self.sequence_data[key].trajectory_positions = self.sequence_data[key].trajectory_positions[:, placement_mask]
            self.sequence_data[key].trajectory_orientations = self.sequence_data[key].trajectory_orientations[:, placement_mask]
            self.sequence_data[key].relative_positions = self.sequence_data[key].relative_positions[:, placement_mask]


    def __len__(self) -> int:
        if self.predict_multiple_sensors:
            return len(self.window_indices)

        return len(self.window_indices) * len(self.placements)    
    

    def _getitem_func_(self, idx: int) -> dict[str, torch.Tensor]:
        window_index = self.window_indices[idx]
        key = window_index.key
        start_idx = window_index.start
        end_idx = window_index.end

        seq = self.sequence_data[key]
        real_acc = seq.real_acc[start_idx:end_idx] # (window_size, n_placements, xyz)
        real_gyro = seq.real_gyro[start_idx:end_idx]
        virtual_acc = seq.virtual_acc[start_idx:end_idx]
        virtual_gyro = seq.virtual_gyro[start_idx:end_idx]
        traj_position = seq.trajectory_positions[start_idx:end_idx] # (window_size, n_placements, xyz)
        traj_orientation = seq.trajectory_orientations[start_idx:end_idx] # (window_size, n_placements, 3, 3)
        joint_rot = seq.smpl_joints[start_idx:end_idx] # (window_size, 24, 3, 3)
        relative_pos = seq.relative_positions[start_idx:end_idx] # (window_size, n_placements, xyz)
        root_trans = seq.root_translation[start_idx:end_idx] # (window_size, xyz)
        ground_distance = seq.ground_distance[start_idx:end_idx] # (window_size, 2)

        joint_rot = joint_rot.reshape(-1, 3, 3)
        traj_orientation = traj_orientation.reshape(-1, 3, 3)
        if self.rotation_format == "matrix":
            joint_rot = joint_rot.reshape(self.window_size, 24, 3, 3)
            traj_orientation = traj_orientation.reshape(self.window_size, len(self.placements), 3 * 3)
        elif self.rotation_format == "rotvec":
            joint_rot = R.from_matrix(joint_rot).as_rotvec().reshape(self.window_size, 24, 3)
            traj_orientation = R.from_matrix(traj_orientation).as_rotvec().reshape(self.window_size, len(self.placements), 3)
        elif self.rotation_format == "quat":
            joint_rot = R.from_matrix(joint_rot).as_quat().reshape(self.window_size, 24, 4)
            traj_orientation = R.from_matrix(traj_orientation).as_quat().reshape(self.window_size, len(self.placements), 4)
        else:
            raise ValueError(f"Invalid rotation format: {self.rotation_format}")
        

        real_acc = torch.tensor(real_acc, dtype=torch.float32)
        real_gyro = torch.tensor(real_gyro, dtype=torch.float32)
        virtual_acc = torch.tensor(virtual_acc, dtype=torch.float32)
        virtual_gyro = torch.tensor(virtual_gyro, dtype=torch.float32)
        traj_position = torch.tensor(traj_position, dtype=torch.float32)
        traj_orientation = torch.tensor(traj_orientation, dtype=torch.float32)
        joint_rot = torch.tensor(joint_rot, dtype=torch.float32)
        relative_pos = torch.tensor(relative_pos, dtype=torch.float32)
        root_trans = torch.tensor(root_trans, dtype=torch.float32)
        ground_distance = torch.tensor(ground_distance, dtype=torch.float32)

        return {
            "real_acc": real_acc, # (window_size, n_placements, 3)
            "real_gyro": real_gyro, # (window_size, n_placements, 3)
            "virtual_acc": virtual_acc, # (window_size, n_placements, 3)
            "virtual_gyro": virtual_gyro, # (window_size, n_placements, 3)
            "trajectory_pos": traj_position, # (window_size, n_placements, 3)
            "trajectory_rot": traj_orientation, # (window_size, n_placements, 3 * 3)
            "joints": joint_rot,
            "relative_pos": relative_pos, # (window_size, n_placements, 3)
            "root_trans": root_trans, # (window_size, 3)
            "ground_distance": ground_distance, # (window_size, 2)
        }


    def __getitem__(self, idx: int):
        if self.predict_multiple_sensors:
            result = self._getitem_func_(idx)
        else:
            placement_idx = idx % len(self.placements)
            data = self._getitem_func_(idx // len(self.placements))
            data["real_acc"] = data["real_acc"][:, placement_idx:placement_idx+1] # (window_size, 1, 3)
            data["real_gyro"] = data["real_gyro"][:, placement_idx:placement_idx+1] # (window_size, 1, 3)
            data["virtual_acc"] = data["virtual_acc"][:, placement_idx:placement_idx+1] # (window_size, 1, 3)
            data["virtual_gyro"] = data["virtual_gyro"][:, placement_idx:placement_idx+1] # (window_size, 1, 3)
            data["trajectory_pos"] = data["trajectory_pos"][:, placement_idx:placement_idx+1] # (window_size, 1, 3)
            data["trajectory_rot"] = data["trajectory_rot"][:, placement_idx:placement_idx+1] # (window_size, 1, 3 * 3)
            data["relative_pos"] = data["relative_pos"][:, placement_idx:placement_idx+1] # (window_size, 1, 3)
            result = {**data, "placement_idx": placement_idx}
        
        if self.transform:
            result = self.transform(result)

        return result
    

def simulate_sequence_data(
        key: str,
        vertices: np.ndarray,
        sensor_placements_map: dict[str, list[int]],
        motion_frame_rate: int,
        virtual_frame_rate: int,
        use_triple_triangles: bool = False,
 ):
    logger = get_multiprocessing_logger()
    try:
        placements = list(sensor_placements_map.keys())
        vertices = normalize_coords_with_initial_body_orientation(vertices)
        root_trans = get_root_translation(vertices) # (n_frames-1, 3)

        logger.info(f"Simulating virtual data for {key}...")
        virtual_data = extract_virtual_imu(
            smpl_vertices=vertices, 
            sensor_placement_map=sensor_placements_map, 
            dt=1/motion_frame_rate,
            sampling_period=1/virtual_frame_rate,
            use_triple_triangles=use_triple_triangles,
        )

        acc_array = np.array([virtual_data["acc"][placement] for placement in placements])
        acc_array = acc_array.transpose(1, 0, 2) # (n_frames, n_placements, xyz)
        gyro_array = np.array([virtual_data["gyro"][placement] for placement in placements])
        gyro_array = gyro_array.transpose(1, 0, 2)
        logger.info(f"{key} simulated: {acc_array.shape[0]} frames")
        
        position_array = np.array([virtual_data["position"][placement] for placement in placements])
        position_array = position_array.transpose(1, 0, 2) # (n_frames, n_placements, xyz)
        orientation_array = np.array([virtual_data["orientation"][placement] for placement in placements])
        orientation_array = orientation_array.transpose(1, 0, 2, 3) # (n_frames, n_placements, 3, 3)

        relative_positions = get_relative_positions(vertices, sensor_placements_map) # (n_frames, n_placements, xyz)

        ground_distance = get_ground_distance(vertices) # (n_frames, 2)

        min_length = min(len(acc_array), len(gyro_array))

        return SimulationResult(
            key=key,
            acc=acc_array[-min_length:],
            gyro=gyro_array[-min_length:],
            positions=position_array[-min_length:],
            orientations=orientation_array[-min_length:],
            relative_positions=relative_positions[-min_length:],
            root_translation=root_trans[-min_length:],
            ground_distance=ground_distance[-min_length:],
        )
    except Exception as e:
        logger.error(f"Error occurred while simulating virtual data for {key}: {e}")
        raise e
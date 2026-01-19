import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
import torch
from torch_geometric.data import Data as PyGData, Dataset as PyGDataset
import os
import yaml
import multiprocessing
from logging import getLogger, StreamHandler, Formatter
from abc import ABC, abstractmethod

from ..sensor_unit import get_acc_unit_scale, get_gyro_unit_scale, ACC_UNIT_TYPE, GYRO_UNIT_TYPE
from ..utils.get_rotation_dim import ROTATION_FORMAT
from ..utils.generate_unique_key_from_params import generate_unique_key_from_params
from ..utils.get_window_count import get_window_count, WindowIndex
from ..utils.aggregate_stats import aggregate_means, aggregate_stds
from ..utils.resampling import resample_signals

logger = getLogger(__name__)


class LatterDatasetBase(PyGDataset, ABC):
    def __init__(
            self, 
            path: str,
            sensor_positions: np.ndarray, # (n_sensors, 3)
            subjects: list[str],
            window_size: int,
            stride: int,
            real_frame_rate: int,
            virtual_frame_rate: int,
            acc_unit_in: ACC_UNIT_TYPE,
            gyro_unit_in: GYRO_UNIT_TYPE,
            root: str,
            z_normalize: bool,
            acc_unit_out: ACC_UNIT_TYPE = "m/s^2",
            gyro_unit_out: GYRO_UNIT_TYPE = "rad/s",
            rotation_format: ROTATION_FORMAT = "matrix",
            transform=None, 
            pre_transform=None,
        ):

        self.dataset_path = path
        self.real_frame_rate = real_frame_rate
        self.virtual_frame_rate = virtual_frame_rate
        self.acc_unit_in: ACC_UNIT_TYPE = acc_unit_in
        self.acc_unit_out: ACC_UNIT_TYPE = acc_unit_out
        self.gyro_unit_in: GYRO_UNIT_TYPE = gyro_unit_in
        self.gyro_unit_out: GYRO_UNIT_TYPE = gyro_unit_out
        self.rotation_format = rotation_format

        params = {
            "dataset_path": self.dataset_path,
            "sensor_positions": sensor_positions.tolist(),
            "real_frame_rate": self.real_frame_rate,
            "acc_unit_in": self.acc_unit_in,
            "acc_unit_out": self.acc_unit_out, # TODO: 
            "gyro_unit_in": self.gyro_unit_in,
            "gyro_unit_out": self.gyro_unit_out, # TODO:
            "rotation_format": self.rotation_format, # TODO:
        }
        dataset_key = generate_unique_key_from_params(params)
        logger.info(f"Dataset key: {dataset_key}")

        self.subjects = subjects
        self.num_sensors = sensor_positions.shape[0]
        self.sensor_positions = torch.tensor(sensor_positions, dtype=torch.float) # (n_sensors, 3)
        self.edge_index = torch.tensor(create_edge_index(sensor_positions), dtype=torch.long) # (2, n_edges)

        super(LatterDatasetBase, self).__init__(f"{root}/{dataset_key}", transform, pre_transform, force_reload=False) 

        self.window_size = window_size
        self.stride = stride
        self.z_normalize = z_normalize
        self.z_norm_params: dict[str, np.ndarray] = {}

        self.setup_data()
        self.setup_windows()

        if self.z_normalize:
            self.init_normalization()

    
    def read_metadata(self, subject: str) -> dict:
        with open(os.path.join(self.processed_dir, subject, "meta_data.yaml"), "r") as f:
            metadata = yaml.safe_load(f)
        return metadata


    def read_memmap_file(self, subject: str, file_name: str) -> np.memmap:
        memmap_file_path = os.path.join(self.processed_dir, subject, self.frame_rate_key, file_name)
        sum_length = self.meta_data_files[subject][self.frame_rate_key]["sum_lengths"]
        return np.memmap(memmap_file_path, dtype=np.float32, mode="r", shape=(self.num_sensors, 3, sum_length))


    def setup_data(self):
        self.meta_data_files = {subject: self.read_metadata(subject) for subject in self.subjects}

        self.acc_files = {subject: self.read_memmap_file(subject, "all_acc.memmap") for subject in self.subjects}
        self.gyro_files = {subject: self.read_memmap_file(subject, "all_gyro.memmap") for subject in self.subjects}
        
        sensor_rotations_files = {subject: np.load(os.path.join(self.processed_dir, subject, "sensor_rotations.npy")) for subject in self.subjects}
        self.sensor_rotations_files = {subject: torch.from_numpy(sensor_rotations_files[subject]).float() for subject in self.subjects}

        edge_attr_files = {subject: np.load(os.path.join(self.processed_dir, subject, "edge_attr.npy")) for subject in self.subjects}
        self.edge_attr_files = {subject: torch.from_numpy(edge_attr_files[subject]).float() for subject in self.subjects}
        self.node_sensor_labels = torch.tensor([n for n in range(self.num_sensors)], dtype=torch.long) # (n_sensors, )


    def setup_windows(self):
        window_indices: list[WindowIndex] = []

        for subject in self.subjects:
            metadata = self.meta_data_files[subject]
            sequences = metadata[self.frame_rate_key]["sequences"]
            for i in range(len(sequences)):
                session_length = sequences[i]["length"]
                session_start = sequences[i]["start"]
                window_count = get_window_count(session_length, self.window_size, self.stride)
                starts = session_start + np.arange(window_count) * self.stride
                ends = starts + self.window_size
                window_indices.extend([WindowIndex(subject, starts[w], ends[w]) for w in range(window_count)])
        
        self.window_indices = window_indices


    def len(self):
        return len(self.window_indices)


    def get(self, idx) -> PyGData:
        window_index = self.window_indices[idx]
        subject = window_index.key
        start = window_index.start
        end = window_index.end

        acc = self.acc_files[subject][:, :, start:end] # (n_sensors, 3, window_size)
        gyro = self.gyro_files[subject][:, :, start:end] # (n_sensors, 3, window_size)

        if self.z_normalize:
            acc = (acc - self.z_norm_params["acc_mean"]) / self.z_norm_params["acc_std"] 
            gyro = (gyro - self.z_norm_params["gyro_mean"]) / self.z_norm_params["gyro_std"]

        acc = torch.tensor(acc, dtype=torch.float) # (n_sensors, 3, window_size)
        gyro = torch.tensor(gyro, dtype=torch.float)
        node_attr = torch.cat([acc, gyro], dim=1) # (n_sensors, 2 * 3, n_frames)

        return PyGData(
            x=node_attr,
            edge_index=self.edge_index,
            edge_attr=self.edge_attr_files[subject],
            y=node_attr,
            pos=self.sensor_positions,
            sensor_rotations=self.sensor_rotations_files[subject],
            node_sensor_labels=self.node_sensor_labels,
        )


    @property
    def raw_file_names(self):
        return []
    
    @property
    def frame_rate_key(self):
        if self.virtual_frame_rate == self.real_frame_rate:
            return "original"
        return get_resampled_key(self.virtual_frame_rate)

    
    @property
    def processed_file_names(self):
        if hasattr(self, "_processed_file_names"):
            return self._processed_file_names
        
        file_names = []
        for subject in self.subjects:
            subject_path = os.path.join(self.processed_dir, subject)
            file_names.append(os.path.join(subject_path, self.frame_rate_key, "all_acc.memmap"))
            file_names.append(os.path.join(subject_path, self.frame_rate_key, "all_gyro.memmap"))
            file_names.append(os.path.join(subject_path, "meta_data.yaml"))
            file_names.append(os.path.join(subject_path, "sensor_rotations.npy"))
            file_names.append(os.path.join(subject_path, "edge_attr.npy"))
        self._processed_file_names = file_names
        return file_names
    

    @abstractmethod
    def get_raw_filepaths_of(self, dataset_root: str, subject: str) -> list[str]:
        """ Get raw file paths of a subject in the dataset

        Args:
            dataset_root: path to the dataset
            subject: subject name

        Returns:
            file_paths: list of file paths
        """
        raise NotImplementedError


    def process(self):
        # TODO: not apply unit conversion here
        logger.info(f"Acc: [{self.acc_unit_in}] -> [{self.acc_unit_out}]")
        logger.info(f"Gyro: [{self.gyro_unit_in}] -> [{self.gyro_unit_out}]")
        acc_unit_scale = get_acc_unit_scale(self.acc_unit_in, self.acc_unit_out)
        gyro_unit_scale = get_gyro_unit_scale(self.gyro_unit_in, self.gyro_unit_out)

        edge_index = create_edge_index(self.sensor_positions) # (2, n_edges)
        edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)

        num_workers = min(multiprocessing.cpu_count(), len(self.subjects))

        args = [
            (
                subject, 
                self.get_raw_filepaths_of(self.dataset_path, subject),
                self.processed_dir, 
                self.sensor_positions, 
                acc_unit_scale, 
                gyro_unit_scale, 
            )
            for subject in self.subjects
        ]
        with multiprocessing.Pool(processes=num_workers, initializer=init_logger) as pool:
            logger.info("Creating memmap files...")
            pool.starmap(create_memmap_file, args)

        args = [
            (
                subject, 
                self.processed_dir, 
                self.sensor_positions, 
                edge_index_tensor, 
                self.rotation_format,
            )
            for subject in self.subjects
        ]
        with multiprocessing.Pool(processes=num_workers, initializer=init_logger) as pool:
            logger.info("Creating edge files...")
            pool.starmap(create_edge_file, args)

        if self.virtual_frame_rate == self.real_frame_rate:
            return

        args = [
            (
                subject, 
                self.real_frame_rate, 
                self.virtual_frame_rate, 
                self.processed_dir,
            )
            for subject in self.subjects
        ]
        with multiprocessing.Pool(processes=num_workers, initializer=init_logger) as pool:
            logger.info("Creating resampled memmap files...")
            pool.starmap(create_resampled_memmap_file, args)


    def init_normalization(self, z_norm_params: dict[str, np.ndarray] | None = None):
        if not self.z_normalize:
            return

        if not z_norm_params:
            logger.info("Initializing normalization parameters...")
            stats = {
                "acc_means": [],
                "acc_stds": [],
                "gyro_means": [],
                "gyro_stds": [],
                "lengths": [],
            }

            for subject in self.subjects:
                acc = self.acc_files[subject] # (n_sensors, 3, n_frames)
                gyro = self.gyro_files[subject] # (n_sensors, 3, n_frames)

                acc_mean = acc.mean(axis=(0, 2)) # (3, )
                acc_std = acc.std(axis=(0, 2))
                gyro_mean = gyro.mean(axis=(0, 2))
                gyro_std = gyro.std(axis=(0, 2))
                length = acc.shape[0] * acc.shape[2] # n_sensors * n_frames
                
                stats["acc_means"].append(acc_mean)
                stats["acc_stds"].append(acc_std)
                stats["gyro_means"].append(gyro_mean)
                stats["gyro_stds"].append(gyro_std)
                stats["lengths"].append(length)

            acc_means = np.stack(stats["acc_means"]) # (n_subjects, 3)
            acc_stds = np.stack(stats["acc_stds"])
            gyro_means = np.stack(stats["gyro_means"])
            gyro_stds = np.stack(stats["gyro_stds"])
            lengths = np.array(stats["lengths"]) # (n_subjects, )

            self.z_norm_params = {
                "acc_mean": aggregate_means(acc_means, lengths).reshape(1, 3, 1),
                "acc_std": aggregate_stds(acc_stds, acc_means, lengths).reshape(1, 3, 1),
                "gyro_mean": aggregate_means(gyro_means, lengths).reshape(1, 3, 1),
                "gyro_std": aggregate_stds(gyro_stds, gyro_means, lengths).reshape(1, 3, 1),
            }
        else:
            logger.info("Using provided normalization parameters...")
            self.z_norm_params = z_norm_params


def init_logger():
    logger = multiprocessing.get_logger()
    logger.setLevel("INFO")
    handler = StreamHandler()
    handler.setFormatter(Formatter("[%(asctime)s][%(name)s][pid:%(process)d][%(levelname)s] - %(message)s"))
    logger.addHandler(handler)
    
    return logger


def create_memmap_file(
        subject: str,
        raw_file_paths: list[str],
        processed_dir: str,
        sensor_positions_tensor: torch.Tensor,
        acc_unit_scale: float,
        gyro_unit_scale: float,
):
    logger = multiprocessing.get_logger()
    try:
        save_dir = os.path.join(processed_dir, subject)

        memmap_file_path_acc = os.path.join(save_dir, "original", "all_acc.memmap")
        memmap_file_path_gyro = os.path.join(save_dir, "original", "all_gyro.memmap")
        meta_data_path = os.path.join(save_dir, "meta_data.yaml")

        if os.path.exists(memmap_file_path_acc) and os.path.exists(memmap_file_path_gyro) and os.path.exists(meta_data_path):
            return
        
        acc_all = []
        gyro_all = []
        sequences: list[dict[str, str | int]] = []

        for file_path in raw_file_paths:
            csv_data = pd.read_csv(file_path)
            csv_data = csv_data[[col for col in csv_data.columns if "acc" in col or "gyro" in col]]
            acc_list = []
            gyro_list = []

            if pd.isnull(csv_data).values.any():
                seamless_count = count_seamless_nan(csv_data)
                if seamless_count > len(csv_data) * 0.05:
                    logger.warning(f"{file_path}: too many NaNs found ({seamless_count}). Filling with zeros.")
                    csv_data[csv_data.isna()] = 0
                else:
                    logger.info(f"{file_path}: {seamless_count} consecutive NaNs found and interpolated")
                    csv_data = csv_data.interpolate(method="spline", order=3, limit_direction="both", limit=seamless_count)
            
            for i in range(sensor_positions_tensor.shape[0]):
                acc_list.append(csv_data[[f"{i}_accx", f"{i}_accy", f"{i}_accz"]].values * acc_unit_scale)
                gyro_list.append(csv_data[[f"{i}_gyrox", f"{i}_gyroy", f"{i}_gyroz"]].values * gyro_unit_scale)
            

            acc = np.array(acc_list).transpose(1, 0, 2) # (n_frames, n_sensors, 3)
            gyro = np.array(gyro_list).transpose(1, 0, 2) # (n_frames, n_sensors, 3)
            
            acc_all.append(acc)
            gyro_all.append(gyro)
            
            num_frames = acc.shape[0]
            start_idx = sequences[-1]["end"] if sequences else 0
            end_idx = start_idx + num_frames
            sequences.append({
                "start": start_idx,
                "end": end_idx,
                "length": num_frames,
                "path": file_path,
            })
        acc = np.concatenate(acc_all, axis=0) # (sum(n_frames), n_sensors, 3)
        gyro = np.concatenate(gyro_all, axis=0) # (sum(n_frames), n_sensors, 3)
        
        # create save_dir
        os.makedirs(os.path.join(save_dir, "original"), exist_ok=True)

        # save meta_data
        meta_data = {
            "subject": subject,
            "num_sensors": sensor_positions_tensor.shape[0],
            "num_sequences": len(sequences),
            "original": {
                "sum_lengths": acc.shape[0],
                "sequences": sequences,
            },
        }
        with open(meta_data_path, "w") as f:
            yaml.safe_dump(meta_data, f)
        logger.info(f"{subject}: meta_data.yaml saved!")

        # save acc and gyro memmap files
        acc = acc.transpose(1, 2, 0) # (n_sensors, 3, sum(n_frames))
        with open(memmap_file_path_acc, "wb") as f:
            f.write(acc.astype(np.float32).tobytes())

        gyro = gyro.transpose(1, 2, 0) # (n_sensors, 3, sum(n_frames))
        with open(memmap_file_path_gyro, "wb") as f:
            f.write(gyro.astype(np.float32).tobytes())

    except Exception as e:
        logger.error(f"{subject}: {e}")
        raise e
    

def create_edge_file(
    subject: str,
    processed_dir: str,
    sensor_positions_tensor: torch.Tensor,
    edge_index_tensor: torch.Tensor,
    rotation_format: ROTATION_FORMAT,
):
    logger = multiprocessing.get_logger()
    try:
        save_dir = os.path.join(processed_dir, subject)

        sensor_rotations_path = os.path.join(save_dir, "sensor_rotations.npy")
        edge_attr_path = os.path.join(save_dir, "edge_attr.npy")

        if os.path.exists(sensor_rotations_path) and os.path.exists(edge_attr_path):
            return

        if os.path.exists(sensor_rotations_path):
            sensor_rotations = np.load(sensor_rotations_path)
        else: 
            with open(os.path.join(save_dir, "meta_data.yaml"), "r") as f:
                metadata = yaml.safe_load(f)
            num_sensors = metadata["num_sensors"]
            length = metadata["original"]["sum_lengths"]
            acc_all = np.memmap(os.path.join(save_dir, "original", "all_acc.memmap"), dtype=np.float32, mode="r", shape=(num_sensors, 3, length))
            gyro_all = np.memmap(os.path.join(save_dir, "original", "all_gyro.memmap"), dtype=np.float32, mode="r", shape=(num_sensors, 3, length))

            acc_all = acc_all.transpose(2, 0, 1) # (n_frames, n_sensors, 3)
            gyro_all = gyro_all.transpose(2, 0, 1)

            sensor_rotations = get_sensor_rotations_matrix(acc_all, gyro_all, rotation_format) # (n_sensors, n_sensors, 3, 3)
            np.save(sensor_rotations_path, sensor_rotations)

        sensor_rotations_tensor = torch.from_numpy(sensor_rotations)
        edge_attr_tensor = create_edge_attr(edge_index_tensor, sensor_positions_tensor, sensor_rotations_tensor) # (n_edges, 9 + 1)
        np.save(edge_attr_path, edge_attr_tensor.numpy().astype(np.float32))

    except Exception as e:
        logger.error(f"{subject}: {e}")
        raise e


def get_resampled_key(resample_frame_rate: int) -> str:
    return f"resampled_{resample_frame_rate}"


def create_resampled_memmap_file(
        subject: str,
        src_frame_rate: int,
        dst_frame_rate: int,
        processed_dir: str,
):
    logger = multiprocessing.get_logger()
    try:
        save_dir = os.path.join(processed_dir, subject)
        resampled_key = get_resampled_key(dst_frame_rate)
        resampled_dir = os.path.join(save_dir, resampled_key)

        memmap_file_path_acc = os.path.join(resampled_dir, "all_acc.memmap")
        memmap_file_path_gyro = os.path.join(resampled_dir, "all_gyro.memmap")

        if os.path.exists(memmap_file_path_acc) and os.path.exists(memmap_file_path_gyro):
            return
        
        logger.info(f"{subject}: Creating resampled memmap files from {src_frame_rate}Hz to {dst_frame_rate}Hz...")
        
        metadata_path = os.path.join(save_dir, "meta_data.yaml")
        with open(metadata_path, "r") as f:
            metadata = yaml.safe_load(f)

        num_sensors = metadata["num_sensors"]
        original_sum_lengths = metadata["original"]["sum_lengths"]
        acc_all = np.memmap(os.path.join(save_dir, "original", "all_acc.memmap"), dtype=np.float32, mode="r", shape=(num_sensors, 3, original_sum_lengths))
        gyro_all = np.memmap(os.path.join(save_dir, "original", "all_gyro.memmap"), dtype=np.float32, mode="r", shape=(num_sensors, 3, original_sum_lengths))
        acc_all = acc_all.transpose(2, 0, 1) # (n_frames, n_sensors, 3)
        gyro_all = gyro_all.transpose(2, 0, 1)

        acc_all_resampled = []
        gyro_all_resampled = []
        metadata[resampled_key] = {
            "sum_lengths": 0,
            "frame_rate": dst_frame_rate,
            "sequences": [],
        }
        for seq in metadata["original"]["sequences"]:
            start = seq["start"]
            end = seq["end"]
            length = seq["length"]

            acc = acc_all[start:end].reshape(length, num_sensors * 3)
            gyro = gyro_all[start:end].reshape(length, num_sensors * 3)

            resampled_acc = resample_signals(acc, src_frame_rate, dst_frame_rate).reshape(-1, num_sensors, 3)
            resampled_gyro = resample_signals(gyro, src_frame_rate, dst_frame_rate).reshape(-1, num_sensors, 3)

            acc_all_resampled.append(resampled_acc) # (new_length, n_sensors, 3)
            gyro_all_resampled.append(resampled_gyro)

            new_length = len(resampled_acc)
            metadata[resampled_key]["sequences"].append({
                "start": metadata[resampled_key]["sum_lengths"],
                "end": metadata[resampled_key]["sum_lengths"] + new_length,
                "length": new_length,
                "path": seq["path"],
            })
            metadata[resampled_key]["sum_lengths"] += new_length

        acc_all_resampled = np.concatenate(acc_all_resampled, axis=0).transpose(1, 2, 0) # (n_sensors, 3, sum_lengths)
        gyro_all_resampled = np.concatenate(gyro_all_resampled, axis=0).transpose(1, 2, 0)

        os.makedirs(resampled_dir, exist_ok=True)

        with open(memmap_file_path_acc, "wb") as f:
            f.write(acc_all_resampled.astype(np.float32).tobytes())

        with open(memmap_file_path_gyro, "wb") as f:
            f.write(gyro_all_resampled.astype(np.float32).tobytes())

        with open(metadata_path, "w") as f:
            yaml.safe_dump(metadata, f)

        logger.info(f"{subject}: Resampled memmap files saved!")

    except Exception as e:
        logger.error(f"{subject}: {e}")
        raise e




def create_edge_index(positions: np.ndarray, k: int = 10) -> np.ndarray:
    """
    Create edge index from nodes
    Args:
        positions: (n_nodes, 3) array of node positions
        k: number of nearest neighbors to consider
    Returns:
        edge_index: (2, E) array
    """
    edge_index = []
    for i, pos in enumerate(positions):
        dist = np.linalg.norm(positions - pos, axis=1)
        nearest_nodes = np.argsort(dist)[1:k + 1]
        edge_index.extend([(i, j) for j in nearest_nodes])
    return np.array(edge_index).T


def create_edge_attr(edge_index: torch.Tensor, positions: torch.Tensor, sensor_rotations_matrix: torch.Tensor) -> torch.Tensor:
    """
    Create edge attribute from edge index and nodes
    Args:
        edge_index: (2, E) array
        positions: (n_sensor, 3) array of node positions
        sensor_rotations_matrix: (n_sensor, n_sensor, 3, 3) array of sensor rotations matrix
    Returns:
        edge_attr: (E, 9 + 1) array (rotation + distance)
    """
    edge_attr = []
    for i, j in edge_index.T:
        rotation = sensor_rotations_matrix[i, j] # (3, 3) or (4, ) or (3, )
        distance = torch.linalg.norm(positions[i] - positions[j])
        edge_attr.append(torch.cat([rotation.flatten(), distance.view(1)]))

    return torch.stack(edge_attr) # (E, 9 + 1) or (E, 4 + 1) or (E, 3 + 1)


def get_sensor_rotations_matrix(acc: np.ndarray, gyro: np.ndarray, rotation_format: ROTATION_FORMAT = "matrix") -> np.ndarray:
    """
    Calculate sensor rotations from accelerometer and gyroscope signals
    Args:
        acc: (n_frames, n_sensor, 3) array
        gyro: (n_frames, n_sensor, 3) array
    Returns:
        rotations: (n_sensor, n_sensor, 3, 3) array
    """
    sensor_count = acc.shape[1]
    rotations = []
    for i in range(sensor_count):
        rotations.append([])
        for j in range(sensor_count):
            signal_i = np.concatenate([acc[:, i], gyro[:, i]], axis=0) # (2 * n_frames, 3)
            signal_j = np.concatenate([acc[:, j], gyro[:, j]], axis=0)
            rotation = R.align_vectors(signal_i, signal_j)[0]

            if rotation_format == "rotvec":
                rotation = rotation.as_rotvec()
            elif rotation_format == "quat":
                rotation = rotation.as_quat()
            else:
                rotation = rotation.as_matrix()

            rotations[-1].append(rotation)
    return np.array(rotations) # (n_sensor, n_sensor, 3, 3) or (n_sensor, n_sensor, 3) or (n_sensor, n_sensor, 4)


def create_node_attr(acc: torch.Tensor, gyro: torch.Tensor) -> torch.Tensor:
    """
    Create node attribute from nodes
    Args:
        acc: (n_frames, n_sensor, 3) array
        gyro: (n_frames, n_sensor, 3) array
    Returns:
        node_attr: (n_sensor, 2 * 3, n_frames) array
    """
    acc = acc.permute(1, 2, 0) # (n_sensor, 3, n_frames)
    gyro = gyro.permute(1, 2, 0) # (n_sensor, 3, n_frames)

    signal = torch.cat([acc, gyro], dim=1) # (n_sensor, 2 * 3, n_frames)
    return signal


def count_seamless_nan(df: pd.DataFrame) -> int:
    count = 0
    for i in range(df.shape[1]):
        col_data = df.iloc[:, i]
        mask = col_data.isna()
        if mask.sum() == 0:
            continue
        groups = (mask != mask.shift()).cumsum()
        groups = groups[mask]
        nan_counts = col_data[mask].groupby(groups).size()
        
        count = max(count, nan_counts.max())
    return int(count)
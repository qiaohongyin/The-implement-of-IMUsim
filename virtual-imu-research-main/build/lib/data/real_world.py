import torch
import pandas as pd
import numpy as np
from numpy.lib.npyio import NpzFile
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d
from torch.utils.data import Dataset
import os
import yaml
from omegaconf import OmegaConf, DictConfig

from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Literal, get_args
from logging import getLogger

from ..plmodules.dclsa import DCLSAPL
from ..data.datamodules.total_capture import TotalCaptureDataModule
from ..utils.transform_distribution import transform_distribution, get_transform_distribution_params
from ..sensor_unit import get_acc_unit_scale, get_gyro_unit_scale, ACC_UNIT_TYPE, GYRO_UNIT_TYPE
from ..utils.get_window_count import get_window_count, WindowIndex 
from ..utils.transform_distribution import apply_transform_distribution_xyz


logger = getLogger(__name__)

REAL_WORLD_SENSOR_PLACEMENTS = Literal["chest", "forearm", "head", "shin", "thigh", "upperarm", "waist"]
REAL_WORLD_LABELS = Literal["walking", "running", "sitting", "standing", "lying", "up_stairs", "down_stairs", "jumping"]


@dataclass
class Sequence:
    acc: np.ndarray
    """(n_frames, n_placements, 3)"""
    gyro: np.ndarray
    """(n_frames, n_placements, 3)"""
    label: REAL_WORLD_LABELS
    """Label of the sequence"""
    label_index: int
    """Index of the label"""
    acc_path: str
    """Path to the accelerometer data"""
    gyro_path: str
    """Path to the gyroscope data"""


class HARDatasetBase(Dataset, ABC):
    def __init__(
        self, 
        window_size: int, 
        stride: int,
        z_normalize: bool, 
        virtual_frame_rate: int, 
        acc_unit_in: ACC_UNIT_TYPE, 
        gyro_unit_in: GYRO_UNIT_TYPE, 
        acc_unit_out: ACC_UNIT_TYPE="m/s^2", 
        gyro_unit_out: GYRO_UNIT_TYPE="rad/s",
        placements: list[REAL_WORLD_SENSOR_PLACEMENTS] = ["forearm"],
        subjects: list[str] | None = None,
    ):
        self.window_size = window_size
        self.stride = stride
        self.z_normalize = z_normalize
        self.virtual_frame_rate = virtual_frame_rate
        self.acc_unit_in = acc_unit_in
        self.gyro_unit_in = gyro_unit_in
        self.acc_unit_out = acc_unit_out
        self.gyro_unit_out = gyro_unit_out
        self.placements = placements
        self.subjects = subjects
        self.sequence_data: dict[str, Sequence] = {}

        self.load_data()

        self.setup_windows()

        self.apply_z_normalize()


    def keys(self) -> list[str]:
        return list(self.sequence_data.keys())


    @abstractmethod
    def load_data(self):
        """Load data from the path and store it in self.sequence_data"""
        raise NotImplementedError


    def setup_windows(self):
        self.window_indices: list[WindowIndex] = []
        for key, sequence in self.sequence_data.items():
            window_count = get_window_count(
                length=len(sequence.acc),
                window_size=self.window_size,
                stride=self.stride,
            )
            for i in range(window_count):
                start = i * self.stride
                end = start + self.window_size
                self.window_indices.append(WindowIndex(key=key, start=start, end=end))
    

    def apply_z_normalize(self):
        if not self.z_normalize:
            return

        acc_mean = np.mean([sequence.acc for sequence in self.sequence_data.values()], axis=0) # (n_placements, 3)
        acc_std = np.std([sequence.acc for sequence in self.sequence_data.values()], axis=0)
        gyro_mean = np.mean([sequence.gyro for sequence in self.sequence_data.values()], axis=0)
        gyro_std = np.std([sequence.gyro for sequence in self.sequence_data.values()], axis=0)

        for key, sequence in self.sequence_data.items():
            sequence.acc = (sequence.acc - acc_mean) / acc_std
            sequence.gyro = (sequence.gyro - gyro_mean) / gyro_std


    def __len__(self):
        return len(self.window_indices)
    

    def __getitem__(self, idx):
        window_index: WindowIndex = self.window_indices[idx]
        key = window_index.key
        start = window_index.start
        end = window_index.end

        sequence = self.sequence_data[key]
        acc = sequence.acc[start:end]
        gyro = sequence.gyro[start:end]

        return {
            "acc": torch.tensor(acc, dtype=torch.float32), # (window_size, n_placements, 3)
            "gyro": torch.tensor(gyro, dtype=torch.float32), # (window_size, n_placements, 3)
            "label": torch.full((self.window_size,), sequence.label_index, dtype=torch.long), # (window_size, )
        }
    

    def get_distribution_params(self):
        n_placements = len(self.placements)
        real_acc_all = np.concatenate([self.sequence_data[key].acc for key in self.keys()], axis=0).reshape(-1, n_placements, 3) # (sum_frames, n_placements, xyz)
        real_gyro_all = np.concatenate([self.sequence_data[key].gyro for key in self.keys()], axis=0).reshape(-1, n_placements, 3) # (sum_frames, n_placements, xyz)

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
    

    def apply_distribution_params(
            self,
            distribution_params: dict[str, np.ndarray],
        ):

        num_placements = len(self.placements)
        for key in self.keys():
            acc = self.sequence_data[key].acc # (n_frames, n_placements, 3)
            gyro = self.sequence_data[key].gyro # (n_frames, n_placements, 3)
            for p in range(num_placements):
                
                acc_p = apply_transform_distribution_xyz(
                    acc[:, p], # (n_frames, 3)
                    distribution_params["acc"][p] # (3, num_percentiles)
                ) 
                gyro_p = apply_transform_distribution_xyz(
                    gyro[:, p], # (n_frames, 3)
                    distribution_params["gyro"][p] # (3, num_percentiles)
                )

                self.sequence_data[key].acc[:, p] = acc_p
                self.sequence_data[key].gyro[:, p] = gyro_p




class RealWorldDataset(HARDatasetBase):
    def __init__(
        self, 
        path: str, 
        window_size: int, 
        stride: int,
        z_normalize: bool, 
        virtual_frame_rate: int, 
        acc_unit_in: ACC_UNIT_TYPE, 
        gyro_unit_in: GYRO_UNIT_TYPE, 
        acc_unit_out: ACC_UNIT_TYPE="m/s^2", 
        gyro_unit_out: GYRO_UNIT_TYPE="rad/s",
        placements: list[REAL_WORLD_SENSOR_PLACEMENTS] = ["forearm"],
        subjects: list[str] | None = None,
    ):
        self.path = path
        super().__init__(
            window_size=window_size,
            stride=stride,
            z_normalize=z_normalize,
            virtual_frame_rate=virtual_frame_rate,
            acc_unit_in=acc_unit_in,
            gyro_unit_in=gyro_unit_in,
            acc_unit_out=acc_unit_out,
            gyro_unit_out=gyro_unit_out,
            placements=placements,
            subjects=subjects,
        )


    def load_data(self):
        with open(os.path.join(self.path, "metadata.yaml"), "r") as f:
            self.meta_data = yaml.safe_load(f)

        if self.subjects is not None:
            self.subjects = [subject for subject in self.subjects if subject in self.meta_data["subjects"]]
        else:
            self.subjects = list(self.meta_data["subjects"].keys())

        metadata = self.meta_data["subjects"]
        self.sequence_data: dict[str, Sequence] = {}
        for subject in self.subjects:
            for acc_key in metadata[subject].keys():
                if not "acc_" in acc_key:
                    continue
                gyro_key = acc_key.replace("acc", "gyr")

                label = get_label_name(acc_key)
                acc_list = []
                gyro_list = []
                for placement in self.placements:
                    if not placement in metadata[subject][acc_key]:
                        logger.warning(f"Placement {placement} not found in {acc_key} for {subject}")
                        break

                    info = metadata[subject][acc_key][placement]
                    acc = pd.read_csv(info["file_path"])

                    gyro_path = metadata[subject][gyro_key][placement]["file_path"]
                    gyro = pd.read_csv(gyro_path)

                    acc_list.append(acc) # (n_frames, 3)
                    gyro_list.append(gyro) # (n_frames, 3)

                if len(acc_list) != len(self.placements):
                    continue

                trimed_list = self.trim_data(acc_list + gyro_list)
                acc_list = trimed_list[:len(acc_list)]
                gyro_list = trimed_list[len(acc_list):]

                acc_list = [self.resample_data(acc, self.virtual_frame_rate) for acc in acc_list]
                gyro_list = [self.resample_data(gyro, self.virtual_frame_rate) for gyro in gyro_list]

                min_len = min([len(acc) for acc in acc_list] + [len(gyro) for gyro in gyro_list])
                acc_list = [acc[:min_len] for acc in acc_list]
                gyro_list = [gyro[:min_len] for gyro in gyro_list]

                acc = np.stack(acc_list, axis=1) # (n_frames, n_placements, 3)
                gyro = np.stack(gyro_list, axis=1) # (n_frames, n_placements, 3)

                activity_name = acc_key.replace("acc_", "")
                key = f"{subject}_{activity_name}"
                self.sequence_data[key] = Sequence(
                    acc=acc,
                    gyro=gyro,
                    label=label,
                    label_index=get_args(REAL_WORLD_LABELS).index(label),
                    acc_path=info["file_path"],
                    gyro_path=gyro_path,
                )


    def trim_data(self, data_list: list[pd.DataFrame]) -> pd.DataFrame:
        start = max([data["attr_time"].iloc[0] for data in data_list])
        end = min([data["attr_time"].iloc[-1] for data in data_list])
        return [data[(data["attr_time"] >= start) & (data["attr_time"] <= end)] for data in data_list]


    def resample_data(self, data: pd.DataFrame, frame_rate: int) -> np.ndarray:
        n_frames = len(data)

        src_timestamps = data["attr_time"].to_numpy() / 1000 # [ms] -> [s]
        src_timestamps = src_timestamps - src_timestamps[0] # Start from 0
        duration = src_timestamps[-1] - src_timestamps[0]
        src_frame_rate = n_frames / duration # [Hz]
        dst_n_frames = int(n_frames * frame_rate / src_frame_rate)
        dst_timestamps = np.arange(dst_n_frames) * (1 / frame_rate)
        dst_timestamps = np.clip(dst_timestamps, 0, src_timestamps[-1])

        signals = data[["attr_x", "attr_y", "attr_z"]].to_numpy() # (n_frames, 3)

        f = interp1d(src_timestamps, signals, kind="cubic", axis=0)
        resampled_signals = f(dst_timestamps) # (dst_n_frames, num_dim)

        return resampled_signals



def get_label_name(key: str) -> REAL_WORLD_LABELS:
    if "climbingdown" in key:
        return "down_stairs"
    elif "climbingup" in key:
        return "up_stairs"
    elif "jumping" in key:
        return "jumping"
    elif "lying" in key:
        return "lying"
    elif "running" in key:
        return "running"
    elif "sitting" in key:
        return "sitting"
    elif "standing" in key:
        return "standing"
    elif "walking" in key:
        return "walking"
    else:
        raise ValueError(f"Unknown label for {key}")
    



class IMUSimDataset(HARDatasetBase):
    def __init__(
        self, 
        path: str, 
        window_size: int, 
        stride: int,
        z_normalize: bool, 
        virtual_frame_rate: int, 
        acc_unit_in: ACC_UNIT_TYPE, 
        gyro_unit_in: GYRO_UNIT_TYPE, 
        acc_unit_out: ACC_UNIT_TYPE="m/s^2", 
        gyro_unit_out: GYRO_UNIT_TYPE="rad/s",
        placements: list[REAL_WORLD_SENSOR_PLACEMENTS] = ["forearm"],
        subjects: list[str] | None = None,
    ):
        self.placements_map = {
            "forearm": 6,
            "upperarm": 5,
        }
        self.path = path
        self.placement_indices = [self.placements_map[placement] for placement in placements]

        super().__init__(
            window_size=window_size,
            stride=stride,
            z_normalize=z_normalize,
            virtual_frame_rate=virtual_frame_rate,
            acc_unit_in=acc_unit_in,
            gyro_unit_in=gyro_unit_in,
            acc_unit_out=acc_unit_out,
            gyro_unit_out=gyro_unit_out,
            placements=placements,
            subjects=subjects,
        )


    def load_data(self):
        activities = os.listdir(self.path)

        self.sequence_data: dict[str, Sequence] = {}
        for activity in activities:
            label = get_label_from_filename(activity)
            activity_dir = f"{self.path}/{activity}"
            for dataset in os.listdir(activity_dir):
                dataset_dir = f"{activity_dir}/{dataset}"                
                for file in os.listdir(dataset_dir):
                    file_path = f"{dataset_dir}/{file}"
                    if not file_path.endswith("_imusim.npz"):
                        continue

                    sensor: NpzFile = np.load(file_path)
                    acc = sensor["acc"] # (n_frames, n_placements, xyz)
                    gyro = sensor["gyro"] # (n_frames, n_placements, xyz)
                    self.sequence_data[file_path] = Sequence(
                        acc=acc[:, self.placement_indices], # (n_frames, n_placements, 3)
                        gyro=gyro[:, self.placement_indices], # (n_frames, n_placements, 3)
                        label=label,
                        label_index=get_args(REAL_WORLD_LABELS).index(label),
                        acc_path=file_path,
                        gyro_path=file_path,
                    )
                    sensor.close()


class GeneratedDataset(HARDatasetBase):
    def __init__(
        self,
        path: str,
        former_checkpoint_paths: list[str],
        latter_checkpoint_paths: list[str],
        window_size: int,
        stride: int,
        z_normalize: bool,
        virtual_frame_rate: int,
        root: str,
        acc_unit_in: ACC_UNIT_TYPE,
        gyro_unit_in: GYRO_UNIT_TYPE,
        acc_unit_out: ACC_UNIT_TYPE="m/s^2",
        gyro_unit_out: GYRO_UNIT_TYPE="rad/s",
        placements: list[REAL_WORLD_SENSOR_PLACEMENTS] = ["forearm"],
        subjects: list[str] | None = None,
    ):
        self.path = path
        self.former_checkpoint_paths = former_checkpoint_paths
        self.latter_checkpoint_paths = latter_checkpoint_paths
        self.cache_dir = root

        self.imusim_data = IMUSimDataset(
            path=path,
            window_size=window_size,
            stride=stride,
            z_normalize=z_normalize,
            virtual_frame_rate=virtual_frame_rate,
            acc_unit_in=acc_unit_in,
            gyro_unit_in=gyro_unit_in,
            acc_unit_out=acc_unit_out,
            gyro_unit_out=gyro_unit_out,
            placements=placements,
            subjects=subjects,
        )        
        
        super().__init__(
            window_size=window_size,
            stride=stride,
            z_normalize=z_normalize,
            virtual_frame_rate=virtual_frame_rate,
            acc_unit_in=acc_unit_in,
            gyro_unit_in=gyro_unit_in,
            acc_unit_out=acc_unit_out,
            gyro_unit_out=gyro_unit_out,
            placements=placements,
            subjects=subjects,
        )


    def load_data(self):
        self.sequence_data = {}
        for former_checkpoint_path in self.former_checkpoint_paths:
            generated_data = self.generate_data_former(former_checkpoint_path)
            self.sequence_data.update(generated_data)

        # TODO: Implement this
        # for latter_checkpoint_path in self.latter_checkpoint_paths:
        #     generated_data = self.generate_data_latter(latter_checkpoint_path)
        #     self.sequence_data.update(generated_data)

    
    def get_totalcapture_data(self, cfg: DictConfig):
        if hasattr(self, "datamodule"):
            return self.datamodule

        logger.info("Loading TotalCapture data...")
        datamodule = TotalCaptureDataModule(cfg)
        logger.info("TotalCapture data loaded")
        self.datamodule = datamodule
        return datamodule


    def generate_data_former(self, checkpoint_path: str):
        exp_name = checkpoint_path.split("/")[-2]
        former_cfg_path = f"/volumes/cafe-storage/codes/virtual-imu/outputs/exp-former/{exp_name}/hydra/config.yaml"
        logger.info(f"Loading former config from {former_cfg_path}")
        cfg_former = OmegaConf.load(former_cfg_path)
        assert self.window_size == cfg_former.experiment.window_size, f"Window size mismatch: {self.window_size} != {cfg_former.experiment.window_size}"
        assert self.virtual_frame_rate == cfg_former.experiment.virtual_frame_rate, f"Virtual frame rate mismatch: {self.virtual_frame_rate} != {cfg_former.experiment.virtual_frame_rate}"
        
        assert cfg_former.dataset.name == "TotalCapture", "Only TotalCapture dataset is supported for now"
        datamodule = self.get_totalcapture_data(cfg_former)

        assert cfg_former.model.name == "DCLSA", "Only DCLSA model is supported for now"
        logger.info("Loading model...")
        model = DCLSAPL.load_from_checkpoint(
            checkpoint_path,
            cfg=cfg_former,
            z_norm_params=datamodule.train_dataset.z_norm_params,
            distribution_params_val=datamodule.val_dataset.get_distribution_params(),
            distribution_params_test=datamodule.test_dataset.get_distribution_params(),
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Model loaded from {checkpoint_path}")
        model.eval()
        model.to(device)

        config = OmegaConf.load("configs/dataset/former/total_capture.yaml")
        sensor_placements_map = OmegaConf.to_container(config.sensors.placements, resolve=True)

        rotation_format = cfg_former.experiment.rotation_format
        is_acc_available = cfg_former.model.output.acc
        is_gyro_available = cfg_former.model.output.gyro

        generated_data: dict[str, Sequence] = {}
        # sum_count = len(self.imusim_data)
        for i, window_index in enumerate(self.imusim_data.window_indices):
            key = window_index.key
            start = window_index.start
            end = window_index.end
            seq = self.imusim_data.sequence_data[key]
            file_path = seq.acc_path

            # logger.info(f"Processing {file_path}... ({i}/{sum_count})")
            imusim_data: NpzFile = np.load(file_path)

            virtual_acc = imusim_data["acc"][start:end].transpose(1, 0, 2) # (n_frames, n_placements, 3) -> (n_placements, window_size, 3)
            virtual_gyro = imusim_data["gyro"][start:end].transpose(1, 0, 2) # (n_frames, n_placements, 3) -> (n_placements, window_size, 3)
            trajectory_pos = imusim_data["position"][start:end].transpose(1, 0, 2) # (n_frames, n_placements, 3) -> (n_placements, window_size, 3)
            trajectory_rot = imusim_data["orientation"][start:end].transpose(1, 0, 2, 3) # (n_frames, n_placements, 3, 3) -> (n_placements, window_size, 3, 3)

            n_placements, n_frames, _, _ = trajectory_rot.shape
            if rotation_format == "quat":
                trajectory_rot = R.from_matrix(trajectory_rot.reshape(-1, 3, 3)).as_quat() # (n_placements * window_size, 4)
                trajectory_rot = trajectory_rot.reshape(n_placements, n_frames, 4) # (n_placements, window_size, 4)
            elif rotation_format == "rotvec":
                trajectory_rot = R.from_matrix(trajectory_rot.reshape(-1, 3, 3)).as_rotvec() # (n_placements * window_size, 3)
                trajectory_rot = trajectory_rot.reshape(n_placements, n_frames, 3) # (n_placements, window_size, 3)
            elif rotation_format == "matrix":
                pass
            else:
                raise ValueError(f"Unknown rotation format: {rotation_format}")

            batch = {
                "virtual_acc": torch.tensor(virtual_acc, dtype=torch.float32).unsqueeze(2).to(device), # (n_placements, window_size, 1, 3)
                "virtual_gyro": torch.tensor(virtual_gyro, dtype=torch.float32).unsqueeze(2).to(device), # (n_placements, window_size, 1, 3)
                "trajectory_pos": torch.tensor(trajectory_pos, dtype=torch.float32).unsqueeze(2).to(device), # (n_placements, window_size, 1, 3)
                "trajectory_rot": torch.tensor(trajectory_rot, dtype=torch.float32).unsqueeze(2).to(device), # (n_placements, window_size, 1, rotation_dim)
                "placement_idx": torch.arange(len(sensor_placements_map), dtype=torch.long).to(device), # (n_placements, )
            }

            batch["real_acc"] = torch.zeros_like(batch["virtual_acc"]) # dummy tensor
            batch["real_gyro"] = torch.zeros_like(batch["virtual_gyro"]) # dummy tensor

            output = model(batch)
            output = {k: v.detach().cpu().numpy() for k, v in output.items()}
            output = model.denormalize(output)

            new_key = f"{key}_{start}-{end}"
            new_seq = self.sequence_data.get(new_key, Sequence(
                acc=seq.acc,
                gyro=seq.gyro,
                label=seq.label,
                label_index=seq.label_index,
                acc_path=seq.acc_path,
                gyro_path=seq.gyro_path,
            ))

            # Update the sequence with the generated data
            if is_acc_available:
                output_acc = output["output_acc"] # (n_placements, window_size, 1, 3)
                acc = output_acc.squeeze(2).transpose(1, 0, 2) # (window_size, n_placements, 3)
                new_seq.acc = acc[:, self.imusim_data.placement_indices]
            if is_gyro_available:
                output_gyro = output["output_gyro"] # (n_placements, window_size, 1, 3)
                gyro = output_gyro.squeeze(2).transpose(1, 0, 2) # (window_size, n_placements, 3)
                new_seq.gyro = gyro[:, self.imusim_data.placement_indices]

            generated_data[new_key] = new_seq
            # logger.info(f"Generated {new_key} ({i+1}/{sum_count})")
            imusim_data.close()

        return generated_data







 # TODO: 
{
    # Pelvis
    # Sternum
    # Head
    # R_UpArm
    # R_LowArm
    "upperarm": 5, # L_UpArm
    "forearm": 6, # L_LowArm
    # R_UpLeg
    # R_LowLeg
    # R_Foot
    # L_UpLeg
    # L_LowLeg
    # L_Foot
}

        
def get_label_from_filename(key: str) -> REAL_WORLD_LABELS:
    if "downstairs" in key:
        return "down_stairs"
    elif "upstairs" in key:
        return "up_stairs"
    elif "jumping" in key:
        return "jumping"
    elif "lying" in key:
        return "lying"
    elif "running" in key:
        return "running"
    elif "sitting" in key:
        return "sitting"
    elif "standing" in key:
        return "standing"
    elif "walking" in key:
        return "walking"
    else:
        raise ValueError(f"Unknown label for {key}")
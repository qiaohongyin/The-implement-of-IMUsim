import numpy as np
import pandas as pd
import torch
import os
from logging import getLogger


from ..sensor_unit import ACC_UNIT_TYPE, GYRO_UNIT_TYPE
from ..utils.get_rotation_dim import ROTATION_FORMAT
from .latter_dataset import LatterDatasetBase

logger = getLogger(__name__)


class MIGHARDataset(LatterDatasetBase):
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
        file_paths = []
        subject_path = os.path.join(dataset_root, subject)
        for activity in os.listdir(subject_path):
            activity_path = os.path.join(subject_path, activity)
            for data_file in os.listdir(activity_path):
                if data_file.startswith("rawdata"):
                    continue
                file_paths.append(os.path.join(activity_path, data_file))
        
        return file_paths

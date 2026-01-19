import torch
from torch.utils.data import DataLoader
from lightning.pytorch.core import LightningDataModule
from omegaconf import DictConfig, OmegaConf

from typing import Literal

from ..total_capture import TotalCaptureDataset
from ..random_rotation import RandomRotation


def _get_ignore_sensors(cfg: DictConfig, stage: Literal["train", "val", "test"]) -> list[str]:
    sensor_split = cfg.dataset.split.get("sensors", {})
    if stage == "train":
        white_listed = sensor_split.get("train")
    elif stage == "val":
        white_listed = sensor_split.get("val")
    elif stage == "test":
        white_listed = sensor_split.get("test")

    if white_listed is None:
        return []
    return [sensor for sensor in cfg.dataset.sensors.placements.keys() if sensor not in white_listed]


class TotalCaptureDataModule(LightningDataModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()

        self.predict_multiple_sensors = max(cfg.model.output.acc, cfg.model.output.gyro) > 1

        if self.predict_multiple_sensors and cfg.dataset.split.get("sensors") is not None:
            assert cfg.dataset.split.sensors.train == cfg.dataset.split.sensors.val == cfg.dataset.split.sensors.test, "Sensor split must be the same for all stages"
   
        def create_dataset(stage: Literal["train", "val", "test"]):
            if stage == "train":
                subjects = cfg.dataset.split.subjects.train
            elif stage == "val":
                subjects = cfg.dataset.split.subjects.val
            elif stage == "test":
                subjects = cfg.dataset.split.subjects.test
            else:
                raise ValueError(f"Invalid stage: {stage}")
            
            if stage == "train" and cfg.experiment.data_augmentation.random_rotation.enabled:
                transform = RandomRotation(cfg.experiment.data_augmentation.random_rotation.degree)
            else:
                transform = None

            if stage == "train":
                stride = cfg.experiment.window_stride
            else:
                stride = cfg.experiment.window_size # No overlap for validation and test sets

            ignore_sensors = _get_ignore_sensors(cfg, stage)

            return TotalCaptureDataset(
                subjects=subjects, 
                transform=transform,
                path=cfg.path.dataset.total_capture,
                sensor_placements_map=OmegaConf.to_container(cfg.dataset.sensors.placements, resolve=True),
                motion_frame_rate=cfg.dataset.motion.frame_rate,
                sensor_frame_rate=cfg.dataset.sensors.frame_rate,
                virtual_frame_rate=cfg.experiment.virtual_frame_rate,
                acc_unit_in=cfg.dataset.sensors.unit.acc,
                gyro_unit_in=cfg.dataset.sensors.unit.gyro,
                use_triple_triangles=cfg.experiment.use_triple_triangles,
                root=f"{cfg.path.output.dataset_cache}/total_capture",
                predict_multiple_sensors=self.predict_multiple_sensors,
                z_normalize=cfg.experiment.z_normalize,
                window_size=cfg.experiment.window_size,
                stride=stride,
                rotation_format=cfg.experiment.rotation_format,
                calibrate_rotation=cfg.experiment.calibrate_rotation,
                transform_distribution=cfg.experiment.transform_distribution,
                acc_unit_out=cfg.experiment.sensor_units.acc,
                gyro_unit_out=cfg.experiment.sensor_units.gyro,
                ignore_sensor_placements=ignore_sensors,
                # force_reload=True,
            )

        self.train_dataset = create_dataset("train")
        self.val_dataset = create_dataset("val")
        self.test_dataset = create_dataset("test")

        self.val_dataset.apply_normalization(self.train_dataset.z_norm_params)
        self.test_dataset.apply_normalization(self.train_dataset.z_norm_params)

        self.batch_size = cfg.experiment.batch_size
        self.collate_fn = self.collate_fn


    def collate_fn(self, x):
        return {
            "real_acc": torch.stack([item["real_acc"] for item in x]), # (batch_size, window_size, n_placements, 3)
            "real_gyro": torch.stack([item["real_gyro"] for item in x]), # (batch_size, window_size, n_placements, 3)
            "virtual_acc": torch.stack([item["virtual_acc"] for item in x]), # (batch_size, window_size, n_placements, 3)
            "virtual_gyro": torch.stack([item["virtual_gyro"] for item in x]), # (batch_size, window_size, n_placements, 3)
            "joints": torch.stack([item["joints"] for item in x]), # (batch_size, window_size, n_joints, 3, 3)
            "trajectory_pos": torch.stack([item["trajectory_pos"] for item in x]), # (batch_size, window_size, n_placements, 3)
            "trajectory_rot": torch.stack([item["trajectory_rot"] for item in x]), # (batch_size, window_size, n_placements, 3 * 3)
            "relative_pos": torch.stack([item["relative_pos"] for item in x]), # (batch_size, window_size, n_sensors, 3)
            "root_trans": torch.stack([item["root_trans"] for item in x]), # (batch_size, window_size, 3)
            "ground_distance": torch.stack([item["ground_distance"] for item in x]), # (batch_size, window_size, 2)
            **({} if self.predict_multiple_sensors else {"placement_idx": torch.tensor([item["placement_idx"] for item in x], dtype=torch.long)}) # (batch_size, )
        }


    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=self.collate_fn, num_workers=4, pin_memory=True)
    

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, collate_fn=self.collate_fn, num_workers=4)


    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, collate_fn=self.collate_fn, num_workers=4)
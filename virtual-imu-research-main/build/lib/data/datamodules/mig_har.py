import numpy as np
from lightning.pytorch.core import LightningDataModule
from omegaconf import DictConfig, OmegaConf

from typing import Literal
from logging import getLogger

from ..mig_har import MIGHARDataset
from ..hop_skip_sampler import HopSkipSampler
from ..kinematic_tree_sampler import KinematicTreeSampler


logger = getLogger(__name__)


class MIGHARDatasetPL(LightningDataModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        
        smpl_model = np.load(cfg.path.smpl.t_pose)
        sensor_positions = {key: np.mean(smpl_model["vertices"][vertices], axis=0) for key, vertices in cfg.dataset.sensors.placements.items()}
        sensor_positions = np.array([sensor_positions[key] for key in sorted(sensor_positions.keys())])

        def create_dataset(stage: Literal["train", "val", "test"]):

            if stage == "train":
                subjects = cfg.dataset.split.train
            elif stage == "val":
                subjects = cfg.dataset.split.val
            elif stage == "test":
                subjects = cfg.dataset.split.test
            else:
                raise ValueError(f"Invalid stage: {stage}")
            
            if stage == "train":
                stride = cfg.experiment.window_stride
            else:
                stride = cfg.experiment.window_size # No overlap for validation and test sets

            return MIGHARDataset(
                path=cfg.path.dataset.mig_har,
                sensor_positions=sensor_positions,
                subjects=OmegaConf.to_container(subjects, resolve=True),
                window_size=cfg.experiment.window_size,
                stride=stride,
                root=f"{cfg.path.output.dataset_cache}/mig_har",
                z_normalize=cfg.experiment.z_normalize,
                real_frame_rate=cfg.dataset.sensors.frame_rate,
                virtual_frame_rate=cfg.experiment.virtual_frame_rate,
                acc_unit_in=cfg.dataset.sensors.unit.acc,
                gyro_unit_in=cfg.dataset.sensors.unit.gyro,
                acc_unit_out=cfg.experiment.sensor_units.acc,
                gyro_unit_out=cfg.experiment.sensor_units.gyro,
                rotation_format=cfg.experiment.rotation_format,
            )

        self.train_dataset = create_dataset("train")
        logger.info(f"Train dataset: {len(self.train_dataset)} samples")
        
        self.val_dataset = create_dataset("val")
        self.val_dataset.init_normalization(self.train_dataset.z_norm_params)
        logger.info(f"Validation dataset: {len(self.val_dataset)} samples")
        
        self.test_dataset = create_dataset("test")
        self.test_dataset.init_normalization(self.train_dataset.z_norm_params)
        logger.info(f"Test dataset: {len(self.test_dataset)} samples")
        

    def train_dataloader(self):

        return HopSkipSampler(
            self.train_dataset,
            num_subgraph_in_batch=self.cfg.experiment.hop_skip_sampler.num_subgraph_in_batch,
            num_steps_in_epoch=self.cfg.experiment.hop_skip_sampler.num_steps_in_epoch,
            nodes_per_hop=self.cfg.experiment.hop_skip_sampler.max_nodes_per_hop,
            max_nhop=self.cfg.experiment.hop_skip_sampler.max_nhop,
            num_workers=4,
        )
    
    def val_dataloader(self):

        return HopSkipSampler(
            self.val_dataset,
            num_subgraph_in_batch=self.cfg.experiment.hop_skip_sampler.num_subgraph_in_batch,
            num_steps_in_epoch=self.cfg.experiment.hop_skip_sampler.num_steps_in_epoch // 4,
            nodes_per_hop=self.cfg.experiment.hop_skip_sampler.max_nodes_per_hop,
            max_nhop=self.cfg.experiment.hop_skip_sampler.max_nhop,
            num_workers=0,
        )
    
    def test_dataloader(self):

        return KinematicTreeSampler(
            self.test_dataset,
            num_subgraph_in_batch=self.cfg.experiment.kinematic_tree_sampler.num_subgraph_in_batch,
            num_steps_in_epoch=self.cfg.experiment.kinematic_tree_sampler.num_steps_in_epoch,
            node_sensors_map=self.cfg.experiment.kinematic_tree_sampler.node_sensors_map,
            max_nhop=self.cfg.experiment.hop_skip_sampler.max_nhop,
            num_workers=0,
        )
    



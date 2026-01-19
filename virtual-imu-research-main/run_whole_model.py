import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch import Trainer
import wandb
import sys
import os
from logging import getLogger

from src.config_interactive_resolver import resolve_config
from src.data.meidai import MeidaiDatasetFormer, MeidaiDatasetLatter, MeidaiDataset
from src.plot import plot_real_vs_virtual_each_axis, plot_real_each_axis
from src.plmodules.dclsa import DCLSAPL
from src.plmodules.gat import SensorForecastGATPL
from src.data.datamodules.total_capture import TotalCaptureDataModule
from src.data.datamodules.mig_har import MIGHARDatasetPL
from src.data.kinematic_tree_sampler import KinematicTreeSampler
from src.plmodules.logger import create_tensorboard_logger, create_wandb_logger
from src.gpu import get_available_devices
# from src.utils.get_window_count import get_window_count

torch.set_float32_matmul_precision('high')

logger = getLogger(__name__)
CUDA_DEVICE_ID = get_available_devices()



def plot_dataset_former(dataset: MeidaiDatasetFormer, base_path: str):
    for key in dataset.keys():
        real_acc_data = dataset.real_acc_data[key] # (n_frames, n_sensors, xyz)
        virtual_acc_data = dataset.virtual_acc_data[key]
        real_gyro_data = dataset.real_gyro_data[key]
        virtual_gyro_data = dataset.virtual_gyro_data[key]

        for p, placement in enumerate(dataset.placements):
            real_acc = real_acc_data[:, p]
            virtual_acc = virtual_acc_data[:, p]
            real_gyro = real_gyro_data[:, p]
            virtual_gyro = virtual_gyro_data[:, p]

            rmse_acc = np.sqrt(np.mean((real_acc - virtual_acc) ** 2))
            rmse_gyro = np.sqrt(np.mean((real_gyro - virtual_gyro) ** 2))

            logger.info(f"{key}: RMSE (acc): {rmse_acc:.5f}, RMSE (gyro): {rmse_gyro:.5f}")

            plot_real_vs_virtual_each_axis(
                real_acc, 
                real_gyro, 
                virtual_acc, 
                virtual_gyro,
                title=f"{key} #{placement}, RMSE (acc): {rmse_acc:.5f}, RMSE (gyro): {rmse_gyro:.5f}",
                file_path=f"{base_path}/{key}/#{placement}.png"
            )

    real_acc_all = np.concatenate([dataset.real_acc_data[key] for key in dataset.keys()], axis=0) # (sum(n_frames), n_sensors, xyz)
    virtual_acc_all = np.concatenate([dataset.virtual_acc_data[key] for key in dataset.keys()], axis=0)
    real_gyro_all = np.concatenate([dataset.real_gyro_data[key] for key in dataset.keys()], axis=0)
    virtual_gyro_all = np.concatenate([dataset.virtual_gyro_data[key] for key in dataset.keys()], axis=0)

    rmse_acc_all = np.sqrt(np.mean((real_acc_all - virtual_acc_all) ** 2))
    rmse_gyro_all = np.sqrt(np.mean((real_gyro_all - virtual_gyro_all) ** 2))

    logger.info(f"Total RMSE (acc): {rmse_acc_all:.5f}, Total RMSE (gyro): {rmse_gyro_all:.5f}")


def plot_dataset_latter(dataset: MeidaiDatasetLatter, sensor_id:int,  base_path: str):
    frame_rate_key = "original" if dataset.real_frame_rate == dataset.virtual_frame_rate else f"resampled_{dataset.virtual_frame_rate}"

    for subject in dataset.subjects:
        metadata = dataset.meta_data_files[subject]
        for seq in metadata[frame_rate_key]["sequences"]:
            start, end = seq["start"], seq["end"]
            acc = dataset.acc_files[subject][sensor_id, :, start:end] # (xyz, n_frames)
            gyro = dataset.gyro_files[subject][sensor_id, :, start:end]
            file_name = seq["path"].split("/")[-1].split(".")[0]

            plot_real_each_axis(
                acc.transpose(1, 0),
                gyro.transpose(1, 0),
                title=f"{subject}: #{sensor_id}, {file_name}, ({start}-{end}), {dataset.virtual_frame_rate}Hz",
                file_path=f"{base_path}/{subject}/{file_name}.png"
            )


def train(cfg: DictConfig, test: bool = False):


    # dataset_former = MeidaiDatasetFormer(
    #     path=cfg.path.dataset.meidai,
    #     sensor_placements_map=OmegaConf.to_container(cfg.dataset.sensors.placements.former, resolve=True),
    #     motion_frame_rate=cfg.dataset.motion.frame_rate,
    #     sensor_frame_rate=cfg.dataset.sensors.frame_rate,
    #     virtual_frame_rate=cfg.experiment.virtual_frame_rate,
    #     acc_unit_in=cfg.dataset.sensors.unit.acc,
    #     gyro_unit_in=cfg.dataset.sensors.unit.gyro,
    #     use_triple_triangles=False,
    #     root=f"{cfg.path.output.dataset_cache}/meidai",
    #     predict_multiple_sensors=False,
    #     z_normalize=False, # cfg.experiment.former.z_normalize,
    #     window_size=cfg.experiment.window_size,
    #     stride=cfg.experiment.window_size,
    #     rotation_format=cfg.experiment.rotation_format,
    #     calibrate_rotation=cfg.experiment.former.calibrate_rotation,
    #     transform_distribution=cfg.experiment.former.transform_distribution,
    #     acc_unit_out=cfg.experiment.sensor_units.acc,
    #     gyro_unit_out=cfg.experiment.sensor_units.gyro,
    #     ignore_sensor_placements=[],
    #     # force_reload=True,
    # )
    
    smpl_model = np.load(cfg.path.smpl.t_pose)
    sensor_positions = {key: np.mean(smpl_model["vertices"][vertices], axis=0) for key, vertices in cfg.dataset.sensors.placements.latter.items()}
    sensor_positions = np.array([sensor_positions[key] for key in sorted(sensor_positions.keys())])

    # dataset_latter = MeidaiDatasetLatter(
    #     path=f"{cfg.path.dataset.meidai}/sensors",
    #     sensor_positions=sensor_positions,
    #     window_size=cfg.experiment.window_size,
    #     stride=cfg.experiment.window_size,
    #     root=f"{cfg.path.output.dataset_cache}/meidai",
    #     z_normalize=cfg.experiment.latter.z_normalize,
    #     real_frame_rate=cfg.dataset.sensors.frame_rate,
    #     virtual_frame_rate=cfg.experiment.virtual_frame_rate,
    #     acc_unit_in=cfg.dataset.sensors.unit.acc,
    #     gyro_unit_in=cfg.dataset.sensors.unit.gyro,
    #     acc_unit_out=cfg.experiment.sensor_units.acc,
    #     gyro_unit_out=cfg.experiment.sensor_units.gyro,
    #     rotation_format=cfg.experiment.rotation_format,
    # )





    # for subject in dataset_latter.subjects:
    #     metadata = dataset_latter.meta_data_files[subject]
    #     sequences = metadata[dataset_latter.frame_rate_key]["sequences"]
    #     for i in range(len(sequences)):
    #         sequence_name = sequences[i]["path"].split("/")[-1].split(".")[0]
    #         key = f"{subject}_{sequence_name}"

    #         length_former = len(dataset_former.data_dict[key].real_acc)
    #         window_count_former = get_window_count(length_former, dataset_former.window_size, dataset_former.stride)
    #         # print(f"{key}: {window_count_former} windows, {length_former} frames")
    #         placement = dataset_former.placements[0]
    #         plot_real_each_axis(
    #             dataset_former.data_dict[key].real_acc[:, 0],
    #             dataset_former.data_dict[key].real_gyro[:, 0],
    #             title=f"{key}: Real Data ({placement}): {length_former} frames",
    #             file_path=f"{cfg.path.output.figures}/plots/{key}_former.png"
    #         )

    #         length_latter = sequences[i]["length"]
    #         start, end = sequences[i]["start"], sequences[i]["end"]
    #         window_count_latter = get_window_count(length_latter, dataset_latter.window_size, dataset_latter.stride)
    #         # print(f"{key}:\n\tformer:\n\t\twindow: {window_count_former}\n\t\tlength: {length_former}\n\tlatter:\n\t\twindow: {window_count_latter}\n\t\tlength: {length_latter}")
    #         sensor_num = 162
    #         acc = dataset_latter.acc_files[subject][sensor_num, :, start:end] # (xyz, n_frames)
    #         gyro = dataset_latter.gyro_files[subject][sensor_num, :, start:end]
    #         placement = dataset_latter.node_sensor_labels[sensor_num]
            
    #         plot_real_each_axis(
    #             real_acc=acc.transpose(1, 0)[-length_former:], # (n_frames, xyz)
    #             real_gyro=gyro.transpose(1, 0)[-length_former:], # (n_frames, xyz)
    #             title=f"{subject}_{sequence_name}: Real Data ({placement}): {length_latter} frames",
    #             file_path=f"{cfg.path.output.figures}/plots/{subject}_{sequence_name}_latter.png"
    #         )

    dataset = MeidaiDataset(
        path=cfg.path.dataset.meidai,
        sensor_placements_map_former=OmegaConf.to_container(cfg.dataset.sensors.placements.former, resolve=True),
        sensor_positions_latter=sensor_positions,
        motion_frame_rate=cfg.dataset.motion.frame_rate,
        sensor_frame_rate=cfg.dataset.sensors.frame_rate,
        virtual_frame_rate=cfg.experiment.virtual_frame_rate,
        acc_unit_in=cfg.dataset.sensors.unit.acc,
        gyro_unit_in=cfg.dataset.sensors.unit.gyro,
        use_triple_triangles=False,
        root=f"{cfg.path.output.dataset_cache}/meidai",
        predict_multiple_sensors=False,
        z_normalize=False, # cfg.experiment.former.z_normalize,
        window_size=cfg.experiment.window_size,
        stride=cfg.experiment.window_size,
        rotation_format=cfg.experiment.rotation_format,
        calibrate_rotation=cfg.experiment.former.calibrate_rotation,
        transform_distribution=cfg.experiment.former.transform_distribution,
        acc_unit_out=cfg.experiment.sensor_units.acc,
        gyro_unit_out=cfg.experiment.sensor_units.gyro,
        ignore_sensor_placements=[],
        # force_reload=True,
    )

    print("Dataset Length:", len(dataset))
    for i in range(len(dataset)):
        if i == 1000:
            break
        if i % 50 != 0:
            continue
        
        data = dataset[i]
        real_acc_former = data["former"]["real_acc"] # (window_size, n_placements, 3)
        real_gyro_former = data["former"]["real_gyro"]

        real_acc_latter = data["latter"].x[:, :3] # (n_sensors, 3, window_size)
        real_gyro_latter = data["latter"].x[:, 3:] # (n_sensors, 3, window_size)

        placements = dataset.former_dataset.placements
        placement_idx = i % len(placements)
        placement = int(placements[placement_idx])

        plot_real_each_axis(
            real_acc=real_acc_former[:, placement_idx], # (window_size, 3)
            real_gyro=real_gyro_former[:, placement_idx],
            title=f"{i}: Real Data (Former) #{placement}",
            file_path=f"{cfg.path.output.figures}/plots/{i}_former.png"
        )

        plot_real_each_axis(
            real_acc=real_acc_latter[placement].transpose(1, 0), # (window_size, 3)
            real_gyro=real_gyro_latter[placement].transpose(1, 0),
            title=f"{i}: Real Data (Latter) #{placement}",
            file_path=f"{cfg.path.output.figures}/plots/{i}_latter.png"
        )

        


    return


def test_former(cfg: DictConfig, output_generated_data: bool = False):

    checkpoint_path = cfg.experiment.resume_from_checkpoint.former
    exp_name = checkpoint_path.split("/")[-2]
    former_cfg_path = f"{cfg.path.output.root}/exp-former/{exp_name}/hydra/config.yaml"

    cfg_former = OmegaConf.load(former_cfg_path)


    test_dataset = MeidaiDatasetFormer(
        path=cfg.path.dataset.meidai,
        sensor_placements_map=OmegaConf.to_container(cfg.dataset.sensors.placements.former, resolve=True),
        motion_frame_rate=cfg.dataset.motion.frame_rate,
        sensor_frame_rate=cfg.dataset.sensors.frame_rate,
        virtual_frame_rate=cfg.experiment.virtual_frame_rate,
        acc_unit_in=cfg.dataset.sensors.unit.acc,
        gyro_unit_in=cfg.dataset.sensors.unit.gyro,
        use_triple_triangles=False,
        root=f"{cfg.path.output.dataset_cache}/meidai",
        predict_multiple_sensors=False,
        z_normalize=False, # cfg.experiment.former.z_normalize,
        window_size=cfg_former.experiment.window_size,
        stride=cfg_former.experiment.window_size,
        rotation_format=cfg_former.experiment.rotation_format,
        calibrate_rotation=cfg_former.experiment.calibrate_rotation,
        transform_distribution=cfg_former.experiment.transform_distribution,
        acc_unit_out=cfg_former.experiment.sensor_units.acc,
        gyro_unit_out=cfg_former.experiment.sensor_units.gyro,
        ignore_sensor_placements=[],
        # force_reload=True,
    )


    # plot_dataset_former(test_dataset, f"{cfg.path.output.figures}/plots")

    run_dir = HydraConfig.get().run.dir
    OmegaConf.save(cfg, f"{run_dir}/config.yaml", resolve=True)

    datamodule = TotalCaptureDataModule(cfg_former)

    loggers = []
    if cfg.logging.use_tensorboard:
        loggers.append(create_tensorboard_logger(cfg))
    if cfg.logging.use_wandb:
        loggers.append(create_wandb_logger(cfg))

    trainer = Trainer(
        accelerator="gpu",
        devices=[int(CUDA_DEVICE_ID.split(":")[-1])],
        logger=loggers,
        enable_checkpointing=False,
    )

    logger.info(f"Resuming from checkpoint: {checkpoint_path}")
    
    test_dataset.apply_normalization()

    # cfg_former.dataset.sensors = OmegaConf.to_container(cfg.dataset.sensors, resolve=True)
    OmegaConf.update(cfg_former, "dataset.sensors", OmegaConf.to_container(cfg.dataset.sensors, resolve=True), merge=False)
    OmegaConf.update(cfg_former, "dataset.sensors.placements", OmegaConf.to_container(cfg.dataset.sensors.placements.former, resolve=True), merge=False)

    model = DCLSAPL.load_from_checkpoint(
        checkpoint_path, 
        cfg=cfg_former, 
        z_norm_params=test_dataset.z_norm_params,
        distribution_params_val=datamodule.val_dataset.get_distribution_params(),
        distribution_params_test=test_dataset.get_distribution_params(),
    )


    test_dataloader = DataLoader(
        test_dataset,
        batch_size=cfg.experiment.batch_size,
        collate_fn=datamodule.collate_fn,
        num_workers=4,
        pin_memory=True,
    )
    trainer.test(model, test_dataloader)

    logger.info("Finish testing!")


    if not output_generated_data:
        return

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prev_key = None
    prev_virtuals = {}
    prev_outputs = {}

    model.eval()
    model.to(device)

    for i, data in enumerate(test_dataset):
        if prev_key != data["key"]:
            if prev_key is not None:
                save_generated_data(
                    prev_key, 
                    prev_virtuals, 
                    f"{cfg.path.output.logs.root}/baseline", 
                    f"{cfg.path.dataset.meidai}/sensors",
                )
                save_generated_data(
                    prev_key, 
                    prev_outputs, 
                    f"{cfg.path.output.logs.root}/predicted", 
                    f"{cfg.path.dataset.meidai}/sensors",
                )


            prev_key = data["key"]
            prev_virtuals = {}

            for placement in test_dataset.placements:
                prev_virtuals[f"{placement}_acc"] = []
                prev_virtuals[f"{placement}_gyro"] = []
                prev_outputs[f"{placement}_acc"] = []
                prev_outputs[f"{placement}_gyro"] = []

        # predict data
        # create batch from single data
        batch = {
            "real_acc": torch.unsqueeze(data["real_acc"], 0).to(device), # (1, window_size, n_placements, 3)
            "real_gyro": torch.unsqueeze(data["real_gyro"], 0).to(device), # (1, window_size, n_placements, 3)
            "virtual_acc": torch.unsqueeze(data["virtual_acc"], 0).to(device), # (1, window_size, n_placements, 3)
            "virtual_gyro": torch.unsqueeze(data["virtual_gyro"], 0).to(device), # (1, window_size, n_placements, 3)
            "joints": torch.unsqueeze(data["joints"], 0), # (1, window_size, n_joints, 3, 3)
            "trajectory_pos": torch.unsqueeze(data["trajectory_pos"], 0).to(device), # (1, window_size, n_placements, 3)
            "trajectory_rot": torch.unsqueeze(data["trajectory_rot"], 0).to(device), # (1, window_size, n_placements, 3 * 3)
            "placement_idx": torch.tensor([data["placement_idx"]], dtype=torch.long).to(device), # (1, )
        }
        output = model(batch)
        output = model.denormalize(output)

        placement = test_dataset.placements[data["placement_idx"]]
        # (1, window_size, 1, 3) -> (window_size, 3)
        prev_virtuals[f"{placement}_acc"].append(output["virtual_acc"][0, :, 0].detach().cpu().numpy())
        prev_virtuals[f"{placement}_gyro"].append(output["virtual_gyro"][0, :, 0].detach().cpu().numpy())
        if "output_acc" in output:
            prev_outputs[f"{placement}_acc"].append(output["output_acc"][0, :, 0].detach().cpu().numpy())
        if "output_gyro" in output:
            prev_outputs[f"{placement}_gyro"].append(output["output_gyro"][0, :, 0].detach().cpu().numpy())

        if i == len(test_dataset) - 1:
            break

    if prev_key is not None:
        save_generated_data(
            prev_key, 
            prev_virtuals,
            f"{cfg.path.output.logs.root}/baseline", 
            f"{cfg.path.dataset.meidai}/sensors",
        )
        save_generated_data(
            prev_key, 
            prev_outputs,
            f"{cfg.path.output.logs.root}/predicted", 
            f"{cfg.path.dataset.meidai}/sensors",
        )
    
    return


def save_generated_data(key: str, data_dict: dict, base_path: str, original_data_path: str):
    keys = key.split("_")
    subject = keys[0]
    activity = "_".join(keys[1:])

    updated_data_dict = {}
    for p in data_dict:
        if len(data_dict[p]) > 0:
            updated_data_dict[p] = np.concatenate(data_dict[p], axis=0) # (n_frames, 3)
    data_dict = updated_data_dict
    n_frames = len(data_dict[list(data_dict.keys())[0]]) # n_frames

    df = pd.read_csv(f"{original_data_path}/{subject}/{activity}.csv")
    df = df.iloc[:n_frames]

    for p in data_dict:
        for i, axis in enumerate(["x", "y", "z"]):
            df[f"{p}{axis}"] = data_dict[p][:, i]

    path = f"{base_path}/{subject}"
    os.makedirs(path, exist_ok=True)
    logger.info(f"Saving generated data to {path}/{activity}.csv")
    df.to_csv(f"{path}/{activity}.csv", index=False)








def test_latter(cfg: DictConfig, dataset_root: str = None):
    checkpoint_path = cfg.experiment.resume_from_checkpoint.latter
    exp_name = checkpoint_path.split("/")[-2]
    latter_cfg_path = f"{cfg.path.output.root}/exp-latter/{exp_name}/hydra/config.yaml"
    cfg_latter = OmegaConf.load(latter_cfg_path)

        
    smpl_model = np.load(cfg.path.smpl.t_pose)
    sensor_positions = {key: np.mean(smpl_model["vertices"][vertices], axis=0) for key, vertices in cfg.dataset.sensors.placements.latter.items()}
    sensor_positions = np.array([sensor_positions[key] for key in sorted(sensor_positions.keys())])

    if dataset_root is None:
        dataset_root = f"{cfg.path.dataset.meidai}/sensors"

    test_dataset = MeidaiDatasetLatter(
        path=dataset_root,
        sensor_positions=sensor_positions,
        window_size=cfg_latter.experiment.window_size,
        stride=cfg_latter.experiment.window_size,
        root=f"{cfg.path.output.dataset_cache}/meidai",
        z_normalize=cfg_latter.experiment.z_normalize,
        real_frame_rate=cfg.dataset.sensors.frame_rate,
        virtual_frame_rate=cfg.experiment.virtual_frame_rate,
        acc_unit_in=cfg.dataset.sensors.unit.acc,
        gyro_unit_in=cfg.dataset.sensors.unit.gyro,
        acc_unit_out=cfg_latter.experiment.sensor_units.acc,
        gyro_unit_out=cfg_latter.experiment.sensor_units.gyro,
        rotation_format=cfg_latter.experiment.rotation_format,
    )

    # dataloader = MIGHARDatasetPL(cfg_latter)
    # print("Z-Norm Params (MIGHAR):")
    # print(dataloader.train_dataset.z_norm_params)

    datamodule = MIGHARDatasetPL(cfg_latter)

    test_dataset.init_normalization(datamodule.train_dataset.z_norm_params)
    model = SensorForecastGATPL.load_from_checkpoint(
        checkpoint_path, 
        cfg=cfg_latter, 
        z_norm_params=datamodule.train_dataset.z_norm_params, # test_dataset.z_norm_params,
    )
    
    loggers = []
    if cfg.logging.use_tensorboard:
        loggers.append(create_tensorboard_logger(cfg))
    if cfg.logging.use_wandb:
        loggers.append(create_wandb_logger(cfg))

    trainer = Trainer(
        accelerator="gpu",
        devices=[int(CUDA_DEVICE_ID.split(":")[-1])],
        logger=loggers,
        enable_checkpointing=False,
    )

    test_dataloader = KinematicTreeSampler(
        test_dataset,
        num_subgraph_in_batch=cfg.experiment.latter.kinematic_tree_sampler.num_subgraph_in_batch,
        num_steps_in_epoch=cfg.experiment.latter.kinematic_tree_sampler.num_steps_in_epoch,
        node_sensors_map=cfg.experiment.latter.kinematic_tree_sampler.node_sensors_map,
        max_nhop=cfg_latter.experiment.hop_skip_sampler.max_nhop,
        num_workers=0,
    )

    trainer.test(model, test_dataloader)

    logger.info("Finish testing!")





@hydra.main(config_path="configs", config_name="run_whole_model", version_base="1.1")
def main(cfg: DictConfig):

    if cfg.debug:
        cfg = OmegaConf.merge(cfg, cfg.debug_params)

    resolve_config(cfg)

    assert cfg.metadata.name is not None, "Experiment name must be specified."

    if cfg.experiment.mode == "train":
        train(cfg)
    elif cfg.experiment.mode == "train/test":
        train(cfg, test=True)
    elif cfg.experiment.mode == "test":
        # test_former(cfg, output_generated_data=True)
        test_former(cfg)
        test_latter(cfg)
        # test_latter(cfg, dataset_root="/volumes/cafe-storage/codes/virtual-imu/outputs/exp-whole-model/2025-01-25T17-32-52_446568_c5c5f60e953a/baseline")
        # test_latter(cfg, dataset_root="/volumes/cafe-storage/codes/virtual-imu/outputs/exp-whole-model/2025-01-25T17-32-52_446568_c5c5f60e953a/predicted")
    else:
        raise ValueError(f"Invalid mode: {cfg.experiment.mode}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"An error occurred during the execution of the script: {e}")
        wandb.finish(exit_code=1)
        sys.exit(1)
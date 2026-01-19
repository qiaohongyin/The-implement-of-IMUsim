import torch
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf
import os
import pickle
import sys
import pandas as pd
from logging import getLogger
from dataclasses import dataclass
import multiprocessing as mp

from src.config_interactive_resolver import resolve_config
from src.simulation import extract_virtual_imu
from src.plmodules.dclsa import DCLSAPL
from src.data.datamodules.total_capture import TotalCaptureDataModule
from src.data.real_world import RealWorldDataset

logger = getLogger(__name__)


from scipy.interpolate import CubicSpline

from scipy.spatial.transform import Rotation as R, Slerp
import numpy as np
import pandas as pd
import os
import multiprocessing as mp
from omegaconf import OmegaConf, DictConfig
import hydra

# 全局常量
TO_UNIT = "g_deg"
GRAV = 9.81
DEG = 180.0 / np.pi

def convert_units_for_csv(acc_ms2: np.ndarray, gyro_rads: np.ndarray, to_unit: str):
    """ 单位转换工具函数 """
    if to_unit == "g_deg":
        acc_out  = acc_ms2 / GRAV
        gyro_out = gyro_rads * DEG
    elif to_unit == "ms2_rad":
        acc_out  = acc_ms2
        gyro_out = gyro_rads
    else:
        raise ValueError("TO_UNIT 只能是 'g_deg' 或 'ms2_rad'")
    return acc_out.astype(np.float32), gyro_out.astype(np.float32)

def simulate_virtual_data(
        vertices: np.ndarray, 
        sensor_placements_map: dict[str, list[int]],
        motion_frame_rate: int,
        virtual_frame_rate: int,
    ) -> dict[str, np.ndarray]:
    
    # 调用核心生成函数
    virtual_data = extract_virtual_imu(
        smpl_vertices=vertices,
        sensor_placement_map=sensor_placements_map, 
        dt=1/motion_frame_rate,
        sampling_period=1/virtual_frame_rate,
        use_triple_triangles=True,
        moving_average_window=3,
    )
    
    placements = list(sensor_placements_map.keys())
    
    # 提取数据并转置为 (T, P, 3)
    acc_array = np.array([virtual_data["acc"][placement] for placement in placements]).transpose(1, 0, 2)
    gyro_array = np.array([virtual_data["gyro"][placement] for placement in placements]).transpose(1, 0, 2)
    
    # 确保长度一致
    min_length = min(acc_array.shape[0], gyro_array.shape[0])

    return {
        "acc": acc_array[-min_length:], 
        "gyro": gyro_array[-min_length:], 
    }

def simulate_files(
    files: list[str], 
    sensor_placements_map: dict[str, list[int]],
) -> dict[str, np.ndarray]:
    
    finished_count = 0
    wanted_order = ["atr01", "atr02"] # 根据你的实际传感器名称调整

    for file in files:
        try:
            # ===== 1. 输出路径处理 =====
            # 直接根据输入文件名生成输出文件名
            # 例如: U0101_30hz_2.0x_verts.npz -> U0101_30hz_2.0x_imusim.csv
            
            # 替换目录
            output_path = file.replace("wham_output", "imusim_output") # 示例，根据实际路径修改
            output_path = output_path.replace("/smpl_vertices/", "/imusim/") # 如果有这层目录
            
            # 替换后缀
            if "_verts.npz" in output_path:
                output_path = output_path.replace("_verts.npz", "_imusim.csv")
            elif ".npz" in output_path:
                output_path = output_path.replace(".npz", "_imusim.csv")
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            if os.path.exists(output_path):
                finished_count += 1
                print(f"\033[94mSkipped {os.path.basename(file)}\033[0m")
                continue

            print(f"{os.getpid()}: Processing {os.path.basename(file)}...")

            # ===== 2. 加载 Vertices 数据 (你的新文件) =====
            data = np.load(file, allow_pickle=True)
            
            if 'vertices' not in data:
                print(f"Error: No 'vertices' key in {file}")
                continue
                
            vertices = data["vertices"].astype(np.float32)  # (T, 6890, 3)
            
            # [重要] 这里不需要再做 accelerate_vertices_keep_fps 了
            # 因为输入的数据已经是加速好且 30Hz 的了
            
            print(f"[INFO] Input Vertices: shape={vertices.shape}")

            # ===== 3. 虚拟 IMU 模拟 =====
            # [重要] 这里的 Frame Rate 全部设为 30
            virtual_data = simulate_virtual_data(
                vertices=vertices,
                sensor_placements_map=sensor_placements_map,
                motion_frame_rate=30,   # 输入已经是 30Hz
                virtual_frame_rate=30,  # 输出也是 30Hz
            )

            acc  = virtual_data["acc"]        # (T, P, 3)
            gyro = virtual_data["gyro"]       # (T, P, 3)

            # [重要] 这里不需要再做 resample_vec3 了
            # 输出直接就是 30Hz
            
            print(f"[DEBUG] Generated IMU: shape={acc.shape}, acc_range=({acc.min():.2f}, {acc.max():.2f})")

            # ===== 4. 单位转换 =====
            acc, gyro = convert_units_for_csv(acc, gyro, TO_UNIT)

            # ===== 5. 导出 CSV =====
            placements = list(sensor_placements_map.keys())
            
            # 自动寻找对应的列索引
            try:
                idx_map = [placements.index(name) for name in wanted_order]
            except ValueError:
                print(f"Warning: Wanted sensors {wanted_order} not found in {placements}. Using first 2.")
                idx_map = [0, 1] if len(placements) >= 2 else [0]

            # 拼接数据 (这里假设只取前两个传感器，共 6 列)
            # 如果只有一个传感器，需要调整代码
            if len(idx_map) >= 2:
                i0, i1 = idx_map[0], idx_map[1]
                arr = np.hstack([acc[:, i0], acc[:, i1]])  # shape (T, 6)
            else:
                i0 = idx_map[0]
                arr = acc[:, i0]
            
            arr = np.round(arr, 4)

            # 列名 (根据你的需求调整)
            cols = [
                "atr01/acc_x","atr01/acc_y","atr01/acc_z",
                "atr02/acc_x","atr02/acc_y","atr02/acc_z",
            ]
            
            df = pd.DataFrame(arr, columns=cols)
            df.to_csv(output_path, index=False)

            finished_count += 1
            print(f"\033[92mFinished -> {output_path}\033[0m")

        except Exception as e:
            print(f"\033[91mError processing {file}: {e}\033[0m")
            import traceback
            traceback.print_exc()
            continue

def run_IMU_Sims():
    # 你的数据根目录
    base_dir = "/datastore/virtual_imu/WHAM/output/demo/" 

    # ② 读取映射配置
    cfg = OmegaConf.load("/datastore/virtual_imu/virtual-imu-research-main/virtual-imu-research-main/configs/dataset/former/total_capture.yaml")
    sensor_placements_map = OmegaConf.to_container(cfg.sensors.placements, resolve=True)

    # ③ 递归搜集文件
    # [修改] 现在我们要找的是你刚刚生成的 "_verts.npz" 文件
    all_file_paths = [
        os.path.join(root, fname)
        for root, _, files in os.walk(base_dir)
        for fname in files
        if fname.endswith("_verts.npz") # 只处理转换好的 verts 文件
    ]

    print(f"Found {len(all_file_paths)} files to process.")
    
    if len(all_file_paths) == 0:
        print("Warning: No _verts.npz files found! Check your path.")
        return

    # 多进程处理
    worker_count = min(mp.cpu_count() - 1, len(all_file_paths))
    worker_count = max(1, worker_count) # 至少 1 个

    # 分配任务
    # 简单的分片逻辑
    chunk_size = len(all_file_paths) // worker_count + 1
    args = []
    for i in range(0, len(all_file_paths), chunk_size):
        chunk = all_file_paths[i : i + chunk_size]
        if chunk:
            args.append((chunk, sensor_placements_map))

    print(f"Using {len(args)} workers")
    with mp.Pool(len(args)) as pool:
        pool.starmap(simulate_files, args)


@hydra.main(config_path="configs", config_name="run_generation", version_base="1.1")
def main(cfg: DictConfig):
    if cfg.debug and cfg.get("debug_params") is not None:
        cfg = OmegaConf.merge(cfg, cfg.debug_params)

    resolve_config(cfg)

    assert cfg.metadata.name is not None, "Experiment name must be specified."
    run_IMU_Sims()
    
    
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"An error occurred during the execution of the script: {e}")
        # wandb.finish(exit_code=1)
        sys.exit(1)

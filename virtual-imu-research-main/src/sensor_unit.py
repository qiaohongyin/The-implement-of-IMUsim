import numpy as np
from scipy.constants import g
from typing import Literal


ACC_UNIT_TYPE = Literal["G", "m/s^2"]
GYRO_UNIT_TYPE = Literal["rad/s", "deg/s"]


## 加速度计和陀螺仪单位的转换工具 继续宁物理单位之间的转换
def get_acc_unit_scale(from_unit: ACC_UNIT_TYPE, to_unit: ACC_UNIT_TYPE) -> float:
    """
    Get scale factor for sensor units
    Args:
        from_unit: accelerometer unit
        to_unit: accelerometer unit
    Returns:
        acc_unit_scale: accelerometer unit scale factor
    """
    if from_unit == to_unit:
        return 1
    if from_unit == "G" and to_unit == "m/s^2":
        return g
    if from_unit == "m/s^2" and to_unit == "G":
        return 1 / g
    else:
        raise ValueError(f"Unknown accelerometer unit: {from_unit}")

def get_gyro_unit_scale(from_unit: GYRO_UNIT_TYPE, to_unit: GYRO_UNIT_TYPE) -> float:
    """
    Get scale factor for sensor units
    Args:
        from_unit: gyroscope unit
        to_unit: gyroscope unit
    Returns:
        gyro_unit_scale: gyroscope unit scale factor
    """
    if from_unit == to_unit:
        return 1
    if from_unit == "rad/s" and to_unit == "deg/s":
        return 180 / np.pi
    if from_unit == "deg/s" and to_unit == "rad/s":
        return np.pi / 180
    else:
        raise ValueError(f"Unknown gyroscope unit: {from_unit}")

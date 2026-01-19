from typing import Literal

ROTATION_FORMAT = Literal["matrix", "rotvec", "quat"]


def get_rotation_dim(rotation_format: ROTATION_FORMAT) -> int:
    if rotation_format == "quat":
        rotation_dim = 4
    elif rotation_format == "matrix":
        rotation_dim = 9
    elif rotation_format == "rotvec":
        rotation_dim = 3
    else:
        raise ValueError(f"Unknown rotation representation: {rotation_format}")
    return rotation_dim
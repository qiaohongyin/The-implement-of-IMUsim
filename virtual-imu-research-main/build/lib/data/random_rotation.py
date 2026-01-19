from scipy.spatial.transform import Rotation as R
import numpy as np
import torch


class RandomRotation:
    def __init__(self, degree: float) -> None:
        """Initialize the `RandomRotation` class.

        Args:
            degree (float): The maximum degree of perturbation to apply to the rotation matrix. The perturbation is applied to the rotation angles in the range [-degree, degree].
            
        """

        assert 0 <= degree <= 90, "The degree of perturbation must be in the range [0, 90]."

        self.degree = degree

    def __call__(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Rotate the input data by a random rotation matrix.

        Args:
            data (dict[str, torch.Tensor]): The input data dictionary.
            - `"real_acc"` (torch.Tensor): The real accelerometer data. Shape: `(*, 3)`.
            - `"real_gyro"` (torch.Tensor): The real gyroscope data. Shape: `(*, 3)`.
            - `"virtual_acc"` (torch.Tensor): The virtual accelerometer data. Shape: `(*, 3)`.
            - `"virtual_gyro"` (torch.Tensor): The virtual gyroscope data. Shape: `(*, 3)`.
            - `"trajectory_pos"` (torch.Tensor): The trajectory data. Shape: `(*, 3)`.
            - `"trajectory_rot"` (torch.Tensor): The trajectory rotation data. Shape: `(*, 3 * 3)`.
        Returns:
            dict[str, torch.Tensor]: The rotated data dictionary.
        """

        base_rotation_angles = [0, 90, 180, 270]
        rotation_angles = np.random.choice(base_rotation_angles, 3)

        perturbations = np.random.uniform(-self.degree, self.degree, 3)

        rotation = R.from_euler("xyz", rotation_angles + perturbations, degrees=True)
        rotation_matrix = torch.tensor(rotation.as_matrix(), dtype=torch.float32)

        new_data = {**data}

        new_data["real_acc"] = data["real_acc"] @ rotation_matrix
        new_data["real_gyro"] = data["real_gyro"] @ rotation_matrix
        new_data["virtual_acc"] = data["virtual_acc"] @ rotation_matrix
        new_data["virtual_gyro"] = data["virtual_gyro"] @ rotation_matrix

        trajectory_pos = data["trajectory_pos"]
        trajectory_rot = data["trajectory_rot"]
        rotation_shape = trajectory_rot.shape
        trajectory_rot = trajectory_rot.reshape(-1, rotation_shape[-1])

        # trajectory_pos = trajectory_pos @ rotation_matrix # position is not rotated

        # TODO: check if this code is correct
        if rotation_shape[-1] == 3: # rot vector
            trajectory_rot = R.from_rotvec(trajectory_rot)
            new_trajectory_rot = (trajectory_rot * rotation).as_rotvec()
        elif rotation_shape[-1] == 4: # quaternion
            trajectory_rot = R.from_quat(trajectory_rot)
            new_trajectory_rot = (trajectory_rot * rotation).as_quat()
        else: # matrix
            trajectory_rot = R.from_matrix(trajectory_rot.reshape(-1, 3, 3))
            new_trajectory_rot = (trajectory_rot * rotation).as_matrix()
        new_trajectory_rot = new_trajectory_rot.reshape(rotation_shape)

        new_data["trajectory_pos"] = trajectory_pos
        new_data["trajectory_rot"] = torch.tensor(new_trajectory_rot, dtype=torch.float32)

        return new_data
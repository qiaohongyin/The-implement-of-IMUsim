import torch
from torch import nn

from ..plmodules.former_base import FormerInputConfig, FormerOutputConfig


class DCLSABase(nn.Module):
    def __init__(
            self, 
            in_channels: int = 6,
            out_channels: int = 6,
            conv_kernel_size: int = 3,
            conv_channels: list[int] = [128, 256, 512],
            lstm_layers: int = 2,
            bidirectional: bool = True,
            dropout: float = 0.25,
            attention_heads: int = 8,
            linear_channels: list[int] = [512, 256, 128],
            skip_connection: bool = True,
        ):
        super().__init__()
        self.skip_connection = skip_connection

        if skip_connection:
            assert conv_channels[0] == conv_channels[1] == conv_channels[2], "Skip connection requires same number of channels for all convolutional layers"

        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, conv_channels[0], conv_kernel_size, padding=conv_kernel_size//2),
            nn.BatchNorm1d(conv_channels[0]),
            nn.ReLU()
        ) # (batch_size, 128, window_size)
        self.conv2 = nn.Sequential(
            nn.Conv1d(conv_channels[0], conv_channels[1], conv_kernel_size, padding=conv_kernel_size//2),
            nn.BatchNorm1d(conv_channels[1]),
            nn.ReLU(),
        ) # (batch_size, 256, window_size)
        self.conv3 = nn.Sequential(
            nn.Conv1d(conv_channels[1], conv_channels[2], conv_kernel_size, padding=conv_kernel_size//2),
            nn.BatchNorm1d(conv_channels[2]),
            nn.ReLU(),
        ) # (batch_size, 512, window_size)

        # LSTM layers (batch_size, window_size, 512)
        lstm_out_dim = linear_channels[0] // (2 if bidirectional else 1)
        self.lstm = nn.LSTM(conv_channels[2], lstm_out_dim, lstm_layers, dropout=dropout, bidirectional=bidirectional, batch_first=True)

        # Self-attention (batch_size, window_size, 512)
        self.attention = nn.MultiheadAttention(linear_channels[0], num_heads=attention_heads, dropout=dropout, batch_first=True)

        # Linear layers
        self.fc1 = nn.Sequential(
            nn.Linear(linear_channels[0], linear_channels[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        ) # (batch_size, window_size, 256)
        self.fc2 = nn.Sequential(
            nn.Linear(linear_channels[1], linear_channels[2]),
            nn.ReLU(),
            nn.Dropout(dropout),
        ) # (batch_size, window_size, 128)
        self.fc3 = nn.Linear(linear_channels[2], out_channels)


    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (batch_size, window_size, in_channels)
        Returns:
            y_hat: (batch_size, window_size, out_channels)
        
        """
        batch_size, window_size, _ = x.shape

        x = x.transpose(1, 2) # (batch_size, in_channels, window_size)

        _x = self.conv1(x) # (batch_size, 128, window_size)
        x = x + _x if self.skip_connection else _x

        _x = self.conv2(x) # (batch_size, 256, window_size)
        x = x + _x if self.skip_connection else _x

        _x = self.conv3(x) # (batch_size, 512, window_size)
        x = x + _x if self.skip_connection else _x

        x = x.transpose(1, 2) # (batch_size, window_size, 512)
        x, _ = self.lstm(x) # (batch_size, window_size, 512)

        x, _ = self.attention(x, x, x) # (batch_size, window_size, 512)
    
        x = x.reshape(batch_size * window_size, -1) # (batch_size * window_size, 512)

        x = self.fc1(x) # (batch_size * window_size, 256)
        x = self.fc2(x) # (batch_size * window_size, 128)
        x = self.fc3(x) # (batch_size * window_size, out_channels)

        return x.reshape(batch_size, window_size, -1) # (batch_size, window_size, out_channels)


class DCLSA(DCLSABase):
    def __init__(
            self, 
            input_config: FormerInputConfig,
            output_config: FormerOutputConfig,
            rotation_dim: int = 3 * 3,
            conv_kernel_size: int = 3,
            conv_channels: list[int] = [128, 256, 512],
            lstm_layers: int = 2,
            bidirectional: bool = True,
            dropout: float = 0.25,
            attention_heads: int = 8,
            linear_channels: list[int] = [512, 256, 128],
            skip_connection: bool = True,
        ):
        self.input_config = input_config
        self.output_config = output_config

        in_channels = 3 * input_config.acc + 3 * input_config.gyro
        in_channels += rotation_dim * input_config.joint_rotation
        in_channels += 3 * input_config.trajectory_pos + rotation_dim * input_config.trajectory_rot
        in_channels += 3 * input_config.relative_pos
        in_channels += 3 * int(input_config.root_translation)
        in_channels += 2 * int(input_config.ground_distance)

        out_channels = 3 * output_config.acc + 3 * output_config.gyro

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            conv_kernel_size=conv_kernel_size,
            conv_channels=conv_channels,
            lstm_layers=lstm_layers,
            bidirectional=bidirectional,
            dropout=dropout,
            attention_heads=attention_heads,
            linear_channels=linear_channels,
            skip_connection=skip_connection,
        )


    def forward(self, batch: dict[str, torch.Tensor]):
        """
        Args:
            ```
            batch: {
                "virtual_acc": torch.Tensor, # (batch_size, window_size, input_config.acc, 3)
                "virtual_gyro": torch.Tensor, # (batch_size, window_size, input_config.gyro, 3),
                "joints": torch.Tensor, # (batch_size, window_size, input_config.joint_rotation, rotation_dim),
                "trajectory_pos": torch.Tensor, # (batch_size, window_size, input_config.trajectory_pos, 3)
                "trajectory_rot": torch.Tensor, # (batch_size, window_size, input_config.trajectory_rot, rotation_dim)
                "relative_pos": torch.Tensor, # (batch_size, window_size, input_config.relative_pos, 3)
                "root_translation": torch.Tensor, # (batch_size, window_size, 3)
                "ground_distance": torch.Tensor, # (batch_size, window_size, 2)
            }
            ```
        Returns:
            ```
            output: {
                "acc": torch.Tensor, # (batch_size, window_size, output_config.acc, 3)
                "gyro": torch.Tensor, # (batch_size, window_size, output_config.gyro, 3)
            }
            ```
        """

        x = []
        if self.input_config.acc > 0:
            shape = batch["virtual_acc"].shape
            x.append(batch["virtual_acc"].view(shape[0], shape[1], -1))
        if self.input_config.gyro > 0:
            shape = batch["virtual_gyro"].shape
            x.append(batch["virtual_gyro"].view(shape[0], shape[1], -1))
        if self.input_config.joint_rotation > 0:
            shape = batch["joints"].shape
            x.append(batch["joints"].view(shape[0], shape[1], -1))
        if self.input_config.trajectory_pos > 0:
            shape = batch["trajectory_pos"].shape
            x.append(batch["trajectory_pos"].view(shape[0], shape[1], -1))
        if self.input_config.trajectory_rot > 0:
            shape = batch["trajectory_rot"].shape
            x.append(batch["trajectory_rot"].view(shape[0], shape[1], -1))
        if self.input_config.relative_pos > 0:
            shape = batch["relative_pos"].shape
            x.append(batch["relative_pos"].view(shape[0], shape[1], -1))
        if self.input_config.root_translation > 0:
            shape = batch["root_trans"].shape
            x.append(batch["root_trans"].view(shape[0], shape[1], -1))
        if self.input_config.ground_distance > 0:
            shape = batch["ground_distance"].shape
            x.append(batch["ground_distance"].view(shape[0], shape[1], -1))

        x = torch.cat(x, dim=2) # (batch_size, window_size, in_channels)

        y_hat = super().forward(x) # (batch_size, window_size, out_channels)

        y_hat = y_hat.view(shape[0], shape[1], self.output_config.acc + self.output_config.gyro, 3)
        output = {}
        if self.output_config.acc > 0:
            output["acc"] = y_hat[:, :, :self.output_config.acc]
        if self.output_config.gyro > 0:
            output["gyro"] = y_hat[:, :, self.output_config.acc:]

        return output
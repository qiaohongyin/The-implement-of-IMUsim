import torch
import torch.nn.functional as F


from .stft_loss import STFTLoss, MultiResolutionSTFTLoss

def rmse(x, y):
    return torch.sqrt(F.mse_loss(x, y))


class RMSELoss(torch.nn.Module):
    """Root mean square error loss module."""

    def __init__(self):
        """Initilize root mean square error loss module."""
        super(RMSELoss, self).__init__()

    def forward(self, x, y):
        """Calculate forward propagation.

        Args:
            x (Tensor): Predicted signal (B, T).
            y (Tensor): Groundtruth signal (B, T).

        Returns:
            Tensor: RMSE loss value.

        """
        return rmse(x, y)


class STFTLossXYZ(torch.nn.Module):
    """STFT loss module."""

    def __init__(
            self, 
            fft_size=64, 
            shift_size=16, 
            win_length=64,
            window="hann_window", 
            sc_weight=0.5, 
            mag_weight=0.5
        ):
        """Initilize STFT loss module.

        Args:
            fft_size (int): FFT size.
            hop_size (int): Hop size.
            win_length (int): Window length.
            window (str): Window function.

        """
        super(STFTLossXYZ, self).__init__()
        self.fft_size = fft_size
        self.shift_size = shift_size
        self.win_length = win_length
        self.window = window
        self.sc_weight = sc_weight
        self.mag_weight = mag_weight

        self.stft_loss = STFTLoss(
            fft_size=fft_size, shift_size=shift_size, win_length=win_length, window=window
        )

    def forward(self, x, y):
        """Calculate forward propagation.

        Args:
            x (Tensor): Predicted signal (batch_size, window_size, n_placements, n_channels).
            y (Tensor): Groundtruth signal (batch_size, window_size, n_placements, n_channels).

        Returns:
            Tensor: STFT loss value.
        """
        assert x.shape == y.shape, f"{x.shape} != {y.shape}"
        assert x.ndim == 4, f"{x.ndim} != 4"

        n_channels = x.shape[-1]
        n_placements = x.shape[-2]

        sc_loss, mag_loss = 0.0, 0.0
        for c in range(n_channels):
            for p in range(n_placements):
                x_ = x[:, :, p, c]
                y_ = y[:, :, p, c]
                sc, mag = self.stft_loss(x_, y_)
                sc_loss += sc
                mag_loss += mag

        return self.sc_weight * sc_loss + self.mag_weight * mag_loss
    

class MultiResolutionSTFTLossXYZ(torch.nn.Module):
    """Multi resolution STFT loss module."""

    def __init__(
            self, 
            fft_sizes=[32, 64, 16],
            shift_sizes=[8, 16, 4],
            win_lengths=[32, 64, 16],
            window="hann_window", 
            sc_weight=0.5, 
            mag_weight=0.5
        ):
        """Initilize Multi resolution STFT loss module.

        Args:
            fft_sizes (list): List of FFT sizes.
            hop_sizes (list): List of hop sizes.
            win_lengths (list): List of window lengths.
            window (str): Window function type.

        """
        super(MultiResolutionSTFTLossXYZ, self).__init__()
        assert len(fft_sizes) == len(shift_sizes) == len(win_lengths)
        self.fft_sizes = fft_sizes
        self.shift_sizes = shift_sizes
        self.win_lengths = win_lengths
        self.window = window
        self.sc_weight = sc_weight
        self.mag_weight = mag_weight

        self.stft_loss = MultiResolutionSTFTLoss(
            fft_sizes=fft_sizes, hop_sizes=shift_sizes, win_lengths=win_lengths, window=window
        )

    def forward(self, x, y):
        """Calculate forward propagation.

        Args:
            x (Tensor): Predicted signal (batch_size, window_size, n_placements, n_channels).
            y (Tensor): Groundtruth signal (batch_size, window_size, n_placements, n_channels).

        Returns:
            Tensor: Multi resolution spectral convergence loss value.
            Tensor: Multi resolution log STFT magnitude loss value.

        """
        assert x.shape == y.shape, f"{x.shape} != {y.shape}"
        assert x.ndim == 4, f"{x.ndim} != 4"

        n_channels = x.shape[-1]
        n_placements = x.shape[-2]

        sc_loss, mag_loss = 0.0, 0.0
        for c in range(n_channels):
            for p in range(n_placements):
                x_ = x[:, :, p, c]
                y_ = y[:, :, p, c]
                sc, mag = self.stft_loss(x_, y_)
                sc_loss += sc
                mag_loss += mag

        return self.sc_weight * sc_loss + self.mag_weight * mag_loss
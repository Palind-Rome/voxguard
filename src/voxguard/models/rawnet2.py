"""RawNet2-style waveform anti-spoofing detector implemented for VoxGuard.

Reference: Tak et al., 'End-to-end anti-spoofing with RawNet2', ICASSP 2021,
https://arxiv.org/abs/2011.01108. Sinc filters follow Ravanelli & Bengio,
'Speaker Recognition from Raw Waveform with SincNet', SLT 2018.
Configurable widths and filter count make this a compact reimplementation;
external RawNet2 checkpoints require explicit architecture conversion.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from voxguard.features.spectrogram import batch_waveform

from .base import BaseDetector


class SincConv(nn.Module):
    """Learnable band-pass filters parameterized by ordered cutoff frequencies."""

    def __init__(self, out_channels=32, kernel_size=251, sample_rate=16000):
        super().__init__()
        if out_channels < 1 or kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("SincConv requires positive channels and an odd kernel >= 3.")
        if sample_rate != 16000:
            raise ValueError("SincConv requires 16000 Hz audio.")
        self.kernel_size, self.sample_rate = kernel_size, sample_rate
        edges = 700 * (
            10 ** (torch.linspace(0, 2595 * math.log10(1 + 7900 / 700), out_channels + 1) / 2595)
            - 1
        )
        self.low_hz = nn.Parameter(edges[:-1])
        self.band_hz = nn.Parameter(edges[1:] - edges[:-1])
        time = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1) / sample_rate
        self.register_buffer("time", time)
        self.register_buffer("window", torch.hamming_window(kernel_size, periodic=False))

    def forward(self, waveform):
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            low = (self.low_hz.float().abs() + 20).clamp(max=7900)[:, None]
            high = (low + self.band_hz.float().abs()[:, None] + 20).clamp(max=7999)
            time = self.time.float()[None]
            kernel = 2 * high * torch.sinc(2 * high * time) - 2 * low * torch.sinc(2 * low * time)
            kernel = kernel / (2 * (high - low)) * self.window.float()[None]
            return F.conv1d(
                waveform.float(), kernel[:, None], stride=3, padding=self.kernel_size // 2
            )


class ResidualBlock(nn.Module):
    """Residual temporal convolution with filter-wise feature-map scaling."""

    def __init__(self, input_channels, channels):
        super().__init__()
        self.path = nn.Sequential(
            nn.BatchNorm1d(input_channels),
            nn.LeakyReLU(0.3),
            nn.Conv1d(input_channels, channels, 3, padding=1),
            nn.BatchNorm1d(channels),
            nn.LeakyReLU(0.3),
            nn.Conv1d(channels, channels, 3, padding=1),
        )
        self.skip = (
            nn.Identity() if input_channels == channels else nn.Conv1d(input_channels, channels, 1)
        )
        self.scale = nn.Linear(channels, channels)
        self.pool = nn.MaxPool1d(3, ceil_mode=True)

    def forward(self, x):
        x = self.path(x) + self.skip(x)
        gate = self.scale(x.mean(dim=-1)).sigmoid().unsqueeze(-1)
        return self.pool(x * gate + gate)


class RawNet2(BaseDetector):
    """SincConv -> residual/FMS blocks -> GRU -> two-class logits."""

    model_id = "rawnet2"

    def __init__(
        self, sinc_channels=32, channels=(32, 32, 64, 64, 64, 64), gru_hidden=128, sinc_kernel=251
    ):
        super().__init__()
        if not channels or any(c < 1 for c in channels) or gru_hidden < 1:
            raise ValueError("RawNet2 channel widths and GRU size must be positive.")
        self.sinc = SincConv(sinc_channels, sinc_kernel)
        self.input_norm = nn.Sequential(nn.BatchNorm1d(sinc_channels), nn.SELU())
        blocks = []
        previous = sinc_channels
        for width in channels:
            blocks.append(ResidualBlock(previous, width))
            previous = width
        self.blocks = nn.Sequential(*blocks)
        self.gru = nn.GRU(channels[-1], gru_hidden, batch_first=True)
        self.classifier = nn.Linear(gru_hidden, 2)

    def forward(self, waveform):
        x = batch_waveform(waveform).unsqueeze(1)
        if x.shape[-1] < self.sinc.kernel_size:
            raise ValueError("RawNet2 input must be at least the Sinc kernel length.")
        x = self.blocks(self.input_norm(self.sinc(x).abs()))
        x, _ = self.gru(x.transpose(1, 2))
        return self.classifier(x[:, -1])

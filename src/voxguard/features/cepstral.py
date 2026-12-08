"""Shared matched MFCC/LFCC implementation with orthonormal DCT-II.

LFCC analysis is informed by Wang & Yamagishi (Interspeech 2021),
'A Comparative Study on Recent Neural Spoofing Countermeasures for Synthetic
Speech Detection', https://www.isca-archive.org/interspeech_2021/wang21fa_interspeech.html.
VoxGuard explicitly uses the full 0-8 kHz range for its high-band experiment.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .spectrogram import Spectrogram, triangular_filterbank


def deltas(features: torch.Tensor) -> torch.Tensor:
    """Five-frame regression derivative with replicated boundary frames."""
    kernel = features.new_tensor([-2.0, -1.0, 0.0, 1.0, 2.0]) / 10
    return (F.pad(features, (2, 2), mode="replicate").unfold(-1, 5, 1) * kernel).sum(-1)


class CepstralExtractor(nn.Module):
    """Return (batch, coefficients * (3 if deltas else 1), frames)."""

    def __init__(
        self,
        scale: str,
        n_coefficients=20,
        n_filters=60,
        include_deltas=True,
        f_min=0.0,
        f_max=8000.0,
        **kwargs,
    ):
        super().__init__()
        if not 1 <= n_coefficients <= n_filters:
            raise ValueError("Coefficient count must be between 1 and the filter count.")
        self.spectrogram = Spectrogram(**kwargs)
        self.scale = scale
        self.n_coefficients = n_coefficients
        self.include_deltas = include_deltas
        self.output_dim = n_coefficients * (3 if include_deltas else 1)
        bank, centers = triangular_filterbank(
            16000, self.spectrogram.n_fft, n_filters, scale, f_min, f_max
        )
        basis = torch.cos(
            math.pi
            / n_filters
            * torch.arange(n_coefficients)[:, None]
            * (torch.arange(n_filters)[None] + 0.5)
        ) * math.sqrt(2 / n_filters)
        basis[0] /= math.sqrt(2)
        self.register_buffer("filterbank", bank)
        self.register_buffer("filter_centers_hz", centers)
        self.register_buffer("dct", basis)

    def log_filterbank(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return log band power before DCT for physically meaningful band plots."""
        power = self.spectrogram(waveform)
        with torch.autocast(device_type=power.device.type, enabled=False):
            return torch.matmul(self.filterbank.float(), power.float()).clamp_min(1e-10).log()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        bands = self.log_filterbank(waveform)
        with torch.autocast(device_type=bands.device.type, enabled=False):
            static = torch.matmul(self.dct.float(), bands.float())
            if not self.include_deltas:
                return static
            first = deltas(static)
            return torch.cat((static, first, deltas(first)), dim=1)

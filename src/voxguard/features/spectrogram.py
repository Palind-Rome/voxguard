"""Differentiable linear and Mel power spectra for 16 kHz audio.

Triangular filterbanks and orthonormal DCT-II follow the cepstral analysis in
Huang, Acero & Hon, Spoken Language Processing (2001), Chapter 6.
"""

import math

import torch
from torch import nn


def batch_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Accept (samples,), (batch, samples), or (batch, 1, samples)."""
    if not isinstance(waveform, torch.Tensor) or not waveform.is_floating_point():
        raise ValueError("Audio must be a floating-point torch.Tensor.")
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim == 3 and waveform.shape[1] == 1:
        waveform = waveform[:, 0]
    if waveform.ndim != 2 or waveform.shape[0] == 0 or waveform.shape[1] == 0:
        raise ValueError("Audio must have shape (batch, samples) with nonempty dimensions.")
    if not torch.isfinite(waveform).all():
        raise ValueError("Audio samples must be finite.")
    return waveform


def triangular_filterbank(
    sample_rate: int,
    n_fft: int,
    n_filters: int,
    scale: str,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (filters, FFT bins) weights and filter centers in Hz."""
    f_max = sample_rate / 2 if f_max is None else f_max
    if sample_rate != 16000:
        raise ValueError("Feature extraction requires 16000 Hz audio.")
    if n_filters < 2 or not 0 <= f_min < f_max <= sample_rate / 2:
        raise ValueError("Invalid filter count or frequency bounds.")
    if scale not in {"linear", "mel"}:
        raise ValueError("Frequency scale must be 'linear' or 'mel'.")
    if scale == "mel":
        low, high = 2595 * math.log10(1 + f_min / 700), 2595 * math.log10(1 + f_max / 700)
        edges = 700 * (10 ** (torch.linspace(low, high, n_filters + 2) / 2595) - 1)
    else:
        edges = torch.linspace(f_min, f_max, n_filters + 2)
    frequencies = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    rise = (frequencies[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    fall = (edges[2:, None] - frequencies[None]) / (edges[2:] - edges[1:-1])[:, None]
    bank = torch.minimum(rise, fall).clamp_min(0)
    if (bank.sum(dim=1) == 0).any():
        raise ValueError("FFT resolution is too low for the requested filterbank.")
    return bank, edges[1:-1]


class Spectrogram(nn.Module):
    """Linear power spectrum with explicit frequency-bin coordinates."""

    def __init__(
        self, sample_rate=16000, n_fft=512, win_length=320, hop_length=160, preemphasis=0.97
    ):
        super().__init__()
        if sample_rate != 16000:
            raise ValueError("Feature extraction requires 16000 Hz audio.")
        if not 0 < hop_length <= win_length <= n_fft or n_fft < 4:
            raise ValueError("Require 0 < hop_length <= win_length <= n_fft.")
        if not 0 <= preemphasis < 1:
            raise ValueError("Pre-emphasis must be in [0, 1).")
        self.sample_rate, self.n_fft = sample_rate, n_fft
        self.win_length, self.hop_length = win_length, hop_length
        self.preemphasis = preemphasis
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("frequencies_hz", torch.linspace(0, sample_rate / 2, n_fft // 2 + 1))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        waveform = batch_waveform(waveform)
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            waveform = waveform.float()
            if self.preemphasis:
                waveform = torch.cat(
                    (waveform[:, :1], waveform[:, 1:] - self.preemphasis * waveform[:, :-1]), dim=1
                )
            spectrum = torch.stft(
                waveform,
                self.n_fft,
                self.hop_length,
                self.win_length,
                self.window.float(),
                center=True,
                pad_mode="constant",
                return_complex=True,
            )
            return spectrum.abs().square()


class MelSpectrogram(nn.Module):
    """Mel-filtered power; rows are Mel bands, not cepstral coefficients."""

    def __init__(self, n_filters=60, **kwargs):
        super().__init__()
        self.spectrogram = Spectrogram(**kwargs)
        bank, centers = triangular_filterbank(16000, self.spectrogram.n_fft, n_filters, "mel")
        self.register_buffer("filterbank", bank)
        self.register_buffer("frequencies_hz", centers)

    def forward(self, waveform):
        power = self.spectrogram(waveform)
        with torch.autocast(device_type=power.device.type, enabled=False):
            return torch.matmul(self.filterbank.float(), power.float())

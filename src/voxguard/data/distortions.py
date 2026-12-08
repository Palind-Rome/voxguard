"""Deterministic real channel transforms shared by evaluation and the demo."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .audio import (
    SAMPLE_RATE,
    ffmpeg_executable,
    resample_audio,
    validate_sample_rate,
    validate_waveform,
)

DISTORTIONS = ("none", "mp3_64k", "telephony_8k", "noise_20db", "noise_10db")


def additive_noise(waveform: torch.Tensor, snr_db: float, seed: int = 0) -> torch.Tensor:
    """Add seeded Gaussian noise with an exact measured power ratio, without clipping."""
    validate_waveform(waveform)
    if not math.isfinite(snr_db) or not -100 <= snr_db <= 100:
        raise ValueError("Noise SNR must be finite and between -100 and 100 dB.")
    signal = waveform.to(torch.float64)
    power = signal.square().mean()
    if power == 0:
        return waveform.clone()
    rng = np.random.default_rng(seed)
    noise = torch.as_tensor(rng.standard_normal(waveform.numel()), device=waveform.device)
    noise = noise * torch.sqrt(power / (10 ** (snr_db / 10) * noise.square().mean()))
    return (signal + noise).to(waveform.dtype)


def telephony_8k(waveform: torch.Tensor, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    """Apply 8 kHz channel down/up-sampling with anti-aliasing (not a telephone codec)."""
    validate_waveform(waveform)
    validate_sample_rate(sample_rate)
    if sample_rate < 8000:
        raise ValueError("Telephony input sample rate must be at least 8000 Hz.")
    reduced = resample_audio(waveform, sample_rate, 8000)
    restored = resample_audio(reduced, 8000, sample_rate)
    return restored[: waveform.numel()].clone()


def mp3_64k(waveform: torch.Tensor, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    """Perform a real 64 kb/s MP3 encode/decode round trip, retaining length."""
    validate_waveform(waveform)
    validate_sample_rate(sample_rate)
    if sample_rate != SAMPLE_RATE:
        raise ValueError("MP3 distortion requires the shared 16000 Hz audio pipeline.")
    executable = ffmpeg_executable()
    with tempfile.TemporaryDirectory(prefix="voxguard-mp3-") as directory:
        source = Path(directory) / "source.wav"
        encoded = Path(directory) / "encoded.mp3"
        sf.write(source, waveform.detach().cpu().numpy(), sample_rate, subtype="FLOAT")
        try:
            subprocess.run(
                [
                    executable,
                    "-v",
                    "error",
                    "-nostdin",
                    "-y",
                    "-i",
                    str(source),
                    "-map_metadata",
                    "-1",
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "64k",
                    str(encoded),
                ],
                capture_output=True,
                check=True,
                timeout=60,
            )
            decoded = subprocess.run(
                [
                    executable,
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(encoded),
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=60,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise RuntimeError(
                "FFmpeg MP3 round trip failed; libmp3lame support is required."
            ) from exc
        values = np.frombuffer(decoded.stdout, dtype="<f4").copy()
    if len(values) < waveform.numel():
        raise RuntimeError("MP3 decoder returned fewer samples than the input.")
    return torch.as_tensor(values[: waveform.numel()], device=waveform.device, dtype=waveform.dtype)


def apply_distortion(
    waveform: torch.Tensor,
    distortion: str = "none",
    sample_rate: int = SAMPLE_RATE,
    *,
    snr_db: float | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Apply one declared transform; custom SNR explicitly selects Gaussian noise."""
    validate_waveform(waveform)
    validate_sample_rate(sample_rate)
    if distortion not in DISTORTIONS:
        raise ValueError(f"Unknown distortion: {distortion}. Choose from {DISTORTIONS}.")
    if snr_db is not None:
        if distortion not in {"none", "noise_20db", "noise_10db"}:
            raise ValueError("Custom SNR cannot be combined with a non-noise distortion.")
        return additive_noise(waveform, snr_db, seed)
    if distortion == "mp3_64k":
        return mp3_64k(waveform, sample_rate)
    if distortion == "telephony_8k":
        return telephony_8k(waveform, sample_rate)
    if distortion.startswith("noise_"):
        return additive_noise(waveform, 20.0 if distortion == "noise_20db" else 10.0, seed)
    return waveform.clone()

"""Shared, lazy audio loading and deterministic window preparation.

Waveforms use floating-point mono samples with shape (samples,). Decoding does
not normalize loudness. Training and inference must use this same preparation.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 4.0
WINDOW_SAMPLES = 64_000


def validate_sample_rate(sample_rate: int) -> int:
    """Reject invalid rates before decoding, allocating, or resampling."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")
    return sample_rate


def validate_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Validate a finite, nonempty, one-dimensional floating waveform."""
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("Waveform must be a torch.Tensor.")
    if waveform.ndim != 1 or waveform.numel() == 0:
        raise ValueError("Waveform must be nonempty mono audio with shape (samples,).")
    if not waveform.is_floating_point() or not torch.isfinite(waveform).all():
        raise ValueError("Waveform must contain finite floating-point samples.")
    return waveform


def ffmpeg_executable() -> str:
    """Find a system FFmpeg or the explicitly declared portable dependency."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("FFmpeg is required; install FFmpeg or imageio-ffmpeg.") from exc


def resample_audio(
    waveform: torch.Tensor, sample_rate: int, target_sr: int = SAMPLE_RATE
) -> torch.Tensor:
    """Apply an anti-aliased polyphase resampler, retaining device and dtype."""
    validate_waveform(waveform)
    validate_sample_rate(sample_rate)
    validate_sample_rate(target_sr)
    if sample_rate == target_sr:
        return waveform.clone()
    divisor = math.gcd(sample_rate, target_sr)
    signal = waveform.detach().cpu().to(torch.float64).numpy()
    result = resample_poly(signal, target_sr // divisor, sample_rate // divisor)
    return torch.as_tensor(result.copy(), dtype=waveform.dtype, device=waveform.device)


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> tuple[torch.Tensor, int]:
    """Load WAV/FLAC/MP3 (or FFmpeg-supported formats) as mono audio.

    Only the requested file is decoded. Unsupported/corrupt files fail explicitly;
    an FFmpeg fallback supports browser WebM/OGG and systems without MP3 libsndfile.
    """
    validate_sample_rate(target_sr)
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {source}")
    if source.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {source}")
    try:
        samples, source_sr = sf.read(source, dtype="float32", always_2d=True)
        validate_sample_rate(source_sr)
        waveform = torch.from_numpy(samples.mean(axis=1).copy())
        validate_waveform(waveform)
        return resample_audio(waveform, source_sr, target_sr), target_sr
    except (sf.LibsndfileError, sf.SoundFileRuntimeError) as decode_error:
        command = [
            ffmpeg_executable(),
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
        try:
            result = subprocess.run(command, capture_output=True, check=True, timeout=60)
        except (subprocess.SubprocessError, OSError) as exc:
            raise ValueError(f"Cannot decode audio file: {source}") from exc
        samples = np.frombuffer(result.stdout, dtype="<f4").copy()
        waveform = torch.from_numpy(samples)
        try:
            validate_waveform(waveform)
        except ValueError:
            raise ValueError(f"Decoded audio is empty or invalid: {source}") from decode_error
        return waveform, target_sr


def _sample_count(seconds: float, sample_rate: int, name: str) -> int:
    validate_sample_rate(sample_rate)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    count = round(seconds * sample_rate)
    if count < 1:
        raise ValueError(f"{name} must cover at least one sample.")
    return count


def fixed_window(
    waveform: torch.Tensor,
    sample_rate: int = SAMPLE_RATE,
    duration_sec: float = WINDOW_SECONDS,
    crop: Literal["center", "random"] = "center",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Center/random-crop or repeat-pad audio to a fixed number of samples.

    Pass a seeded CPU generator for reproducible random training crops. Short
    inputs repeat from their beginning; silence is never inserted as padding.
    """
    validate_waveform(waveform)
    count = _sample_count(duration_sec, sample_rate, "Window duration")
    if crop not in {"center", "random"}:
        raise ValueError("Crop mode must be 'center' or 'random'.")
    length = waveform.numel()
    if length < count:
        return waveform.repeat(math.ceil(count / length))[:count].clone()
    if crop == "random":
        start = int(torch.randint(length - count + 1, (1,), generator=generator).item())
    else:
        start = (length - count) // 2
    return waveform[start : start + count].clone()


@dataclass(frozen=True)
class AudioWindow:
    """A padded inference window whose timestamps describe only actual audio."""

    waveform: torch.Tensor
    start_sec: float
    end_sec: float
    valid_samples: int


def sliding_windows(
    waveform: torch.Tensor,
    sample_rate: int = SAMPLE_RATE,
    window_sec: float = 2.0,
    hop_sec: float = 0.5,
) -> Iterator[AudioWindow]:
    """Yield full windows and at most one partial tail covering the audio end.

    The final partial window is repeat-padded, but its end timestamp is clipped
    to the source duration. No extra windows follow one that reaches the end.
    """
    validate_waveform(waveform)
    size = _sample_count(window_sec, sample_rate, "Window duration")
    hop = _sample_count(hop_sec, sample_rate, "Hop duration")
    if hop > size:
        raise ValueError("Hop duration must not exceed window duration.")
    for start in range(0, waveform.numel(), hop):
        end = min(start + size, waveform.numel())
        yield AudioWindow(
            fixed_window(waveform[start:end], sample_rate, window_sec),
            start / sample_rate,
            end / sample_rate,
            end - start,
        )
        if end == waveform.numel():
            break

"""Decode bounded uploads for inference and provide playable demo presets."""

import io
import json
import math
import wave
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import torch
from fastapi import HTTPException
from pydantic import BaseModel

from voxguard.data.audio import SAMPLE_RATE, resample_audio

MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 120
MAX_NATIVE_RATE = 192_000
MAX_POLYPHASE_FACTOR = 32_000
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"

# Constrain demuxing to the documented audio containers, including browser recordings.
FORMATS = {
    ".wav": ("wav", "audio/wav"),
    ".flac": ("flac", "audio/flac"),
    ".mp3": ("mp3", "audio/mpeg"),
    ".webm": ("matroska,webm", "audio/webm"),
    ".ogg": ("ogg", "audio/ogg"),
}


def decode_audio(data: bytes, filename: str) -> np.ndarray:
    if not data:
        raise HTTPException(422, "The audio file is empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Audio uploads must be at most 20 MiB.")
    fmt = FORMATS.get(Path(filename).suffix.lower())
    if fmt is None:
        raise HTTPException(415, "Supported audio formats are WAV, FLAC, MP3, WebM and Ogg.")
    try:
        with av.open(io.BytesIO(data), options={"format_whitelist": fmt[0]}) as container:
            streams = container.streams.audio
            if not streams or set(container.format.name.split(",")).isdisjoint(fmt[0].split(",")):
                raise HTTPException(422, "The file does not contain the expected audio format.")
            stream = streams[0]
            chunks = []
            input_samples = 0
            native_rate = stream.codec_context.sample_rate
            if not 0 < native_rate <= MAX_NATIVE_RATE:
                raise HTTPException(422, "The input sample rate must be in the range 1–192000 Hz.")
            divisor = math.gcd(native_rate, SAMPLE_RATE)
            if max(native_rate, SAMPLE_RATE) // divisor > MAX_POLYPHASE_FACTOR:
                raise HTTPException(
                    422, "This input sample rate requires an oversized resampling filter."
                )
            # Convert packed or integer frames to planar float at the original rate and layout.
            converter = av.AudioResampler(format="fltp")
            for frame in container.decode(stream):
                if frame.sample_rate != native_rate:
                    raise HTTPException(422, "The sample rate changes within the audio track.")
                input_samples += frame.samples
                if input_samples > MAX_AUDIO_SECONDS * native_rate:
                    raise HTTPException(413, "Audio clips must be at most 120 seconds.")
                for converted in converter.resample(frame):
                    channels = converted.to_ndarray()
                    chunks.append(channels[0] if len(channels) == 1 else channels.mean(axis=0))
    except (av.error.FFmpegError, ValueError, OverflowError) as error:
        raise HTTPException(422, "The audio file could not be decoded.") from error
    if not chunks or not any(chunk.size for chunk in chunks):
        raise HTTPException(422, "The audio track contains no samples.")
    signal = np.concatenate(chunks)
    if not np.isfinite(signal).all():
        raise HTTPException(422, "The audio track contains invalid sample values.")
    if native_rate == SAMPLE_RATE:
        return signal
    return resample_audio(torch.from_numpy(signal), native_rate).numpy()


class Interval(BaseModel):
    start_sec: float
    end_sec: float


class Sample(BaseModel):
    id: str
    title: str
    description: str
    duration_sec: float | None
    audio_url: str
    ground_truth_intervals: list[Interval]


_MOCK_PRESETS = {
    "mock-reference": ("Reference tone", "Synthetic harmonic reference for the mock detector."),
    "mock-partial": ("Partial alteration", "Synthetic tone with a high-frequency insert."),
}


@lru_cache(maxsize=2)
def _mock_wav(sample_id: str) -> bytes:
    t = np.arange(6 * SAMPLE_RATE) / SAMPLE_RATE
    envelope = (1 - np.exp(-10 * t)) * (0.7 + 0.3 * np.cos(2 * np.pi * 2 * t))
    signal = envelope * (0.12 * np.sin(2 * np.pi * 220 * t) + 0.06 * np.sin(2 * np.pi * 440 * t))
    if sample_id == "mock-partial":
        signal += 0.30 * ((t >= 2.5) & (t < 4.5)) * np.sin(2 * np.pi * 5500 * t)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes((signal * 32767).astype("<i2").tobytes())
    return output.getvalue()


def _curated_samples() -> dict[str, tuple[Sample, Path]]:
    files = {
        path.name: path
        for path in sorted(SAMPLES_DIR.glob("*"))
        if path.suffix.lower() in FORMATS and path.is_file() and not path.is_symlink()
    }
    manifest = SAMPLES_DIR / "manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))["samples"] if manifest.is_file() else []
    listed = {row["file"] for row in rows}
    # Keep locally added presets available even when they have no annotated metadata.
    rows.extend(
        {"id": path.stem, "file": path.name} for path in files.values() if path.name not in listed
    )
    catalog = {}
    for row in rows:
        path = files.get(row["file"])
        if path is None:
            raise RuntimeError(f"Missing or unsupported curated audio file: {row['file']}")
        sample_id = row["id"]
        if sample_id in catalog or sample_id in _MOCK_PRESETS:
            raise RuntimeError(f"Duplicate audio preset ID: {sample_id}")
        sample = Sample(
            id=sample_id,
            title=sample_id.replace("_", " "),
            description=row.get("description", "Curated audio preset."),
            duration_sec=row.get("duration_sec"),
            audio_url=f"/api/samples/{sample_id}/audio",
            ground_truth_intervals=row.get("ground_truth_spoof_intervals", []),
        )
        catalog[sample_id] = sample, path
    return catalog


def list_samples(mode: str) -> list[Sample]:
    samples = [sample for sample, _ in _curated_samples().values()]
    if mode == "mock":
        for sample_id, (title, description) in _MOCK_PRESETS.items():
            intervals = (
                [Interval(start_sec=2.5, end_sec=4.5)] if sample_id == "mock-partial" else []
            )
            samples.append(
                Sample(
                    id=sample_id,
                    title=title,
                    description=description,
                    duration_sec=6,
                    audio_url=f"/api/samples/{sample_id}/audio",
                    ground_truth_intervals=intervals,
                )
            )
    return samples


def read_sample(mode: str, sample_id: str) -> tuple[str, bytes, str]:
    if mode == "mock" and sample_id in _MOCK_PRESETS:
        return sample_id + ".wav", _mock_wav(sample_id), "audio/wav"
    preset = _curated_samples().get(sample_id)
    if preset is None:
        raise HTTPException(404, "Audio preset not found.")
    _, path = preset
    with path.open("rb") as source:
        data = source.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Audio presets must be at most 20 MiB.")
    return path.name, data, FORMATS[path.suffix.lower()][1]

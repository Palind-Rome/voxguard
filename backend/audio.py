"""Decode bounded uploads for inference and provide playable demo presets."""

import io
import wave
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel

SAMPLE_RATE = 16_000
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 120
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
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
            chunks = []
            count = 0
            input_samples = 0
            native_rate = 0
            for frame in container.decode(stream):
                if frame.sample_rate <= 0:
                    raise HTTPException(422, "The audio track has an invalid sample rate.")
                input_samples += frame.samples
                native_rate = frame.sample_rate
                if input_samples > MAX_AUDIO_SECONDS * native_rate:
                    raise HTTPException(413, "Audio clips must be at most 120 seconds.")
                for converted in resampler.resample(frame):
                    count += converted.samples
                    if count > MAX_AUDIO_SECONDS * SAMPLE_RATE:
                        raise HTTPException(413, "Audio clips must be at most 120 seconds.")
                    chunks.append(converted.to_ndarray().reshape(-1))
            if not input_samples:
                raise HTTPException(422, "The audio track contains no samples.")
            # Short clips can end before the resampling filter produces its first sample.
            # Feed silence through the filter, then crop its output to the original duration.
            if not count:
                pad_size = 64 + (64 * native_rate + SAMPLE_RATE - 1) // SAMPLE_RATE
                pad = av.AudioFrame(frame.format.name, frame.layout.name, pad_size)
                pad.sample_rate = native_rate
                silence = b"\x80" if frame.format.name.startswith("u8") else b"\x00"
                for plane in pad.planes:
                    plane.update(silence * plane.buffer_size)
                chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(pad))
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    except (av.error.FFmpegError, ValueError, OverflowError) as error:
        raise HTTPException(422, "The audio file could not be decoded.") from error
    if not chunks or not any(chunk.size for chunk in chunks):
        raise HTTPException(422, "The audio track contains no samples.")
    length = max(1, (input_samples * SAMPLE_RATE + native_rate - 1) // native_rate)
    signal = np.concatenate(chunks)[:length]
    if signal.size > MAX_AUDIO_SECONDS * SAMPLE_RATE:
        raise HTTPException(413, "Audio clips must be at most 120 seconds.")
    if not np.isfinite(signal).all():
        raise HTTPException(422, "The audio track contains invalid sample values.")
    return signal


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


def _audio_files() -> dict[str, Path]:
    return {
        path.stem: path
        for path in sorted(SAMPLES_DIR.glob("*"))
        if path.suffix.lower() in FORMATS and path.is_file() and not path.is_symlink()
    }


def list_samples(mode: str) -> list[Sample]:
    samples = []
    for sample_id in _audio_files():
        samples.append(
            Sample(
                id=sample_id,
                title=sample_id.replace("_", " "),
                description="Curated audio preset.",
                duration_sec=None,
                audio_url=f"/api/samples/{sample_id}/audio",
                ground_truth_intervals=[],
            )
        )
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
    path = _audio_files().get(sample_id)
    if path is None:
        raise HTTPException(404, "Audio preset not found.")
    with path.open("rb") as source:
        data = source.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Audio presets must be at most 20 MiB.")
    return path.name, data, FORMATS[path.suffix.lower()][1]

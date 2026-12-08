"""CPU-only regression tests for real decoding, windowing, protocols, and channels."""

import csv
import subprocess

import numpy as np
import pytest
import soundfile as sf
import torch

from voxguard.data import (
    ASVspoof2019LA,
    InTheWildDataset,
    additive_noise,
    apply_distortion,
    fixed_window,
    load_audio,
    sliding_windows,
)
from voxguard.data.audio import ffmpeg_executable


def tone(frequency=440, sample_rate=16000, duration=0.4):
    t = torch.arange(round(duration * sample_rate)) / sample_rate
    return 0.2 * torch.sin(2 * torch.pi * frequency * t)


@pytest.mark.parametrize("extension", ["wav", "flac"])
def test_real_file_downmix_and_resample(tmp_path, extension):
    path = tmp_path / f"stereo.{extension}"
    left = tone(sample_rate=48000)
    sf.write(path, np.column_stack((left, torch.zeros_like(left))), 48000, subtype="PCM_16")
    waveform, sr = load_audio(path)
    assert sr == 16000 and waveform.shape == (6400,)
    torch.testing.assert_close(waveform[20:-20], tone()[20:-20] / 2, atol=3e-4, rtol=0)


def test_decode_failures(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")
    empty = tmp_path / "empty.wav"
    empty.touch()
    with pytest.raises(ValueError, match="empty"):
        load_audio(empty)
    invalid = tmp_path / "invalid.wav"
    invalid.write_text("not audio")
    with pytest.raises(ValueError, match="decode"):
        load_audio(invalid)
    sf.write(empty, np.empty(0, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="nonempty"):
        load_audio(empty)


@pytest.mark.parametrize("sr", [0, -1, 16000.5, True])
def test_invalid_sample_rate_fails_before_io(sr):
    with pytest.raises(ValueError, match="Sample rate"):
        load_audio("missing.wav", target_sr=sr)


def test_crop_repeat_and_seed():
    source = torch.arange(80000, dtype=torch.float32)
    torch.testing.assert_close(fixed_window(source), source[8000:72000])
    result = fixed_window(torch.tensor([1.0, 2.0, 3.0]))
    assert result.shape == (64000,)
    torch.testing.assert_close(result[:7], torch.tensor([1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0]))
    a = fixed_window(source, crop="random", generator=torch.Generator().manual_seed(7))
    b = fixed_window(source, crop="random", generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(a, b)
    assert not torch.equal(a, fixed_window(source))


@pytest.mark.parametrize(
    "samples, ends",
    [
        (4000, [0.25]),
        (32000, [2.0]),
        (64000, [2.0, 2.5, 3.0, 3.5, 4.0]),
        (68000, [2.0, 2.5, 3.0, 3.5, 4.0, 4.25]),
    ],
)
def test_sliding_window_timestamps_cover_tail(samples, ends):
    windows = list(sliding_windows(torch.ones(samples)))
    assert [w.end_sec for w in windows] == ends
    assert [w.start_sec for w in windows] == [i * 0.5 for i in range(len(ends))]
    assert all(w.waveform.shape == (32000,) for w in windows)
    assert (
        windows[-1].valid_samples == min(samples, 32000)
        if samples <= 32000
        else (windows[-1].valid_samples == round((ends[-1] - windows[-1].start_sec) * 16000))
    )


@pytest.mark.parametrize(
    "kwargs", [{"hop_sec": 0}, {"window_sec": 0}, {"hop_sec": 3}, {"window_sec": float("nan")}]
)
def test_bad_windows(kwargs):
    with pytest.raises(ValueError):
        list(sliding_windows(tone(), **kwargs))


@pytest.mark.parametrize("snr", [10.0, 20.0, 7.5])
def test_noise_exact_snr_and_reproducibility(snr):
    source = tone()
    result = additive_noise(source, snr, seed=19)
    measured = 10 * torch.log10(source.square().mean() / (result - source).square().mean())
    assert measured.item() == pytest.approx(snr, abs=1e-4)
    torch.testing.assert_close(result, additive_noise(source, snr, seed=19), rtol=0, atol=0)
    assert not torch.equal(result, additive_noise(source, snr, seed=20))
    torch.testing.assert_close(additive_noise(torch.zeros(10), snr), torch.zeros(10))


def test_real_telephony_removes_high_band():
    low, high = tone(1000, duration=1), tone(6500, duration=1)
    result = apply_distortion(low + high, "telephony_8k")
    assert result.shape == low.shape
    middle = slice(200, -200)
    assert (result[middle] - low[middle]).square().mean() < 1e-6


def test_real_mp3_roundtrip_and_decoder(tmp_path):
    source = tone(duration=1)
    result = apply_distortion(source, "mp3_64k")
    assert result.shape == source.shape and torch.isfinite(result).all()
    assert not torch.equal(result, source)
    assert (result - source).square().mean() < 0.005
    torch.testing.assert_close(result, apply_distortion(source, "mp3_64k"), rtol=0, atol=0)
    original = tmp_path / "original.wav"
    compressed = tmp_path / "compressed.mp3"
    sf.write(original, source.numpy(), 16000)
    subprocess.run(
        [
            ffmpeg_executable(),
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(original),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(compressed),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    loaded, rate = load_audio(compressed)
    assert rate == 16000 and loaded.shape == source.shape
    assert (loaded - source).square().mean() < 0.005


def test_distortion_dispatch_validation():
    source = tone()
    assert apply_distortion(source, "none").data_ptr() != source.data_ptr()
    torch.testing.assert_close(apply_distortion(source, "noise_20db"), additive_noise(source, 20))
    torch.testing.assert_close(apply_distortion(source, snr_db=12), additive_noise(source, 12))
    for name, kwargs in [
        ("invalid", {}),
        ("mp3_64k", {"snr_db": 10}),
        ("none", {"snr_db": float("nan")}),
    ]:
        with pytest.raises(ValueError):
            apply_distortion(source, name, **kwargs)


@pytest.mark.parametrize(
    "waveform",
    [
        torch.empty(0),
        torch.ones(2, 2),
        torch.tensor([float("nan")]),
        torch.ones(10, dtype=torch.int32),
    ],
)
def test_invalid_waveforms(waveform):
    with pytest.raises(ValueError):
        fixed_window(waveform)


@pytest.mark.parametrize("split,suffix", [("train", "trn"), ("dev", "trl"), ("eval", "trl")])
def test_asvspoof_protocol_lazy_loading(tmp_path, split, suffix):
    directory = tmp_path / "ASVspoof2019_LA_cm_protocols"
    directory.mkdir()
    protocol = directory / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt"
    protocol.write_text("speaker LA_00001 - - bonafide\nspeaker LA_00002 - A01 spoof\n")
    dataset = ASVspoof2019LA(tmp_path, split)
    assert len(dataset) == 2
    assert [r.label for r in dataset.records] == [0, 1]
    with pytest.raises(FileNotFoundError):
        dataset[0]
    audio_dir = tmp_path / f"ASVspoof2019_LA_{split}" / "flac"
    audio_dir.mkdir(parents=True)
    sf.write(audio_dir / "LA_00001.flac", tone(), 16000)
    sample = dataset[0]
    assert sample["waveform"].shape == (64000,) and sample["label"] == 0
    assert sample["speaker_id"] == "speaker" and sample["sample_rate"] == 16000


def test_in_the_wild_csv_and_traversal(tmp_path):
    metadata = tmp_path / "meta.csv"
    with metadata.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(
            [
                ["file", "speaker", "label"],
                ["001.wav", "Speaker A", "bona-fide"],
                ["002.wav", "Speaker B", "spoof"],
            ]
        )
    dataset = InTheWildDataset(tmp_path)
    assert [r.label for r in dataset.records] == [0, 1]
    sf.write(tmp_path / "001.wav", tone(), 16000)
    assert dataset[0]["waveform"].shape == (64000,)
    metadata.write_text("file,speaker,label\n../outside.wav,person,spoof\n")
    with pytest.raises(ValueError, match="unsafe"):
        InTheWildDataset(tmp_path)
    metadata.write_text("file,speaker,label\n001.wav,person,unknown\n")
    with pytest.raises(ValueError, match="label"):
        InTheWildDataset(tmp_path)


def test_dataset_crop_is_repeatable_across_epochs(tmp_path):
    from voxguard.data import AudioDataset, AudioRecord

    path = tmp_path / "ramp.wav"
    sf.write(path, np.linspace(-0.8, 0.8, 96000), 16000, subtype="FLOAT")
    dataset = AudioDataset([AudioRecord(path, "ramp", 0)], crop="random", seed=42)
    first = dataset[0]["waveform"]
    torch.testing.assert_close(first, dataset[0]["waveform"])
    dataset.set_epoch(1)
    assert not torch.equal(first, dataset[0]["waveform"])
    dataset.set_epoch(0)
    torch.testing.assert_close(first, dataset[0]["waveform"])
    with pytest.raises(ValueError):
        dataset.set_epoch(-1)

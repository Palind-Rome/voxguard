"""Lazy protocol-based datasets. Label convention: bonafide=0, spoof=1."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import Dataset

from .audio import SAMPLE_RATE, fixed_window, load_audio

LABELS = {"bonafide": 0, "bona-fide": 0, "bona fide": 0, "real": 0, "spoof": 1, "fake": 1}


def parse_label(label: str) -> int:
    """Reject unknown labels instead of silently treating them as genuine."""
    try:
        return LABELS[label.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported audio label: {label!r}.") from exc


@dataclass(frozen=True)
class AudioRecord:
    """Small metadata record; never stores decoded audio."""

    path: Path
    utterance_id: str
    label: int
    speaker_id: str = ""
    attack_id: str = ""


class AudioDataset(Dataset):
    """Decode one record at a time with deterministic per-epoch crop seeds."""

    def __init__(
        self,
        records: list[AudioRecord],
        *,
        crop: str = "center",
        seed: int = 0,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        if not records:
            raise ValueError("Audio dataset must contain at least one record.")
        if crop not in {"center", "random"}:
            raise ValueError("Crop mode must be 'center' or 'random'.")
        self.records = records
        self.crop = crop
        self.seed = seed
        self.epoch = 0
        self.transform = transform

    def set_epoch(self, epoch: int) -> None:
        """Set a nonnegative epoch for reproducible, changing training crops."""
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer.")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        waveform, sample_rate = load_audio(record.path)
        if self.transform is not None:
            waveform = self.transform(waveform)
        generator = torch.Generator().manual_seed(self.seed + self.epoch * len(self) + index)
        return {
            "waveform": fixed_window(waveform, sample_rate, crop=self.crop, generator=generator),
            "label": record.label,
            "sample_rate": SAMPLE_RATE,
            "utterance_id": record.utterance_id,
            "path": str(record.path),
            "speaker_id": record.speaker_id,
            "attack_id": record.attack_id,
        }


class ASVspoof2019LA(AudioDataset):
    """Read the official five-column LA train/dev/eval CM protocols.

    ``root`` is the LA directory containing ASVspoof2019_LA_<split>/flac and
    ASVspoof2019_LA_cm_protocols. Protocol/audio overrides allow mounted layouts.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        *,
        protocol_path: str | Path | None = None,
        audio_dir: str | Path | None = None,
        **kwargs,
    ):
        if split not in {"train", "dev", "eval"}:
            raise ValueError("ASVspoof split must be 'train', 'dev', or 'eval'.")
        root = Path(root)
        suffix = "trn" if split == "train" else "trl"
        protocol = (
            Path(protocol_path)
            if protocol_path
            else (
                root / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt"
            )
        )
        audio_root = Path(audio_dir) if audio_dir else root / f"ASVspoof2019_LA_{split}" / "flac"
        records = []
        seen = set()
        with protocol.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Invalid ASVspoof protocol row at line {line_number}.")
                speaker, utterance, _, attack, label = fields
                if utterance in seen or Path(utterance).name != utterance or "\\" in utterance:
                    raise ValueError(f"Duplicate or unsafe utterance ID at line {line_number}.")
                seen.add(utterance)
                records.append(
                    AudioRecord(
                        audio_root / f"{utterance}.flac",
                        utterance,
                        parse_label(label),
                        speaker,
                        attack,
                    )
                )
        super().__init__(records, **kwargs)


class InTheWildDataset(AudioDataset):
    """Read official meta.csv (file,speaker,label); allow metadata.csv layouts."""

    def __init__(self, root: str | Path, *, metadata_path: str | Path | None = None, **kwargs):
        root = Path(root).resolve()
        metadata = Path(metadata_path) if metadata_path else root / "meta.csv"
        if metadata_path is None and not metadata.exists():
            metadata = root / "metadata.csv"
        records = []
        seen = set()
        with metadata.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"file", "speaker", "label"}.issubset(reader.fieldnames or []):
                raise ValueError("In-the-Wild metadata requires file, speaker, and label columns.")
            for line_number, row in enumerate(reader, 2):
                if not row["file"] or not row["label"]:
                    raise ValueError(f"Missing metadata value at line {line_number}.")
                path = (root / row["file"]).resolve()
                if not path.is_relative_to(root) or path in seen:
                    raise ValueError(f"Duplicate or unsafe audio path at line {line_number}.")
                seen.add(path)
                records.append(
                    AudioRecord(path, row["file"], parse_label(row["label"]), row["speaker"] or "")
                )
        super().__init__(records, **kwargs)

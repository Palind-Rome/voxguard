"""Combine generated spoof trials and held-out human recordings for EER/AUC evaluation."""

import argparse
import csv
from pathlib import Path

import soundfile as sf

from experiments.evaluate import file_sha256
from voxguard.data import load_audio
from voxguard.data.datasets import parse_label


def prepare(tts_manifest, tts_root, human_manifest, human_root, output_dir):
    output = Path(output_dir).resolve()
    rows = []
    for prefix, manifest, root, label in (
        ("spoof", tts_manifest, tts_root, 1), ("human", human_manifest, human_root, 0)
    ):
        root = Path(root).resolve()
        with Path(manifest).open(encoding="utf-8", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        if not source_rows:
            raise ValueError(f"No trials in {manifest}.")
        for index, row in enumerate(source_rows):
            source = (root / row["file"]).resolve()
            if not source.is_relative_to(root) or parse_label(row["label"]) != label:
                raise ValueError("Source paths and class labels must match their corpus.")
            if prefix == "spoof" and row.get("status") != "ready":
                raise ValueError("Generate every planned spoof trial before preparing evaluation.")
            if row.get("sha256") and file_sha256(source) != row["sha256"]:
                raise ValueError(f"Source checksum changed: {source.name}")
            waveform, _ = load_audio(source)
            name = f"{prefix}_{index+1:03d}.wav"
            output.mkdir(parents=True, exist_ok=True)
            destination = output / name
            sf.write(destination, waveform.numpy(), 16000, subtype="PCM_16")
            rows.append({"file": name, "label": "spoof" if label else "bonafide",
                         "generator": row.get("generator", "human"),
                         "speaker": row.get("speaker", row.get("voice", "")),
                         "source_file": row["file"], "sha256": file_sha256(destination),
                         "status": "ready"})
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts-manifest", default="experiments/datasets/modern_tts_manifest.csv")
    parser.add_argument("--tts-root", default="data/modern_tts")
    parser.add_argument("--human-manifest", required=True, help="CSV containing file,label,speaker.")
    parser.add_argument("--human-root", required=True)
    parser.add_argument("--output-dir", default="data/modern_eval")
    args = parser.parse_args()
    prepare(args.tts_manifest, args.tts_root, args.human_manifest, args.human_root, args.output_dir)


if __name__ == "__main__":
    main()

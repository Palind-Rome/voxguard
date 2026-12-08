"""Build 8-12 16 kHz demo WAVs with exact splice intervals and provenance."""

import argparse
import json
import math
from pathlib import Path

import soundfile as sf
import torch

from experiments.evaluate import file_sha256
from voxguard.data import apply_distortion, load_audio


def splice(real, fake, start_sec, end_sec, *, fade_ms=10):
    """Replace a human interval with a synthetic clip; fade entirely inside the inserted span."""
    if not isinstance(start_sec, (float, int)) or not isinstance(end_sec, (float, int)):
        raise ValueError("Measure start_sec/end_sec on the human source before creating a splice.")
    start, end = round(start_sec*16000), round(end_sec*16000)
    if not 0 <= start < end <= real.numel() or fake.numel() == 0:
        raise ValueError("Splice interval must be nonempty and contained in the human source.")
    count = min(round(fade_ms*16), fake.numel()//2, (end-start)//2)
    if fade_ms < 0:
        raise ValueError("Crossfade duration must be nonnegative.")
    inserted = fake.clone()
    if count:
        ramp = torch.linspace(0, 1, count)
        inserted[:count] = real[start:start+count]*(1-ramp) + inserted[:count]*ramp
        inserted[-count:] = inserted[-count:]*(1-ramp) + real[end-count:end]*ramp
    combined = torch.cat((real[:start], inserted, real[end:]))
    return combined, {"start_sec": start/16000, "end_sec": (start+fake.numel())/16000}


def build_samples(spec_path, output_dir="samples"):
    specification = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    entries = specification["samples"]
    if not 8 <= len(entries) <= 12:
        raise ValueError("The curated sample pack must contain 8-12 entries.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    ids, manifest, size_total = set(), [], 0
    for entry in entries:
        sample_id = entry["id"]
        if not sample_id.replace("_", "").isalnum() or sample_id in ids:
            raise ValueError("Sample IDs must be distinct alphanumeric/underscore names.")
        ids.add(sample_id)
        waveform, _ = load_audio(entry["source"])
        operation = entry.get("operation", "copy")
        intervals = []
        if operation == "splice":
            fake, _ = load_audio(entry["replacement_source"])
            waveform, interval = splice(waveform, fake, entry.get("start_sec"), entry.get("end_sec"))
            intervals = [interval]
            if not 6 <= len(waveform)/16000 <= 10:
                raise ValueError("Partial-spoof examples must last 6-10 seconds.")
        elif operation == "distort":
            waveform = apply_distortion(waveform, entry["distortion"], seed=42)
        elif operation != "copy":
            raise ValueError("Sample operation must be copy, splice or distort.")
        if entry["label"] not in {"bonafide", "spoof"} or (intervals and entry["label"] != "spoof"):
            raise ValueError("Provide accurate bonafide/spoof labels; partial splices are spoof.")
        # PCM16 headers plus samples allow checking the budget before writing the file.
        size_total += 44 + len(waveform)*2
        if size_total >= 15_000_000:
            raise ValueError("The curated WAV pack exceeds the 15 MB budget.")
        destination = output / f"{sample_id}.wav"
        sf.write(destination, waveform.numpy(), 16000, subtype="PCM_16")
        manifest.append({"id": sample_id, "file": destination.name, "label": entry["label"],
                         "description": entry["description"], "generator": entry.get("generator", "human"),
                         "sample_rate": 16000, "duration_sec": len(waveform)/16000,
                         "sha256": file_sha256(destination), "source": entry["source"],
                         "source_sha256": file_sha256(entry["source"]),
                         "replacement_source_sha256": file_sha256(entry["replacement_source"])
                         if operation == "splice" else None,
                         "ground_truth_spoof_intervals": intervals,
                         "listening_review": entry.get("listening_review", "pending")})
    partial = [r for r in manifest if r["ground_truth_spoof_intervals"]]
    if len(partial) < 2 or sum(r["label"] == "bonafide" for r in manifest) < 2:
        raise ValueError("Include at least two human and two partial-spoof examples.")
    if sum(p.stat().st_size for p in output.glob("*.wav")) >= 15_000_000:
        raise ValueError("Existing and new sample WAVs exceed the 15 MB budget.")
    for row in manifest:
        if not math.isfinite(row["duration_sec"]):
            raise ValueError("Invalid audio duration.")
    (output / "manifest.json").write_text(json.dumps({"samples": manifest}, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", default="samples")
    args = parser.parse_args()
    build_samples(args.spec, args.output_dir)


if __name__ == "__main__":
    main()

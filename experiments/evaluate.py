"""Evaluate a trained checkpoint: python -m experiments.evaluate --help."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from voxguard.data import ASVspoof2019LA, AudioDataset, AudioRecord, InTheWildDataset
from voxguard.data.datasets import parse_label
from voxguard.data.distortions import DISTORTIONS, apply_distortion
from voxguard.models import build_model

from .metrics import ASVErrorRates, summarize

DISPLAY_NAMES = {
    "mfcc_lcnn": "MFCC + LCNN", "lfcc_lcnn": "LFCC + LCNN",
    "rawnet2": "RawNet2", "xlsr_aasist": "XLS-R 300M + AASIST",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_detector(checkpoint_path, device="cpu", *, mmap=False):
    """Restore architecture metadata and tensors without downloading an SSL backbone."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    # Older torch.save archives cannot be memory-mapped.
    mapped = mmap and zipfile.is_zipfile(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=mapped)
    for field in ("model_id", "model_kwargs", "model_state_dict", "epoch"):
        if field not in checkpoint:
            raise ValueError(f"Checkpoint is missing required metadata: {field}")
    kwargs = dict(checkpoint["model_kwargs"])
    if checkpoint["model_id"] == "xlsr_aasist":
        kwargs["pretrained"] = False
    # The 300M backbone's parameters are entirely restored by state_dict. Build
    # its shapes on the meta device to avoid allocating another full CPU copy.
    if mapped and checkpoint["model_id"] == "xlsr_aasist":
        with torch.device("meta"):
            model = build_model(checkpoint["model_id"], **kwargs)
    else:
        model = build_model(checkpoint["model_id"], **kwargs)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, assign=mapped)
    return model.to(device).eval(), checkpoint


def manifest_dataset(root, manifest):
    root = Path(root).resolve()
    records = []
    seen = set()
    with Path(manifest).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("status", "ready") != "ready":
                raise ValueError("The evaluation manifest contains pending generation trials.")
            path = (root / row["file"]).resolve()
            if not path.is_relative_to(root) or path in seen:
                raise ValueError("Manifest paths must be unique and contained in the data root.")
            seen.add(path)
            if row.get("sha256") and file_sha256(path) != row["sha256"]:
                raise ValueError(f"Evaluation audio checksum mismatch: {path.name}")
            records.append(AudioRecord(path, path.stem, parse_label(row["label"]),
                                       row.get("speaker", ""), row.get("generator", "")))
    return AudioDataset(records)


class DistortedDataset(torch.utils.data.Dataset):
    """Apply the selected channel to the full recording before common windowing."""

    def __init__(self, dataset, distortion, seed):
        self.dataset, self.distortion, self.seed = dataset, distortion, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # Copy metadata only; the base dataset remains immutable across workers.
        one = AudioDataset([self.dataset.records[index]], transform=lambda waveform:
                           apply_distortion(waveform, self.distortion, seed=self.seed + index))
        return one[0]


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def profile_latency(model, waveform, *, warmup=5, repeats=20):
    """Batch-one device-resident forward latency, excluding decoding and host transfer."""
    if warmup < 0 or repeats < 1 or waveform.shape != (1, 64000):
        raise ValueError("Latency profiling requires one 4 s waveform and positive repeats.")
    for _ in range(warmup):
        model(waveform)
    synchronize(waveform.device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(waveform)
        synchronize(waveform.device)
        times.append((time.perf_counter() - start) * 1000)
    return {"latency_ms": float(np.mean(times)), "latency_p50_ms": float(np.median(times)),
            "latency_p95_ms": float(np.percentile(times, 95)), "latency_repeats": repeats}


@torch.inference_mode()
def evaluate(model, dataset, *, device="cpu", batch_size=16, workers=0):
    model.eval()
    labels, scores, ids = [], [], []
    for batch in DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False):
        waveform = batch["waveform"].to(device)
        logits = model(waveform)
        scores.extend((logits[:, 0] - logits[:, 1]).float().cpu().tolist())
        labels.extend(batch["label"].tolist())
        ids.extend(batch["utterance_id"])
    return labels, scores, ids


def run_evaluation(*, checkpoint, dataset, dataset_name, output, distortion="none", seed=42,
                   device="cpu", batch_size=16, workers=0, asv=None, latency_repeats=20):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, metadata = load_detector(checkpoint, device)
    distorted = DistortedDataset(dataset, distortion, seed)
    start = time.perf_counter()
    labels, scores, ids = evaluate(model, distorted, device=device,
                                  batch_size=batch_size, workers=workers)
    elapsed = time.perf_counter() - start
    metrics = summarize(labels, scores, asv)
    latency = profile_latency(model, distorted[0]["waveform"].unsqueeze(0).to(device),
                              repeats=latency_repeats)
    model_id = metadata["model_id"]
    result = {
        "mode": "live", "model_id": model_id, "display_name": DISPLAY_NAMES[model_id],
        "dataset": dataset_name, "distortion": distortion, "seed": seed,
        "checkpoint_sha256": file_sha256(checkpoint), "checkpoint_epoch": metadata["epoch"],
        "device": str(device), "device_name": torch.cuda.get_device_name(device)
        if torch.device(device).type == "cuda" else platform.processor() or "CPU",
        "torch_version": str(torch.__version__), "precision": "fp32", "elapsed_sec": elapsed,
        "n_trials": len(labels), "labels": labels, "scores": scores, "utterance_ids": ids,
        "asv_error_rates": asdict(asv) if asv else None, **metrics, **latency,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["utterance_id", "label", "bonafide_score"])
        writer.writerows(zip(ids, labels, scores))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=["asvspoof2019_eval", "in_the_wild", "modern_tts"],
                        required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--manifest", help="Required CSV for modern_tts; file,label columns.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distortion", choices=DISTORTIONS, default="none")
    parser.add_argument("--asv-rates", help="JSON with pfa, pmiss and pmiss_spoof fractions.")
    args = parser.parse_args()
    if args.dataset == "asvspoof2019_eval":
        dataset = ASVspoof2019LA(args.data_dir, split="eval")
    elif args.dataset == "in_the_wild":
        dataset = InTheWildDataset(args.data_dir)
    else:
        if not args.manifest:
            parser.error("--manifest is required for modern_tts")
        dataset = manifest_dataset(args.data_dir, args.manifest)
    asv = ASVErrorRates(**json.loads(Path(args.asv_rates).read_text())) if args.asv_rates else None
    run_evaluation(checkpoint=args.checkpoint, dataset=dataset, dataset_name=args.dataset,
                   output=args.output, distortion=args.distortion, seed=args.seed,
                   device=args.device, batch_size=args.batch_size, workers=args.workers, asv=asv)


if __name__ == "__main__":
    main()

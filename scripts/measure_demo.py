"""Measure the live Studio's warmed, batch-one forward latency on this computer."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from voxguard.data import fixed_window, load_audio
from voxguard.inference.live_engine import LiveEngine
from voxguard.inference.predictor import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")

    root = Path(__file__).resolve().parents[1]
    engine = LiveEngine(device=args.device, runtime="torch")
    predictor = Predictor("live", live_factory=lambda: engine)
    waveform, _ = load_audio(root / "samples/human_female_1.wav")
    audio = fixed_window(waveform).numpy()
    timings = {model.model_id: [] for model in predictor.models()}
    for _ in range(args.repeats):
        result = predictor.analyze(audio, "4s.wav", include_gradcam=False, include_timeline=False)
        for row in result.model_results:
            timings[row.model_id].append(row.latency_ms)

    print(json.dumps({
        "device": torch.cuda.get_device_name() if engine.device == "cuda" else platform.processor(),
        "runtime": "PyTorch " + torch.__version__,
        "precision": "CUDA FP16 autocast" if engine.device == "cuda" else "CPU FP32",
        "batch_size": 1, "clip_sec": 4, "repeats": args.repeats,
        "forward_latency_ms": {
            model: {"median": float(np.median(times)), "p95": float(np.percentile(times, 95))}
            for model, times in timings.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()

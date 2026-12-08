"""A real CPU forward and result export, using tiny temporary test-only weights."""

import json

import numpy as np
import pytest
import soundfile as sf
import torch

from experiments.evaluate import load_detector, manifest_dataset, run_evaluation
from experiments.plot_results import build_summary
from voxguard.models import build_model


def test_evaluate_checkpoint_and_plot(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = build_model("lfcc_lcnn", channels=(2, 4, 4))
        checkpoint = tmp_path / "test_only.pth"
        torch.save({"model_id": "lfcc_lcnn", "model_kwargs": {"channels": [2, 4, 4]},
                    "model_state_dict": model.state_dict(), "epoch": 0}, checkpoint)
        for name, frequency in [("real", 440), ("fake", 2000)]:
            sf.write(tmp_path / f"{name}.wav", np.sin(np.arange(64000)*frequency*2*np.pi/16000),
                     16000)
        manifest = tmp_path / "trials.csv"
        manifest.write_text("file,label\nreal.wav,bonafide\nfake.wav,spoof\n")
        dataset = manifest_dataset(tmp_path, manifest)
        result = run_evaluation(checkpoint=checkpoint, dataset=dataset,
                                dataset_name="asvspoof2019_eval", output=tmp_path / "raw.json",
                                latency_repeats=2)
        assert result["n_trials"] == 2
        assert result["latency_ms"] > 0
        summary = build_summary([result], tmp_path / "outputs")
        assert summary["in_domain_table"][0]["min_tdcf"] is None
        assert (tmp_path / "outputs/figures/det_curve.png").stat().st_size > 1000
        assert json.loads((tmp_path / "raw.json").read_text())["mode"] == "live"
        from voxguard.inference.schemas import BenchmarkResponse

        complete = build_summary([result, {**result, "distortion": "noise_10db"}],
                                 tmp_path / "complete")
        assert BenchmarkResponse.model_validate(complete).in_domain_table[0].min_tdcf is None
        with pytest.raises(ValueError, match="Duplicate"):
            build_summary([result, result], tmp_path / "duplicate")
        with pytest.raises(ValueError, match="live"):
            build_summary([{**result, "mode": "mock"}], tmp_path / "bad")
    finally:
        torch.set_num_threads(previous)


def test_missing_and_invalid_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_detector(tmp_path / "missing.pth")
    torch.save({}, tmp_path / "invalid.pth")
    with pytest.raises(ValueError, match="metadata"):
        load_detector(tmp_path / "invalid.pth")

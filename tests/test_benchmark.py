"""Benchmark orchestration uses clearly identified test fixtures, never published results."""

from types import SimpleNamespace

import pytest

from experiments.run_full_benchmark import benchmark_matrix, run_full_benchmark
from voxguard.data import AudioRecord
from voxguard.models.registry import MODEL_IDS


def test_matrix_and_missing_checkpoint(tmp_path):
    cells = benchmark_matrix()
    assert len(cells) == 28
    assert len({tuple(cell.values()) for cell in cells}) == 28
    assert all(cell["distortion"] == "none" for cell in cells if cell["dataset"] != "asvspoof2019_eval")
    with pytest.raises(FileNotFoundError, match="Train/download"):
        run_full_benchmark({"checkpoint_dir": str(tmp_path)})


def test_full_matrix_dispatch_and_summary(tmp_path):
    for model in MODEL_IDS:
        path = tmp_path / "checkpoints" / model / "best.pth"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"test-only sentinel; injected evaluator does not load this file")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"test-only sentinel")
    dataset = SimpleNamespace(records=[AudioRecord(audio, "human", 0), AudioRecord(audio, "fake", 1)])
    calls = []

    def evaluator(**kwargs):
        calls.append(kwargs)
        return {"mode": "live", "checkpoint_sha256": "0"*64, "checkpoint_epoch": 0,
                "model_id": kwargs["checkpoint"].parent.name, "display_name": "Test fixture",
                "dataset": kwargs["dataset_name"], "distortion": kwargs["distortion"],
                "device": "test", "precision": "fp32", "latency_ms": 1., "n_trials": 2,
                "labels": [0, 1], "scores": [1., -1.], "asv_error_rates": None}

    result = run_full_benchmark({"checkpoint_dir": str(tmp_path / "checkpoints"),
                                 "output_dir": str(tmp_path / "temporary-test-results")},
                                dataset_factory=lambda: {name: dataset for name in (
                                    "asvspoof2019_eval", "in_the_wild", "modern_tts")},
                                evaluator=evaluator)
    assert len(calls) == 28
    assert len(result["in_domain_table"]) == 4
    assert len(result["cross_corpus_table"]) == 8
    assert len(result["robustness_table"]) == 16

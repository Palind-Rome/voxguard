"""Offline trainer/resume and real ONNX Runtime validation."""

import json

import pytest
import torch

from training.export_onnx import export_checkpoint
from training.train import amp_settings, capture_rng_state, restore_rng_state, train
from voxguard.models import build_model


@pytest.fixture(autouse=True)
def bound_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_cpu_training_and_resume(tmp_path):
    import numpy as np
    import soundfile as sf

    from voxguard.data import AudioDataset, AudioRecord

    records = []
    for index in range(4):
        path = tmp_path / f"{index}.wav"
        sf.write(path, np.sin(np.arange(64000)*(.1+index*.03)), 16000)
        records.append(AudioRecord(path, str(index), index % 2))
    config = {"model_id": "lfcc_lcnn", "model_kwargs": {"channels": [2, 4, 4]},
              "output_dir": str(tmp_path / "run"), "device": "cpu", "amp_dtype": "fp32",
              "epochs": 2, "batch_size": 2, "workers": 0, "learning_rate": .001,
              "seed": 42, "patience": 3}
    best = train(config, train_dataset=AudioDataset(records[:2]),
                 dev_dataset=AudioDataset(records[2:]))
    assert best.is_file()
    last = best.with_name("last.pth")
    state = torch.load(last, weights_only=True)
    assert state["epoch"] == 1
    assert "optimizer_state_dict" in state
    rows = [json.loads(line) for line in best.with_name("history.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert all(row["n_train"] == 2 for row in rows)
    # Resume from the saved state without repeating finished epochs.
    train(config, train_dataset=AudioDataset(records[:2]), dev_dataset=AudioDataset(records[2:]),
          resume=last)
    assert len(best.with_name("history.jsonl").read_text().splitlines()) == 2
    with pytest.raises(ValueError, match="overlap"):
        train(config, train_dataset=AudioDataset(records), dev_dataset=AudioDataset(records))


@pytest.mark.parametrize("model_id,kwargs", [
    ("mfcc_lcnn", {"channels": [2, 4, 4]}), ("lfcc_lcnn", {"channels": [2, 4, 4]}),
    ("rawnet2", {"sinc_channels": 4, "channels": [4, 4, 4, 4, 4, 4], "gru_hidden": 4}),
])
def test_onnx_waveform_parity(tmp_path, model_id, kwargs):
    model = build_model(model_id, **kwargs).eval()
    checkpoint = tmp_path / "test_only.pth"
    torch.save({"model_id": model_id, "model_kwargs": kwargs,
                "model_state_dict": model.state_dict(), "epoch": 0}, checkpoint)
    report = export_checkpoint(checkpoint, tmp_path / "model.onnx")
    assert report["max_abs_error"] <= 1e-3
    assert report["probes"] == 3


def test_cpu_precision_validation():
    with pytest.raises(ValueError, match="fp32"):
        amp_settings("cpu", "bf16")


def test_all_rng_state_roundtrip_is_weights_only_safe(tmp_path):
    import random

    import numpy as np

    state = capture_rng_state()
    expected = (torch.rand(3), np.random.rand(3), [random.random() for _ in range(3)])
    path = tmp_path / "rng.pth"
    torch.save(state, path)
    restored = torch.load(path, weights_only=True)
    restore_rng_state(restored, "cpu")
    torch.testing.assert_close(torch.rand(3), expected[0])
    np.testing.assert_equal(np.random.rand(3), expected[1])
    assert [random.random() for _ in range(3)] == expected[2]

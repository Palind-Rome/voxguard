"""Offline coverage for live startup, artifact selection and the analysis contract."""

import base64
import io
import json
import wave

import numpy as np
import pytest
import torch

from experiments.evaluate import file_sha256
from voxguard.data import apply_distortion, fixed_window
from voxguard.explain import spoof_timeline
from voxguard.inference import live_engine
from voxguard.inference.predictor import Predictor
from voxguard.inference.schemas import MODEL_NAMES
from voxguard.models import build_model
from voxguard.models.base import BaseDetector


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    from transformers import Wav2Vec2Config

    root = tmp_path_factory.mktemp("live-test-weights")
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    config = Wav2Vec2Config(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        conv_dim=[8] * 7,
        num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=2,
    )
    kwargs = {
        "mfcc_lcnn": {"channels": [2, 2, 4]},
        "lfcc_lcnn": {"channels": [2, 2, 4]},
        "rawnet2": {"channels": [4] * 6, "sinc_channels": 4, "gru_hidden": 4},
        "xlsr_aasist": {
            "pretrained": False,
            "backbone_config": config.to_dict(),
            "graph_dimension": 4,
            "latent_bins": 2,
            "temporal_bins": 3,
        },
    }
    entries = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        for key, options in kwargs.items():
            model = build_model(key, **options)
            path = root / key / "best.pth"
            path.parent.mkdir()
            torch.save(
                {
                    "model_id": key,
                    "model_kwargs": options,
                    "epoch": 0,
                    "model_state_dict": model.state_dict(),
                },
                path,
            )
            entries[key] = {"sha256": file_sha256(path)}
    (root / "manifest.json").write_text(json.dumps({"models": entries}), encoding="utf-8")
    yield root
    torch.set_num_threads(previous)


def test_live_native_warmup_scores_explanations_and_audio(weights, monkeypatch):
    monkeypatch.setattr(live_engine, "WEIGHTS_MANIFEST", weights / "manifest.json")
    monkeypatch.setenv("VOXGUARD_WEIGHTS_DIR", str(weights))
    monkeypatch.setenv("VOXGUARD_DEVICE", "cpu")
    calls = []
    score = live_engine.LiveEngine._score

    def trace(self, key, clip):
        calls.append((key, clip.shape))
        return score(self, key, clip)

    monkeypatch.setattr(live_engine.LiveEngine, "_score", trace)
    predictor = Predictor("live")
    assert calls == [(key, (1, 64000)) for key in MODEL_NAMES]
    assert all(model.checkpoint_loaded for model in predictor.models())
    assert [model.supports_gradcam for model in predictor.models()] == [True, True, False, False]

    audio = np.linspace(-0.25, 0.25, 44000, dtype=np.float32)
    selected = ["xlsr_aasist", "rawnet2", "lfcc_lcnn", "mfcc_lcnn"]
    result = predictor.analyze(audio, "test.wav", selected, "noise_20db", snr_db=20)
    assert [row.model_id for row in result.model_results] == selected
    assert result.verdict.primary_model_id == "xlsr_aasist"
    assert result.explainability.gradcam.model_id == "lfcc_lcnn"
    assert result.explainability.gradcam.lfcc_gradcam_base64.startswith("data:image/png;base64,")
    assert result.explainability.timeline.model_id == "lfcc_rawnet2_consensus"
    assert result.explainability.timeline.segments[-1].end_sec == len(audio) / 16000
    processed = apply_distortion(torch.from_numpy(audio), "noise_20db", snr_db=20)
    with wave.open(
        io.BytesIO(base64.b64decode(result.audio_meta.processed_audio_base64.split(",")[1]))
    ) as wav:
        assert wav.getframerate() == 16000 and wav.getnframes() == len(audio)
        np.testing.assert_array_equal(
            np.frombuffer(wav.readframes(len(audio)), "<i2"),
            (np.clip(processed.numpy(), -1, 1) * 32767).astype("<i2"),
        )
    for row in result.model_results:
        with torch.no_grad():
            expected = predictor.engine.detectors[row.model_id].predict(
                fixed_window(processed)[None]
            )
        assert row.mode == "live" and row.latency_ms > 0
        assert row.score_logit == pytest.approx(expected.score_logit.item())
        assert row.spoof_probability == pytest.approx(expected.spoof_probability.item())
    partial = predictor.analyze(audio, "test.wav", ["rawnet2"], include_timeline=False)
    assert partial.verdict.primary_model_id == "rawnet2"
    assert partial.explainability.gradcam is None and partial.explainability.timeline is None


def test_consensus_retains_each_window_minimum_before_smoothing():
    class WindowDetector(BaseDetector):
        def __init__(self, model_id, probabilities):
            super().__init__()
            self.model_id = model_id
            self.register_buffer("probabilities", torch.tensor(probabilities))

        def forward(self, clips):
            probability = self.probabilities[(clips[:, 0] * 4).long()]
            return torch.stack([1 - probability, probability], dim=1).log()

    audio = torch.arange(4).repeat_interleave(16000).float() / 4
    lfcc = WindowDetector("lfcc_lcnn", [0.95, 0.9, 0.8, 0.1]).eval()
    rawnet = WindowDetector("rawnet2", [0.1, 0.8, 0.95, 0.95]).eval()
    timeline = spoof_timeline(lfcc, audio, window_sec=1, hop_sec=1, corroborate_with=rawnet)
    assert timeline.model_id == "lfcc_rawnet2_consensus"
    assert [seg.spoof_probability for seg in timeline.segments] == pytest.approx(
        [0.1, 0.8, 0.8, 0.1]
    )
    assert [(hit.start_sec, hit.end_sec) for hit in timeline.flagged_intervals] == [(1, 3)]


def test_missing_and_corrupt_artifacts_fail_before_loading(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="mfcc_lcnn"):
        live_engine.LiveEngine(weights_dir=tmp_path, device="cpu")
    path = tmp_path / "mfcc_lcnn" / "best.pth"
    path.parent.mkdir()
    path.write_bytes(b"corrupt checkpoint")
    monkeypatch.setattr(
        live_engine, "load_detector", lambda *a, **kw: pytest.fail("unverified load")
    )
    with pytest.raises(ValueError, match="SHA-256"):
        live_engine.LiveEngine(weights_dir=tmp_path, device="cpu")


def test_auto_selects_a_device_supported_by_both_runtimes(monkeypatch):
    import onnxruntime

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert live_engine._resolve_device("auto", "onnx") == "cpu"
    assert live_engine._resolve_device("auto", "torch") == "cuda"
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        live_engine._resolve_device("cuda", "onnx")
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    assert live_engine._resolve_device("auto", "onnx") == "cuda"


def test_mapped_loader_accepts_legacy_checkpoints(weights, tmp_path):
    source, state = live_engine.load_detector(weights / "lfcc_lcnn" / "best.pth")
    path = tmp_path / "legacy.pth"
    torch.save(state, path, _use_new_zipfile_serialization=False)
    model, _ = live_engine.load_detector(path, mmap=True)
    clip = torch.zeros(1, 64000)
    with torch.inference_mode():
        torch.testing.assert_close(model(clip), source(clip))


def test_onnx_scores_and_timeline_use_exported_graph(weights, tmp_path, monkeypatch):
    import onnx
    from onnx import TensorProto, helper

    entries = json.loads((weights / "manifest.json").read_text())["models"]
    for key in ("mfcc_lcnn", "lfcc_lcnn", "rawnet2"):
        logits = [1, -1] if key == "rawnet2" else [-1, 1]
        tensor = helper.make_tensor("value", TensorProto.FLOAT, [1, 2], logits)
        graph = helper.make_graph(
            [helper.make_node("Constant", [], ["logits"], value=tensor)],
            "test-graph",
            [helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, 64000])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])],
        )
        path = weights / key / "model.onnx"
        proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.save(proto, path)
        entries[key]["onnx_sha256"] = file_sha256(path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": entries}))
    monkeypatch.setattr(live_engine, "WEIGHTS_MANIFEST", manifest)
    engine = live_engine.LiveEngine(weights_dir=weights, runtime="onnx", device="cpu")
    audio = np.zeros(48000, np.float32)
    predictor = Predictor("live", live_factory=lambda: engine)
    result = predictor.analyze(audio, "test.wav", ["lfcc_lcnn"])
    expected = torch.tensor([-1.0, 1.0]).softmax(0)[1].item()
    assert result.model_results[0].score_logit == -2
    assert result.verdict.spoof_probability == pytest.approx(expected)
    assert result.explainability.gradcam.model_id == "lfcc_lcnn"
    assert len(result.explainability.timeline.segments) == 3
    assert all(
        seg.spoof_probability == pytest.approx(expected)
        for seg in result.explainability.timeline.segments
    )
    result = predictor.analyze(audio, "test.wav", ["rawnet2", "lfcc_lcnn"], include_gradcam=False)
    consensus = result.explainability.timeline
    assert consensus.model_id == "lfcc_rawnet2_consensus"
    assert not consensus.flagged_intervals
    assert all(seg.spoof_probability == pytest.approx(1 - expected) for seg in consensus.segments)

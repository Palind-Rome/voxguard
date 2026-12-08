"""Exercise the demo's HTTP contract with synthetic audio and no model weights."""

import base64
import io
import json
import math
import struct
import sys
import wave
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.audio import decode_audio
from backend.main import create_app
from voxguard.data.audio import load_audio
from voxguard.inference.predictor import Predictor

MODEL_IDS = {"mfcc_lcnn", "lfcc_lcnn", "rawnet2", "xlsr_aasist"}
PNG_HEADER = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(mode="mock")) as session:
        yield session


@pytest.fixture(scope="module")
def tone():
    """A quarter-second stereo tone sampled at 8 kHz, distinct from the API output format."""
    pcm = bytearray()
    for index in range(2_000):
        sample = round(12_000 * math.sin(2 * math.pi * 440 * index / 8_000))
        pcm.extend(struct.pack("<hh", sample, sample))
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((2, 2, 8_000, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    return stream.getvalue()


def analyze_upload(client, audio, *, name="tone.wav", mime="audio/wav", **fields):
    return client.post("/api/analyze", files={"file": (name, audio, mime)}, data=fields)


def decode_uri(uri, media_type):
    prefix, encoded = uri.split(",", 1)
    assert prefix == f"data:{media_type};base64"
    return base64.b64decode(encoded, validate=True)


def check_probabilities(result):
    assert 0 <= result["spoof_probability"] <= 1
    assert 0 <= result["bonafide_probability"] <= 1
    assert result["spoof_probability"] + result["bonafide_probability"] == pytest.approx(1)
    assert result["label"] in {"spoof", "bonafide"}


def test_health_and_model_catalog(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["mode"] == "mock"
    assert health.json()["device"]

    response = client.get("/api/models")
    assert response.status_code == 200
    catalog = response.json()
    assert catalog["mode"] == "mock"
    assert {row["model_id"] for row in catalog["models"]} == MODEL_IDS
    for row in catalog["models"]:
        assert row["display_name"]
        assert row["checkpoint_loaded"] is False
        assert row["supports_gradcam"] is (row["model_id"] in {"mfcc_lcnn", "lfcc_lcnn"})


def test_requested_live_mode_fails_at_startup_without_an_engine(monkeypatch):
    monkeypatch.setenv("VOXGUARD_MODE", "live")
    monkeypatch.setitem(sys.modules, "voxguard.inference.live_engine", None)
    with pytest.raises(RuntimeError, match=r"(?i)live"):
        create_app()


def test_default_analysis_is_deterministic_and_returns_playable_audio(client, tone):
    response = analyze_upload(client, tone)
    assert response.status_code == 200, response.text
    assert float(response.headers["X-Processing-Time-Ms"]) >= 0
    result = response.json()
    assert analyze_upload(client, tone).json() == result
    meta = result["audio_meta"]
    assert meta["filename"] == "tone.wav"
    assert meta["sample_rate"] == 16_000
    assert meta["duration_sec"] == pytest.approx(0.25, abs=0.001)
    assert meta["distortion_applied"] == "none"
    with wave.open(io.BytesIO(decode_uri(meta["processed_audio_base64"], "audio/wav"))) as audio:
        assert audio.getnchannels() == 1
        assert audio.getframerate() == 16_000
        assert audio.getnframes() == pytest.approx(4_000, abs=2)
        assert any(audio.readframes(audio.getnframes()))

    rows = {row["model_id"]: row for row in result["model_results"]}
    assert len(result["model_results"]) == len(MODEL_IDS)
    assert rows.keys() == MODEL_IDS
    for row in rows.values():
        assert row["mode"] == "mock"
        assert row["display_name"]
        assert row["latency_ms"] >= 0
        assert math.isfinite(row["score_logit"])
        check_probabilities(row)
    verdict = result["verdict"]
    check_probabilities(verdict)
    assert 0 <= verdict["threshold"] <= 1
    assert verdict["risk_level"]
    primary = rows[verdict["primary_model_id"]]
    assert primary["spoof_probability"] == verdict["spoof_probability"]
    assert primary["label"] == verdict["label"]

    gradcam = result["explainability"]["gradcam"]
    assert gradcam["model_id"] in {"lfcc_lcnn", "mfcc_lcnn"}
    for field in ("lfcc_gradcam_base64", "mfcc_spectrogram_base64", "lfcc_spectrogram_base64"):
        assert decode_uri(gradcam[field], "image/png").startswith(PNG_HEADER)
    low, high = gradcam["peak_freq_band_hz"]
    assert 0 <= low < high <= 8_000
    assert 0 <= gradcam["low_freq_energy_ratio"] <= 1
    assert 0 <= gradcam["high_freq_energy_ratio"] <= 1
    assert gradcam["summary"]
    timeline = result["explainability"]["timeline"]
    assert timeline["model_id"] in MODEL_IDS
    assert 0 < timeline["hop_sec"] <= timeline["window_sec"]
    assert timeline["segments"]
    for field, key in (("segments", "spoof_probability"), ("flagged_intervals", "peak_spoof_probability")):
        for interval in timeline[field]:
            assert 0 <= interval["start_sec"] < interval["end_sec"] <= meta["duration_sec"]
            assert 0 <= interval[key] <= 1


def test_presets_are_playable_and_analyzable(client):
    catalog = client.get("/api/samples")
    assert catalog.status_code == 200
    samples = catalog.json()["samples"]
    assert samples
    for sample in samples:
        assert sample["title"]
        audio = client.get(sample["audio_url"])
        assert audio.status_code == 200
        assert audio.headers["content-type"].startswith("audio/")
        assert audio.content
        result = client.post(
            "/api/analyze",
            data={
                "sample_id": sample["id"],
                "models": "rawnet2",
                "include_gradcam": "false",
                "include_timeline": "false",
            },
        )
        assert result.status_code == 200, result.text
        body = result.json()
        assert [row["model_id"] for row in body["model_results"]] == ["rawnet2"]
        assert body["verdict"]["primary_model_id"] == "rawnet2"
        assert body["explainability"].get("gradcam") is None
        assert body["explainability"].get("timeline") is None


@pytest.mark.parametrize("model", ["mfcc_lcnn", "rawnet2"])
def test_explanations_follow_selected_model_capabilities(client, tone, model):
    response = analyze_upload(client, tone, models=model, include_timeline="false")
    assert response.status_code == 200, response.text
    result = response.json()
    assert [row["model_id"] for row in result["model_results"]] == [model]
    explanation = result["explainability"]
    if model == "mfcc_lcnn":
        assert explanation["gradcam"]["model_id"] == model
    else:
        assert explanation["gradcam"] is None
    assert explanation["timeline"] is None


def test_uploaded_stereo_matches_training_preprocessing(tmp_path):
    path = tmp_path / "stereo.wav"
    time = np.arange(2_205) / 44_100
    left = 12_000 * np.sin(2 * np.pi * 500 * time)
    right = 8_000 * np.sin(2 * np.pi * 5_000 * time)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, 44_100, 0, "NONE", "not compressed"))
        audio.writeframes(np.column_stack((left, right)).astype("<i2").tobytes())
    expected, _ = load_audio(path)
    uploaded = decode_audio(path.read_bytes(), path.name)
    np.testing.assert_allclose(uploaded, expected.numpy(), atol=1e-6)


def test_nonempty_short_clip_survives_resampling(client):
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, 8_000, 0, "NONE", "not compressed"))
        audio.writeframes(struct.pack("<8h", *range(8)))
    response = analyze_upload(client, data.getvalue())
    assert response.status_code == 200, response.text
    assert response.json()["audio_meta"]["duration_sec"] == pytest.approx(0.001)


@pytest.mark.parametrize("distortion", ["noise_10db", "noise_20db", "telephony_8k", "mp3_64k"])
def test_distortion_returns_transformed_audio(client, tone, distortion):
    fields = {"include_gradcam": "false", "include_timeline": "false"}
    clean = analyze_upload(client, tone, **fields).json()["audio_meta"]
    response = analyze_upload(client, tone, distortion=distortion, **fields)
    assert response.status_code == 200, response.text
    meta = response.json()["audio_meta"]
    assert meta["distortion_applied"] == distortion
    assert meta["processed_audio_base64"] != clean["processed_audio_base64"]
    with wave.open(io.BytesIO(decode_uri(meta["processed_audio_base64"], "audio/wav"))) as audio:
        assert audio.getframerate() == 16_000
        assert audio.getnframes() > 0


@pytest.mark.parametrize(
    ("container", "codec", "mime"),
    [
        ("flac", "flac", "audio/flac"),
        ("mp3", "libmp3lame", "audio/mpeg"),
        ("ogg", "libopus", "audio/ogg"),
        ("webm", "libopus", "audio/webm"),
    ],
)
def test_documented_upload_formats(client, tone, container, codec, mime):
    """Encode real files, so accepting a filename alone cannot satisfy the test."""
    stream = io.BytesIO()
    with av.open(io.BytesIO(tone)) as src, av.open(stream, mode="w", format=container) as dest:
        track = dest.add_stream(codec, rate=48_000)
        track.layout = "mono"
        for frame in src.decode(audio=0):
            for packet in track.encode(frame):
                dest.mux(packet)
        for packet in track.encode(None):
            dest.mux(packet)
    response = analyze_upload(client, stream.getvalue(), name=f"clip.{container}", mime=mime)
    assert response.status_code == 200, response.text
    meta = response.json()["audio_meta"]
    assert meta["sample_rate"] == 16_000
    assert meta["duration_sec"] == pytest.approx(0.25, abs=0.05)


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"models": "unknown_model"}, 422),
        ({"distortion": "unknown_transform"}, 422),
        ({"distortion": "noise_20db", "snr_db": "4.9"}, 422),
        ({"distortion": "noise_10db", "snr_db": "30.1"}, 422),
        ({"distortion": "none", "snr_db": "15"}, 422),
        ({"distortion": "telephony_8k", "snr_db": "15"}, 422),
        ({"distortion": "mp3_64k", "snr_db": "15"}, 422),
    ],
)
def test_invalid_analysis_options(client, tone, fields, expected):
    response = analyze_upload(client, tone, **fields)
    assert response.status_code == expected
    assert response.json()["detail"]


def test_invalid_audio_and_unknown_samples(client):
    assert client.post("/api/analyze").status_code == 422
    assert analyze_upload(client, b"").status_code == 422
    assert analyze_upload(client, b"invalid audio").status_code == 422
    assert analyze_upload(client, b"text", name="notes.txt", mime="text/plain").status_code == 415
    assert client.get("/api/samples/no-such-preset/audio").status_code == 404
    assert client.post("/api/analyze", data={"sample_id": "no-such-preset"}).status_code == 404


def test_noise_slider_and_cors(client, tone):
    fields = {"distortion": "noise_20db", "include_gradcam": "false", "include_timeline": "false"}
    soft = analyze_upload(client, tone, snr_db="20", **fields)
    loud = analyze_upload(client, tone, snr_db="10", **fields)
    assert soft.status_code == loud.status_code == 200
    assert soft.json()["audio_meta"]["processed_audio_base64"] != loud.json()["audio_meta"]["processed_audio_base64"]
    origin = "http://localhost:5173"
    response = client.get("/api/health", headers={"Origin": origin})
    assert response.headers["access-control-allow-origin"] == origin
    assert "x-processing-time-ms" in response.headers["access-control-expose-headers"].lower()


def test_mock_benchmarks_and_figure_links(client):
    response = client.get("/api/benchmarks")
    assert response.status_code == 200
    benchmarks = response.json()
    assert benchmarks["mode"] == "mock"
    assert benchmarks["datasets"] and benchmarks["distortions"]
    for field in ("in_domain_table", "cross_corpus_table", "robustness_table"):
        assert isinstance(benchmarks[field], list)
    for row in benchmarks["in_domain_table"]:
        assert row["model_id"] in MODEL_IDS
        assert 0 <= row["eer_pct"] <= 100
        assert 0 <= row["auc_roc"] <= 1
        assert row["min_tdcf"] >= 0
        assert row["latency_ms"] >= 0
    for key in ("det_curve", "roc_curve", "robustness_bars"):
        figure = client.get(benchmarks["figures"][key])
        assert figure.status_code == 200
        assert figure.headers["content-type"].startswith("image/png")
        assert figure.content.startswith(PNG_HEADER)
    assert client.get("/api/benchmarks/figures/no-such-figure.png").status_code == 404


def test_dashboard_accepts_partial_published_figures(client, tmp_path):
    fixture = client.get("/api/benchmarks").json()
    fixture["mode"] = "live"
    fixture["robustness_table"][0]["dataset"] = "in_the_wild"
    fixture["robustness_table"][0]["min_tdcf"] = None
    fixture["figures"] = {"cross_corpus": "/api/benchmarks/figures/cross_corpus_eer.png"}
    (tmp_path / "benchmark_summary.json").write_text(json.dumps(fixture), encoding="utf8")
    figures = tmp_path / "figures"
    figures.mkdir()
    (figures / "cross_corpus_eer.png").write_bytes(PNG_HEADER)
    reader = Predictor("live", live_factory=lambda: SimpleNamespace(device="cpu"), benchmark_dir=tmp_path)
    result = reader.benchmarks()
    assert result.figures.roc_curve is None
    assert result.robustness_table[0].dataset == "in_the_wild"
    assert result.robustness_table[0].min_tdcf is None
    assert reader.figure("cross_corpus_eer.png") == PNG_HEADER
    with pytest.raises(FileNotFoundError):
        reader.figure("unlisted.png")

"""Azure requests are intercepted; sample construction uses temporary test waveforms."""

import csv
import io
import json
import urllib.request

import numpy as np
import pytest
import soundfile as sf
import torch

from experiments.datasets.generate_modern_tts import (
    azure_synthesize,
    generate,
    make_plan,
    write_manifest,
)
from experiments.datasets.prepare_modern_evaluation import prepare
from experiments.evaluate import file_sha256, manifest_dataset
from samples.build_samples import build_samples, splice


def test_azure_request_format_and_resume(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(16000), 16000, format="WAV", subtype="PCM_16")
    captured = []

    def request(req, **kwargs):
        captured.append(req)
        return io.BytesIO(buffer.getvalue())

    monkeypatch.setattr(urllib.request, "urlopen", request)
    monkeypatch.setenv("AZURE_SPEECH_KEY", "unit-test-placeholder")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    manifest = tmp_path / "trials.csv"
    assert len(make_plan(manifest)) == 60
    assert generate(manifest, tmp_path / "audio", dry_run=True)["pending_trials"] == 60
    assert not captured
    generate(manifest, tmp_path / "audio", limit=1)
    assert captured[0].get_header("X-microsoft-outputformat") == "riff-16khz-16bit-mono-pcm"
    assert generate(manifest, tmp_path / "audio", dry_run=True)["pending_trials"] == 59
    assert not (tmp_path / "trials.csv").read_text().count("unit-test-placeholder")
    with manifest.open(newline="") as stream:
        assert next(csv.DictReader(stream))["region"] == "eastus"
    azure_synthesize("A & B < C", "en-US-JennyNeural", key="test", region="eastus")
    assert b"A &amp; B &lt; C" in captured[-1].data
    with pytest.raises(ValueError, match="Set AZURE"):
        azure_synthesize("hello", "voice", key=None, region=None)


def test_splice_ground_truth_and_pack(tmp_path):
    real = torch.ones(8*16000)*.1
    fake = torch.ones(16000)*-.1
    output, interval = splice(real, fake, 2., 3.)
    assert interval == {"start_sec": 2., "end_sec": 3.}
    torch.testing.assert_close(output[:32000], real[:32000])
    torch.testing.assert_close(output[48000:], real[48000:])
    assert output[40000] == fake[8000]
    real_path, fake_path = tmp_path / "real.wav", tmp_path / "fake.wav"
    sf.write(real_path, real.numpy(), 16000)
    sf.write(fake_path, fake.numpy(), 16000)
    entries = [{"id": f"test_{i}", "source": str(real_path),
                "label": "bonafide" if i < 2 else "spoof", "description": "Temporary test fixture."}
               for i in range(8)]
    for entry in entries[2:4]:
        entry.update(operation="splice", replacement_source=str(fake_path), start_sec=2., end_sec=3.)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"samples": entries}))
    manifest = build_samples(spec, tmp_path / "pack")
    assert len(manifest) == 8
    assert manifest[2]["ground_truth_spoof_intervals"] == [interval]
    assert manifest[2]["listening_review"] == "pending"
    assert sf.info(tmp_path / "pack/test_2.wav").samplerate == 16000
    with pytest.raises(ValueError, match="Measure"):
        splice(real, fake, None, None)


def test_modern_evaluation_has_both_classes_and_verified_sources(tmp_path):
    fake = tmp_path / "fake.wav"
    human = tmp_path / "human.wav"
    sf.write(fake, np.zeros(16000), 16000)
    sf.write(human, np.ones(16000)*.1, 16000)
    tts_manifest = tmp_path / "tts.csv"
    rows = [{"file": "fake.wav", "label": "spoof", "generator": "azure_tts", "voice": "test",
             "text": "Temporary test fixture.", "status": "ready", "sha256": file_sha256(fake),
             "source": "Unit test", "created_utc": ""}]
    write_manifest(tts_manifest, rows)
    human_manifest = tmp_path / "human.csv"
    human_manifest.write_text("file,label,speaker\nhuman.wav,bonafide,held_out_test_speaker\n")
    result = prepare(tts_manifest, tmp_path, human_manifest, tmp_path, tmp_path / "evaluation")
    assert {row["label"] for row in result} == {"bonafide", "spoof"}
    dataset = manifest_dataset(tmp_path / "evaluation", tmp_path / "evaluation/manifest.csv")
    assert len(dataset) == 2
    rows[0]["status"] = "pending"
    write_manifest(tts_manifest, rows)
    with pytest.raises(ValueError, match="every planned"):
        prepare(tts_manifest, tmp_path, human_manifest, tmp_path, tmp_path / "pending")

"""Weight downloads use real bytes and reject corrupt or unpublished artifacts."""

import hashlib
import io
import json
import urllib.request

import pytest

from training.download_weights import download_weights


def test_verified_download_and_cache(tmp_path, monkeypatch):
    content = b"temporary test checkpoint bytes"
    checksum = hashlib.sha256(content).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {"lfcc_lcnn": {
        "url": "https://example.test/weights.pth", "sha256": checksum}}}))
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(content))
    paths = download_weights(manifest, tmp_path / "weights", ["lfcc_lcnn"])
    assert paths[0].read_bytes() == content
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("Cache redownloaded"))
    assert download_weights(manifest, tmp_path / "weights", ["lfcc_lcnn"]) == paths


def test_corrupt_and_unpublished_downloads(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {"lfcc_lcnn": {
        "url": "https://example.test/weights.pth", "sha256": "0"*64}}}))
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="checksum"):
        download_weights(manifest, tmp_path / "weights", ["lfcc_lcnn"])
    assert not list((tmp_path / "weights").rglob("*.download"))
    manifest.write_text('{"models": {"lfcc_lcnn": {"url": null, "sha256": null}}}')
    with pytest.raises(ValueError, match="Publish"):
        download_weights(manifest, tmp_path / "weights", ["lfcc_lcnn"])


def test_optional_verified_onnx_graph(tmp_path, monkeypatch):
    checkpoint, graph = b"checkpoint bytes", b"onnx bytes"
    base = "https://example.test/"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {"rawnet2": {
        "url": base + "best.pth", "sha256": hashlib.sha256(checkpoint).hexdigest(),
        "onnx_url": base + "model.onnx", "onnx_sha256": hashlib.sha256(graph).hexdigest(),
    }}}))
    artifacts = {base + "best.pth": checkpoint, base + "model.onnx": graph}
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, **kw: io.BytesIO(artifacts[url]))
    paths = download_weights(manifest, tmp_path / "models", ["rawnet2"], include_onnx=True)
    assert [(path.name, path.read_bytes()) for path in paths] == [
        ("best.pth", checkpoint), ("model.onnx", graph),
    ]

"""Check the single-port demo entry point, bundled frontend and curated sample metadata."""

import hashlib
import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import main
from scripts import run_demo

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_frontend_and_api_share_one_origin(monkeypatch):
    # A fresh Python-only checkout has no local Vite build.
    monkeypatch.setattr(main, "WEB_DIST", ROOT / "missing-dist")
    with TestClient(main.create_app("mock")) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert 'id="root"' in page.text
        assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
        assert any(asset.endswith(".js") for asset in assets)
        assert any(asset.endswith(".css") for asset in assets)
        for asset in assets:
            response = client.get(asset)
            assert response.status_code == 200
            assert response.content
        assert client.get("/api/health").json()["mode"] == "mock"
        assert client.get("/api/missing").status_code == 404
        assert client.get("/api/analyze").status_code == 405


def test_local_frontend_selection(tmp_path, monkeypatch):
    built = tmp_path / "dist"
    shipped = tmp_path / "static"
    for directory in (built, shipped):
        (directory / "assets").mkdir(parents=True)
        (directory / "index.html").write_text(directory.name, encoding="utf-8")
    monkeypatch.setattr(main, "WEB_DIST", built)
    monkeypatch.setattr(main, "BUNDLED_FRONTEND", shipped)
    assert main.frontend_directory() == built
    (built / "index.html").unlink()
    assert main.frontend_directory() == shipped


def test_curated_presets_match_manifest_and_audio():
    manifest = json.loads((ROOT / "samples/manifest.json").read_text(encoding="utf-8"))["samples"]
    with TestClient(main.create_app("mock")) as client:
        catalog = {s["id"]: s for s in client.get("/api/samples").json()["samples"]}
        for row in manifest:
            sample = catalog[row["id"]]
            assert sample["description"] == row["description"]
            assert sample["duration_sec"] == row["duration_sec"]
            assert sample["ground_truth_intervals"] == row["ground_truth_spoof_intervals"]
            audio = client.get(sample["audio_url"])
            assert audio.status_code == 200
            assert hashlib.sha256(audio.content).hexdigest() == row["sha256"]


@pytest.mark.parametrize(
    ("env_mode", "flags", "mode", "port"),
    [(None, [], "live", 8000), ("mock", [], "mock", 8000),
     ("live", ["--mode", "mock", "--port", "8134"], "mock", 8134)],
)
def test_launcher_mode_and_port(monkeypatch, env_mode, flags, mode, port):
    monkeypatch.delenv("VOXGUARD_MODE", raising=False)
    if env_mode is not None:
        monkeypatch.setenv("VOXGUARD_MODE", env_mode)
    calls = []

    def record(app, **options):
        calls.append((app, os.environ["VOXGUARD_MODE"], options))

    monkeypatch.setattr(run_demo.uvicorn, "run", record)
    run_demo.main(flags)
    assert calls == [
        ("backend.main:app", mode, {"app_dir": str(ROOT), "host": "127.0.0.1", "port": port})
    ]


@pytest.mark.parametrize("port", ["0", "65536", "wrong"])
def test_launcher_rejects_invalid_port(port):
    with pytest.raises(SystemExit) as exc:
        run_demo.main(["--port", port])
    assert exc.value.code == 2

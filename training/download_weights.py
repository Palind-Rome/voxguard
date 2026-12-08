"""Download published detectors from a manifest with mandatory SHA-256 verification."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.evaluate import file_sha256
from voxguard.models.registry import MODEL_IDS


def _download(url, checksum, destination):
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError(f"Publish an HTTPS trained-weight URL for {destination}.")
    if not isinstance(checksum, str) or len(checksum) != 64 or any(
        c not in "0123456789abcdef" for c in checksum
    ):
        raise ValueError(f"Publish a lowercase SHA-256 for {destination}.")
    if destination.is_file() and file_sha256(destination) == checksum:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=destination.parent, suffix=".download", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                stream.write(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(f"Weight checksum mismatch for {destination}.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def download_weights(manifest, output_dir, models=MODEL_IDS, *, include_onnx=False):
    entries = json.loads(Path(manifest).read_text(encoding="utf-8"))["models"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for model_id in models:
        if model_id not in MODEL_IDS or model_id not in entries:
            raise ValueError(f"Missing published weight entry for {model_id}.")
        entry = entries[model_id]
        directory = output / model_id
        results.append(_download(entry.get("url"), entry.get("sha256"), directory / "best.pth"))
        if include_onnx and model_id != "xlsr_aasist":
            results.append(_download(entry.get("onnx_url"), entry.get("onnx_sha256"),
                                     directory / "model.onnx"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Published JSON mapping model IDs to URL/SHA-256.")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--models", nargs="+", choices=MODEL_IDS, default=MODEL_IDS)
    parser.add_argument("--include-onnx", action="store_true", help="Also fetch baseline ONNX graphs.")
    args = parser.parse_args()
    for path in download_weights(args.manifest, args.output_dir, args.models, include_onnx=args.include_onnx):
        print(f"Verified checkpoint: {path}")


if __name__ == "__main__":
    main()

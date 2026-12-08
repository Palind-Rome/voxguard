"""Download published detectors from a manifest with mandatory SHA-256 verification."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from voxguard.models.registry import MODEL_IDS


def download_weights(manifest, output_dir, models=MODEL_IDS):
    entries = json.loads(Path(manifest).read_text(encoding="utf-8"))["models"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for model_id in models:
        if model_id not in MODEL_IDS or model_id not in entries:
            raise ValueError(f"Missing published weight entry for {model_id}.")
        entry = entries[model_id]
        url, checksum = entry.get("url"), entry.get("sha256")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ValueError(f"Publish an HTTPS trained-weight URL for {model_id} before downloading.")
        if not isinstance(checksum, str) or len(checksum) != 64 or any(
            c not in "0123456789abcdef" for c in checksum):
            raise ValueError(f"Publish a lowercase SHA-256 for {model_id}.")
        destination = output / model_id / "best.pth"
        destination.parent.mkdir(parents=True, exist_ok=True)
        from experiments.evaluate import file_sha256

        if destination.is_file() and file_sha256(destination) == checksum:
            results.append(destination)
            continue
        temporary = destination.with_suffix(".download")
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024*1024):
                    digest.update(chunk)
                    stream.write(chunk)
            if digest.hexdigest() != checksum:
                raise ValueError(f"Weight checksum mismatch for {model_id}.")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        results.append(destination)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Published JSON mapping model IDs to URL/SHA-256.")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--models", nargs="+", choices=MODEL_IDS, default=MODEL_IDS)
    args = parser.parse_args()
    for path in download_weights(args.manifest, args.output_dir, args.models):
        print(f"Verified checkpoint: {path}")


if __name__ == "__main__":
    main()

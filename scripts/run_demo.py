"""Serve the VoxGuard Studio and analysis API on one local port."""

import argparse
import os
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("live", "mock"), default=os.getenv("VOXGUARD_MODE", "live"),
        help="Detector mode (default: VOXGUARD_MODE, or live when unset).",
    )
    parser.add_argument("--port", type=int, default=8000, help="Local HTTP port (default: 8000).")
    args = parser.parse_args(argv)
    if args.mode not in ("live", "mock"):
        parser.error("VOXGUARD_MODE must be live or mock.")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    # The ASGI app constructs and validates the selected engine once, when Uvicorn imports it.
    os.environ["VOXGUARD_MODE"] = args.mode
    uvicorn.run("backend.main:app", app_dir=str(ROOT), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

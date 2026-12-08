#!/usr/bin/env bash
# Build the English-only Canvas archive from the Git working tree.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${PYTHON:-}" ]]; then
    exec "$PYTHON" scripts/package_submission.py "$@"
elif command -v python >/dev/null 2>&1; then
    exec python scripts/package_submission.py "$@"
else
    exec python3 scripts/package_submission.py "$@"
fi

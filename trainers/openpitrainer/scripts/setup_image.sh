#!/usr/bin/env bash
# Run with the Python interpreter of the existing OpenPI training image.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
"$PYTHON" -m pip install --no-deps -e vendor/openpi -e vendor/openpi/packages/openpi-client
"$PYTHON" scripts/check_environment.py

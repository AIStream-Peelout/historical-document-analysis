#!/usr/bin/env bash
# Run from the ROCm venv, or set PYTHON_BIN to its interpreter.
set -euo pipefail
exec "${PYTHON_BIN:-python}" "$(dirname -- "${BASH_SOURCE[0]}")/launch_arm5a.py"

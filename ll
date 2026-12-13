#!/usr/bin/env bash
# Run a command in the project environment, isolated from ROS 2.
# Sourcing /opt/ros/*/setup.bash exports a PYTHONPATH with Python 3.12 packages
# that leak into this project's Python 3.11 environment (not needed without ROS).
# Usage: ./ll pytest -q   |   ./ll python scripts/check_gpu.py
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec env -u PYTHONPATH uv run "$@"

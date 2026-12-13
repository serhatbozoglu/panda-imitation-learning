"""Repository locations."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DATASET_DIR = REPO_ROOT / "datasets"
RESULTS_DIR = REPO_ROOT / "results"

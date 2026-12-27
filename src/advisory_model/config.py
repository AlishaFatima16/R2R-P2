"""Model-stage settings from config/model.toml; paths resolved from the repository root."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PANEL_DIR = ROOT / "outputs" / "panel"
MODEL_DIR = ROOT / "outputs" / "models"
EVAL_DIR = ROOT / "outputs" / "evaluation"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "model.toml"
    with open(path, "rb") as fh:
        return tomllib.load(fh)

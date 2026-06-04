"""Persist and load dataset/preprocessing settings alongside model checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

TRAINING_CONFIG_NAME = "preprocessing_config.json"


def build_training_config(args) -> Dict[str, Any]:
    """Collect preprocessing settings from ``train.py`` CLI args."""
    return {
        "target_size": args.target_size,
        "lower_percentile": args.lower_percentile,
        "upper_percentile": args.upper_percentile,
        "clip_min": args.clip_min,
        "clip_max": args.clip_max,
        "ignore_zero": args.ignore_zero,
        "ignore_index": args.ignore_index,
    }


def save_training_config(model_dir: Path, config: Dict[str, Any]) -> Path:
    path = Path(model_dir) / TRAINING_CONFIG_NAME
    path.write_text(json.dumps(config, indent=2))
    return path


def load_training_config(model_dir: Path) -> Optional[Dict[str, Any]]:
    path = Path(model_dir) / TRAINING_CONFIG_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text())

"""Shared helpers: config loading and seeding."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # On Kaggle/Colab the dataset lives elsewhere (e.g. /kaggle/input/...).
    if os.environ.get("HER2VS_RAW_ROOT") and "paths" in cfg:
        cfg["paths"]["raw_root"] = os.environ["HER2VS_RAW_ROOT"]
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def deep_update(base: dict, override: dict | None) -> dict:
    """Recursively merge `override` into a copy of `base` (used for data_overrides)."""
    import copy

    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out

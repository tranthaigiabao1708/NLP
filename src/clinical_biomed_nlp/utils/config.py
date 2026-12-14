"""YAML configuration loading, deep merging, and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_project_config(
    base_path: str | Path = "configs/base.yaml",
    hardware_path: str | Path | None = None,
    experiment_path: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(base_path)
    if hardware_path:
        cfg = deep_merge(cfg, {"hardware": load_yaml(hardware_path)})
    if experiment_path:
        cfg = deep_merge(cfg, {"experiment": load_yaml(experiment_path)})
    return cfg

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dictionary with attribute-style nested access."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return value


def _to_config(value: Any) -> Any:
    if isinstance(value, Mapping):
        return Config({str(key): _to_config(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_config(item) for item in value]
    return value


def load_config(path: str | Path) -> Config:
    """Load a YAML config file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    cfg = _to_config(payload)
    cfg["_config_path"] = str(config_path)
    return cfg


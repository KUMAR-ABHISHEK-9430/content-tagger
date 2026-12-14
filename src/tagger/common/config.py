"""Settings from ``config/settings.yaml`` plus environment overrides.

Override any key with ``TAGGER__SECTION__KEY``, e.g. ``TAGGER__DATA__MIN_PLOT_WORDS=80``.
Point ``TAGGER_CONFIG`` at another file to swap the whole thing.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "config"
ENV_PREFIX = "TAGGER__"


def _apply_env(cfg: dict[str, Any], environ: dict[str, str]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    for key, raw in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = key[len(ENV_PREFIX) :].lower().split("__")
        node = out
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw) if raw else raw
    return out


def load_settings(path: str | Path | None = None, environ: dict[str, str] | None = None) -> dict:
    """Load settings as a nested dict."""
    path = Path(path or os.environ.get("TAGGER_CONFIG", CONFIG_DIR / "settings.yaml"))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return _apply_env(cfg, dict(os.environ) if environ is None else environ)


def resolve(path: str) -> Path:
    """Make a relative settings path absolute from the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_yaml(name: str) -> Any:
    """Read a YAML file from ``config/``."""
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)

"""Save and load per-film predictions so models can be compared on the same films."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tagger.common.config import resolve


def pred_dir(settings: dict) -> Path:
    """Where prediction files live."""
    return resolve(settings["paths"]["processed"]).parent / "predictions"


def save_predictions(
    settings: dict,
    name: str,
    split: str,
    film_ids: list[str],
    pred: np.ndarray,
    names: list[str],
    covered: list[str],
    proba: np.ndarray | None = None,
    meta: dict | None = None,
) -> Path:
    """Write ``<name>_<split>.parquet`` plus a small JSON with the tags the model covers."""
    out = pred_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(pred, bool)
    df = pd.DataFrame({"film_id": film_ids, "tags": [list(np.array(names)[r]) for r in pred]})
    if proba is not None:
        for j, n in enumerate(names):
            if n in covered:
                df[f"p__{n}"] = proba[:, j]
    path = out / f"{name}_{split}.parquet"
    df.to_parquet(path, index=False)
    info = {**(meta or {}), "model": name, "split": split, "covered": covered}
    path.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def load_predictions(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read a prediction file and its JSON."""
    return pd.read_parquet(path), json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

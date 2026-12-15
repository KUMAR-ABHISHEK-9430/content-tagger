"""Per-tag decision thresholds."""

from __future__ import annotations

import numpy as np

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def binary_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """F1 for one tag from boolean arrays."""
    tp = (y & pred).sum()
    denom = 2 * tp + (~y & pred).sum() + (y & ~pred).sum()
    return 2 * tp / denom if denom else 0.0


def tune_thresholds(
    proba: np.ndarray, Y: np.ndarray, mask: np.ndarray, names: list[str], trained: set[str]
) -> dict[str, float]:
    """F1-best threshold per tag on a validation set; 0.5 for untrained or unseen tags."""
    out = {}
    for j, name in enumerate(names):
        rows = mask[:, j].astype(bool) & ~np.isnan(proba[:, j])
        y, p = Y[rows, j].astype(bool), proba[rows, j]
        if name not in trained or y.sum() == 0:
            out[name] = 0.5
            continue
        f1 = [binary_f1(y, p >= t) for t in GRID]
        out[name] = float(GRID[int(np.argmax(f1))])
    return out

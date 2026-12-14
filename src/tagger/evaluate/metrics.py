"""Multi-label F1 scores."""

from __future__ import annotations

import numpy as np


def f1_scores(y_true: np.ndarray, y_pred: np.ndarray, names: list[str], mask=None) -> dict:
    """Micro, macro and per-tag F1.

    ``mask`` marks the cells where the true label is known. Macro F1 averages only tags
    with at least one known positive, so tags missing from a set don't count as zero.
    """
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    mask = np.ones_like(y_true) if mask is None else np.asarray(mask, bool)
    tp = ((y_true & y_pred) & mask).sum(0)
    fp = ((~y_true & y_pred) & mask).sum(0)
    fn = ((y_true & ~y_pred) & mask).sum(0)
    support = (y_true & mask).sum(0)

    with np.errstate(invalid="ignore", divide="ignore"):
        per_tag = np.where(tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    scored = support > 0
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    return {
        "micro_f1": float(2 * tp.sum() / denom) if denom else 0.0,
        "macro_f1": float(per_tag[scored].mean()) if scored.any() else 0.0,
        "n_tags_scored": int(scored.sum()),
        "per_tag": {
            n: {"f1": round(float(f), 4), "support": int(s)}
            for n, f, s in zip(names, per_tag, support, strict=True)
        },
    }

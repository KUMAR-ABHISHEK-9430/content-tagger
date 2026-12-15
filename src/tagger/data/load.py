"""Load a data split or a gold split as films, label matrix and mask."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from tagger.common.config import resolve
from tagger.common.tags import TagSet
from tagger.data.gold import count_drafts, gold_frame, load_labels
from tagger.data.labels import label_matrix

log = logging.getLogger(__name__)


def tag_matrix(tag_lists, names: list[str]) -> np.ndarray:
    """0/1 matrix from lists of tag names."""
    col = {n: i for i, n in enumerate(names)}
    Y = np.zeros((len(tag_lists), len(names)), dtype=np.int8)
    for r, ts in enumerate(tag_lists):
        Y[r, [col[t] for t in ts]] = 1
    return Y


def apply_teacher(
    df: pd.DataFrame, Y: np.ndarray, M: np.ndarray, tags: TagSet, teacher: dict[str, list[str]]
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay teacher labels on silver ones.

    For films the teacher labelled, theme/mood/advisory come from the teacher and become fully
    known. Genres keep their silver label where one exists, else take the teacher's.
    """
    Y, M = Y.copy(), M.copy()
    groups = np.array([tags.group_of(n) for n in tags.names])
    col = {n: i for i, n in enumerate(tags.names)}
    for r, fid in enumerate(df["film_id"]):
        if fid not in teacher:
            continue
        t = np.zeros(len(tags.names), dtype=Y.dtype)
        t[[col[x] for x in teacher[fid]]] = 1
        take = groups != "genre"
        if not M[r, groups == "genre"].any():
            take = np.ones_like(take)
        Y[r, take] = t[take]
        M[r, take] = 1
    return Y, M


def load_split(settings: dict, split: str, tags: TagSet) -> tuple[pd.DataFrame, np.ndarray, ...]:
    """Films, labels and mask. Gold labels are fully known, so their mask is all ones."""
    if split.startswith("gold"):
        gold_dir = resolve(settings["paths"]["gold"])
        cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
        labels = load_labels(gold_dir / "gold_labels.jsonl")
        df = gold_frame(cand[cand["split"] == split], labels).reset_index(drop=True)
        if df.empty:
            raise SystemExit(f"no hand labels yet for {split}; run scripts/label_gold.py")
        drafts = count_drafts({f: labels[f] for f in df["film_id"]})
        if drafts:
            log.warning("%d of %d %s labels are unreviewed drafts", drafts, len(df), split)
        df.attrs["n_draft_labels"] = drafts
        Y = tag_matrix(df["tags"], tags.names)
        return df, Y, np.ones_like(Y)
    df = pd.read_parquet(resolve(settings["paths"]["processed"]) / f"{split}.parquet")
    Y, mask = label_matrix(df, tags)
    return df, Y, mask

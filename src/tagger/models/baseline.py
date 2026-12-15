"""Baseline: sentence embeddings + one logistic regression per tag.

Run ``python -m tagger.models.baseline train``, then ``... score --split gold_dev``.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from tagger.common.config import load_settings, resolve
from tagger.common.tags import TagSet, load_tags
from tagger.data.gold import count_drafts, gold_frame, load_labels
from tagger.data.labels import label_matrix
from tagger.evaluate.metrics import f1_scores
from tagger.models.embed import Embedder, cached_encode

log = logging.getLogger(__name__)
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


@dataclass
class BaselineModel:
    """One binary classifier per tag plus a tuned threshold per tag."""

    tag_names: list[str]
    embedding_model: str
    C: float = 1.0
    models: dict[str, LogisticRegression] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)

    def fit(self, X: np.ndarray, Y: np.ndarray, mask: np.ndarray, min_pos: int = 5):
        """Train each tag on rows where its label is known; skip tags with too few positives."""
        for j, name in enumerate(self.tag_names):
            rows = mask[:, j].astype(bool)
            y = Y[rows, j]
            if y.sum() < min_pos or (y == 0).sum() < min_pos:
                log.info("skip %s: %d positives", name, int(y.sum()))
                continue
            clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
            self.models[name] = clf.fit(X[rows], y)
        return self

    @property
    def trained_tags(self) -> list[str]:
        """Tags that have a classifier."""
        return [n for n in self.tag_names if n in self.models]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability per tag; NaN for tags without a classifier."""
        out = np.full((len(X), len(self.tag_names)), np.nan, dtype=np.float32)
        for j, name in enumerate(self.tag_names):
            if name in self.models:
                out[:, j] = self.models[name].predict_proba(X)[:, 1]
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        """0/1 tags using the tuned thresholds."""
        proba = self.predict_proba(X)
        th = np.array([self.thresholds.get(n, 0.5) for n in self.tag_names])
        return np.nan_to_num(proba, nan=0.0) >= th

    def tune_thresholds(self, proba: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> None:
        """Pick the F1-best threshold per tag on a validation set (0.5 if no positives)."""
        for j, name in enumerate(self.tag_names):
            rows = mask[:, j].astype(bool) & ~np.isnan(proba[:, j])
            y, p = Y[rows, j].astype(bool), proba[rows, j]
            if name not in self.models or y.sum() == 0:
                self.thresholds[name] = 0.5
                continue
            f1 = [_f1(y, p >= t) for t in GRID]
            self.thresholds[name] = float(GRID[int(np.argmax(f1))])

    def save(self, path: Path) -> None:
        """Write the model with joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> BaselineModel:
        """Read a saved model."""
        return joblib.load(path)


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = (y & pred).sum()
    denom = 2 * tp + (~y & pred).sum() + (y & ~pred).sum()
    return 2 * tp / denom if denom else 0.0


def load_split(settings: dict, split: str, tags: TagSet) -> tuple[pd.DataFrame, np.ndarray, ...]:
    """Films, labels and mask for a data split or a gold split."""
    if split.startswith("gold"):
        gold_dir = resolve(settings["paths"]["gold"])
        cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
        labels = load_labels(gold_dir / "gold_labels.jsonl")
        df = gold_frame(cand[cand["split"] == split], labels).reset_index(drop=True)
        drafts = count_drafts({f: labels[f] for f in df["film_id"]})
        if drafts:
            log.warning("%d of %d %s labels are unreviewed drafts", drafts, len(df), split)
        df.attrs["n_draft_labels"] = drafts
        if df.empty:
            raise SystemExit(f"no hand labels yet for {split}; run scripts/label_gold.py")
        col = {n: i for i, n in enumerate(tags.names)}
        Y = np.zeros((len(df), len(col)), dtype=np.int8)
        for r, ts in enumerate(df["tags"]):
            Y[r, [col[t] for t in ts]] = 1
        return df, Y, np.ones_like(Y)
    df = pd.read_parquet(resolve(settings["paths"]["processed"]) / f"{split}.parquet")
    Y, mask = label_matrix(df, tags)
    return df, Y, mask


def _embedder(cfg: dict) -> Embedder:
    return Embedder(
        cfg["embedding_model"], cfg["batch_size"], cfg["max_seq_length"], cfg.get("device", "auto")
    )


def _embed(settings: dict, df: pd.DataFrame, embedder) -> np.ndarray:
    cache = resolve(settings["paths"]["processed"]) / "embeddings"
    return cached_encode(embedder, df["film_id"].tolist(), df["plot"].tolist(), cache)


def train(settings: dict, embedder=None) -> dict:
    """Train on ``train``, tune thresholds on ``val``, save the model and val scores."""
    cfg, tags = settings["baseline"], load_tags()
    embedder = embedder or _embedder(cfg)
    tr, Ytr, Mtr = load_split(settings, "train", tags)
    va, Yva, Mva = load_split(settings, "val", tags)
    Xtr, Xva = _embed(settings, tr, embedder), _embed(settings, va, embedder)

    model = BaselineModel(tags.names, cfg["embedding_model"], cfg["C"]).fit(Xtr, Ytr, Mtr)
    model.tune_thresholds(model.predict_proba(Xva), Yva, Mva)
    model.save(resolve(settings["paths"]["models"]) / "baseline" / "model.joblib")

    cols = [tags.names.index(n) for n in model.trained_tags]
    scores = f1_scores(Yva[:, cols], model.predict(Xva)[:, cols], model.trained_tags, Mva[:, cols])
    scores["thresholds"] = model.thresholds
    _write(settings, "baseline_val.json", scores)
    return scores


def score(settings: dict, split: str, embedder=None) -> dict:
    """Score the saved model on a split, only over the tags it was trained on."""
    cfg, tags = settings["baseline"], load_tags()
    model = BaselineModel.load(resolve(settings["paths"]["models"]) / "baseline" / "model.joblib")
    embedder = embedder or _embedder(cfg)
    df, Y, M = load_split(settings, split, tags)
    X = _embed(settings, df, embedder)
    cols = [tags.names.index(n) for n in model.trained_tags]
    scores = f1_scores(Y[:, cols], model.predict(X)[:, cols], model.trained_tags, M[:, cols])
    scores["n_films"] = len(df)
    scores["n_draft_labels"] = df.attrs.get("n_draft_labels", 0)
    scores["untrained_tags"] = [n for n in tags.names if n not in model.models]
    _write(settings, f"baseline_{split}.json", scores)
    return scores


def _write(settings: dict, name: str, obj: dict) -> None:
    out = resolve(settings["paths"]["reports"]) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Train or score the baseline.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    sp = sub.add_parser("score")
    sp.add_argument("--split", default="gold_dev", choices=["val", "gold_dev", "gold_test"])
    sp.add_argument("--final", action="store_true", help="needed to touch gold_test")
    args = p.parse_args(argv)
    if args.cmd == "score" and args.split == "gold_test" and not args.final:
        p.error("gold_test is only for final numbers; pass --final if you mean it")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    res = train(settings) if args.cmd == "train" else score(settings, args.split)
    keys = ("micro_f1", "macro_f1", "n_tags_scored", "n_draft_labels")
    print(json.dumps({k: res[k] for k in keys if k in res}, indent=2))


if __name__ == "__main__":
    main()

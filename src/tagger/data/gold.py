"""Sample the gold set and handle hand labels."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def sample_gold(
    df: pd.DataFrame,
    tag_cols: list[str],
    size: int = 300,
    min_per_tag: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Pick ``size`` films so each silver tag shows up at least ``min_per_tag`` times.

    Rarest tags are filled first, then the rest is random. Only films with known genre
    labels are eligible, and films with TMDB themes are preferred for theme coverage.
    """
    rng = np.random.default_rng(seed)
    pool = df[df["has_genre"]].copy()
    pool["_tags"] = [
        [t for ts in row for t in ts] for row in pool[tag_cols].itertuples(index=False)
    ]
    counts = Counter(t for tags in pool["_tags"] for t in tags)
    chosen: list[int] = []
    have: Counter[str] = Counter()

    for tag, _ in sorted(counts.items(), key=lambda kv: kv[1]):
        if have[tag] >= min_per_tag:
            continue
        cand = pool.index[pool["_tags"].map(lambda ts, t=tag: t in ts) & ~pool.index.isin(chosen)]
        take = rng.permutation(cand.to_numpy())[: min_per_tag - have[tag]]
        for i in take:
            chosen.append(i)
            have.update(pool.at[i, "_tags"])

    rest = rng.permutation(pool.index[~pool.index.isin(chosen)].to_numpy())
    chosen += list(rest[: max(0, size - len(chosen))])
    return pool.loc[chosen[:size]].drop(columns="_tags")


def split_gold(gold: pd.DataFrame, tag_cols: list[str], dev_size: int, seed: int = 42) -> pd.Series:
    """Split gold into ``gold_dev`` and ``gold_test`` so rare tags land in both."""
    rng = np.random.default_rng(seed)
    tags = [[t for ts in row for t in ts] for row in gold[tag_cols].itertuples(index=False)]
    freq = Counter(t for ts in tags for t in ts)
    rarity = [min((freq[t] for t in ts), default=10**9) for ts in tags]
    order = np.lexsort((rng.random(len(gold)), rarity))

    target = {"gold_dev": dev_size, "gold_test": len(gold) - dev_size}
    filled = Counter()
    per_split: dict[str, Counter] = {"gold_dev": Counter(), "gold_test": Counter()}
    out = pd.Series("", index=gold.index, name="split")
    for pos in order:
        open_splits = [s for s in target if filled[s] < target[s]]

        def need(s: str, ts=tags[pos]) -> float:
            # deficit on the film's rarest tag, as in iterative stratification
            if not ts:
                return 0.0
            t = min(ts, key=lambda x: freq[x])
            return target[s] / len(gold) * freq[t] - per_split[s][t]

        s = max(open_splits, key=lambda s: (need(s), target[s] - filled[s]))
        out.iloc[pos] = s
        filled[s] += 1
        per_split[s].update(tags[pos])
    return out


def parse_selection(text: str, n_options: int) -> list[int] | None:
    """Parse ``"1 4,7"`` into zero-based indices. Returns None if anything is invalid."""
    parts = text.replace(",", " ").split()
    try:
        idx = sorted({int(p) - 1 for p in parts})
    except ValueError:
        return None
    if any(i < 0 or i >= n_options for i in idx):
        return None
    return idx


def load_labels(path: Path) -> dict[str, dict]:
    """Read the labels JSONL. Later lines for the same film win."""
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["film_id"]] = rec
    return out


def append_label(
    path: Path, film_id: str, tags: list[str], labeller: str, reviewed: bool = True
) -> None:
    """Append one film's labels. ``reviewed=False`` marks a draft nobody has checked yet."""
    rec = {
        "film_id": film_id,
        "tags": sorted(tags),
        "labeller": labeller,
        "reviewed": reviewed,
        "labelled_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def gold_frame(candidates: pd.DataFrame, labels: dict[str, dict]) -> pd.DataFrame:
    """Labelled gold films with a ``tags`` column. Unlabelled films are left out."""
    df = candidates[candidates["film_id"].isin(labels)].copy()
    df["tags"] = df["film_id"].map(lambda f: labels[f]["tags"])
    return df


def count_drafts(labels: dict[str, dict]) -> int:
    """How many labels are still unreviewed drafts."""
    return sum(1 for r in labels.values() if not r.get("reviewed", True))

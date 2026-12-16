"""Cascade: a cheap first stage tags every film; uncertain films go to the LLM.

    python -m tagger.cascade sweep --first modernbert_teacher --llm llm_teacher_rag

A tag is uncertain when its probability falls inside the band ``[low, high]``; a film goes
to the LLM when it has at least ``min_uncertain`` such tags. Then either the LLM's answer
replaces the whole film (``film``) or only the uncertain tags (``tags``).
The sweep replays saved predictions for every setting, so no model runs again.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from tagger.common.config import load_settings, resolve
from tagger.common.tags import load_tags
from tagger.common.tracking import log_run
from tagger.data.load import load_split, tag_matrix
from tagger.evaluate.metrics import f1_scores
from tagger.evaluate.predictions import load_predictions, pred_dir

log = logging.getLogger(__name__)
LOWS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
HIGHS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
MIN_UNCERTAIN = [1, 2, 3, 5]
MODES = ["film", "tags"]


def uncertain(proba: np.ndarray, low: float, high: float) -> np.ndarray:
    """Cells with probability inside ``[low, high]``; NaN (uncovered) cells never are."""
    with np.errstate(invalid="ignore"):
        return (proba >= low) & (proba <= high)


def route(proba: np.ndarray, low: float, high: float, min_uncertain: int = 1) -> np.ndarray:
    """True for rows with at least ``min_uncertain`` uncertain tags."""
    return uncertain(proba, low, high).sum(axis=1) >= min_uncertain


def combine(
    first: np.ndarray, llm: np.ndarray, routed: np.ndarray, cells: np.ndarray | None = None
) -> np.ndarray:
    """LLM tags for routed rows (only ``cells`` of them if given), first stage elsewhere."""
    take = routed[:, None] if cells is None else routed[:, None] & cells
    return np.where(take, llm, first)


def cost_per_1k(routed_share: float, tokens_in: float, tokens_out: float, prices: dict) -> float:
    """USD per 1,000 titles; the first stage is treated as free next to the LLM."""
    per_call = (
        tokens_in / 1000 * prices["price_in_per_1k"]
        + tokens_out / 1000 * prices["price_out_per_1k"]
    )
    return 1000 * routed_share * per_call


def _load(settings: dict, name: str, split: str, names: list[str]):
    preds, meta = load_predictions(pred_dir(settings) / f"{name}_{split}.parquet")
    preds = preds.set_index("film_id")
    tags = tag_matrix(preds["tags"], names).astype(bool)
    cols = [f"p__{n}" for n in names]
    proba = np.full((len(preds), len(names)), np.nan, dtype=np.float32)
    for j, c in enumerate(cols):
        if c in preds:
            proba[:, j] = preds[c].to_numpy()
    return preds.index, tags, proba, meta


def _prepare(settings: dict, first: str, llm: str, split: str) -> dict:
    """Both models' predictions lined up with the split's labels."""
    tags = load_tags()
    names = tags.names
    df, Y, M = load_split(settings, split, tags)
    ids_f, tags_f, proba, meta_f = _load(settings, first, split, names)
    ids_l, tags_l, _, meta_l = _load(settings, llm, split, names)
    order = df["film_id"]
    f_pos = pd.Series(range(len(ids_f)), index=ids_f)[order].to_numpy()
    l_pos = pd.Series(range(len(ids_l)), index=ids_l)[order].to_numpy()
    n = max(meta_l.get("n_films", len(ids_l)), 1)
    return {
        "names": names,
        "Y": Y,
        "M": M,
        "first": tags_f[f_pos],
        "proba": proba[f_pos],
        "llm": tags_l[l_pos],
        # score on the tags the first stage covers, as the cascade can only route those
        "cols": [names.index(t) for t in meta_f.get("covered", names)],
        "tok_in": meta_l.get("input_tokens", 0) / n,
        "tok_out": meta_l.get("output_tokens", 0) / n,
    }


def _row(d: dict, prices: dict, lo, hi, m, mode: str) -> dict:
    """Scores for one routing setting."""
    n_films = len(d["Y"])
    if mode == "first_only":
        routed, cells = np.zeros(n_films, bool), None
    elif mode == "llm_only":
        routed, cells = np.ones(n_films, bool), None
    else:
        cells = uncertain(d["proba"], lo, hi)
        routed = cells.sum(axis=1) >= m
        cells = cells if mode == "tags" else None
    pred = combine(d["first"], d["llm"], routed, cells)
    cols = d["cols"]
    s = f1_scores(d["Y"][:, cols], pred[:, cols], [d["names"][j] for j in cols], d["M"][:, cols])
    share = float(routed.mean())
    return {
        "mode": mode,
        "low": lo,
        "high": hi,
        "min_uncertain": m,
        "routed_share": round(share, 3),
        "macro_f1": round(s["macro_f1"], 4),
        "micro_f1": round(s["micro_f1"], 4),
        "cost_per_1k_usd": round(cost_per_1k(share, d["tok_in"], d["tok_out"], prices), 4),
    }


def sweep(settings: dict, first: str, llm: str, split: str = "gold_dev") -> pd.DataFrame:
    """macro/micro F1, share routed and cost per 1,000 titles for every band."""
    d = _prepare(settings, first, llm, split)
    grid = [
        (lo, hi, m, mode) for lo in LOWS for hi in HIGHS for m in MIN_UNCERTAIN for mode in MODES
    ]
    grid += [(None, None, None, "first_only"), (0.0, 1.0, 0, "llm_only")]
    return pd.DataFrame([_row(d, settings["cascade"], *g) for g in grid])


def final_score(settings: dict, first: str, llm: str, split: str = "gold_test") -> dict:
    """Bands fixed on gold_dev (the served one and the sweep's pick), scored on ``split``."""
    reports = resolve(settings["paths"]["reports"])
    d = _prepare(settings, first, llm, split)
    r = settings["serve"]["route"]
    bands = {
        "first_stage_only": (None, None, None, "first_only"),
        "llm_only": (0.0, 1.0, 0, "llm_only"),
        "served_band": (r["low"], r["high"], r["min_uncertain"], r["mode"]),
    }
    dev = reports / "metrics" / "cascade_gold_dev.json"
    if dev.exists():
        c = json.loads(dev.read_text(encoding="utf-8"))["chosen"]
        bands["gold_dev_pick"] = (c["low"], c["high"], int(c["min_uncertain"]), c["mode"])
    out = {
        "split": split,
        "first_stage": first,
        "llm": llm,
        "results": {k: _row(d, settings["cascade"], *b) for k, b in bands.items()},
    }
    path = reports / "metrics" / f"cascade_{split}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def frontier(table: pd.DataFrame) -> pd.DataFrame:
    """Settings that no cheaper setting beats on macro F1."""
    t = table.sort_values(["cost_per_1k_usd", "macro_f1"], ascending=[True, False])
    return t[t["macro_f1"] > t["macro_f1"].cummax().shift(fill_value=-1)]


def choose(table: pd.DataFrame, tolerance: float) -> pd.Series:
    """Cheapest band whose macro F1 is within ``tolerance`` of the best one."""
    best = table["macro_f1"].max()
    ok = table[table["macro_f1"] >= best - tolerance]
    return ok.sort_values(["cost_per_1k_usd", "macro_f1"], ascending=[True, False]).iloc[0]


def plot(table: pd.DataFrame, pick: pd.Series, path, title: str) -> None:
    """Cost against macro F1, with the chosen band marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {
        "film": ("#4c72b0", "LLM replaces the film's tags"),
        "tags": ("#dd8452", "LLM replaces uncertain tags only"),
        "first_only": ("#55a868", "first stage only"),
        "llm_only": ("#8172b3", "LLM only"),
    }
    for mode, (color, label) in styles.items():
        part = table[table["mode"] == mode]
        size = 12 if mode in ("film", "tags") else 50
        ax.scatter(part["cost_per_1k_usd"], part["macro_f1"], s=size, color=color, label=label)
    front = frontier(table)
    ax.step(
        front["cost_per_1k_usd"],
        front["macro_f1"],
        where="post",
        color="#333333",
        lw=1,
        label="best F1 for the money",
    )
    ax.scatter(
        [pick["cost_per_1k_usd"]],
        [pick["macro_f1"]],
        s=90,
        marker="*",
        color="#c44e52",
        label="chosen",
    )
    ax.set_xlabel("estimated LLM cost per 1,000 titles (USD)")
    ax.set_ylabel("macro F1")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _clean(row: pd.Series) -> dict:
    """Row as a dict with NaN turned into None, so the JSON stays valid."""
    return {k: (None if pd.isna(v) else v) for k, v in row.items()}


def run_sweep(settings: dict, first: str, llm: str, split: str = "gold_dev") -> dict:
    """Sweep, pick the operating point, write the table, the figure and a summary."""
    table = sweep(settings, first, llm, split)
    pick = choose(table, settings["cascade"]["tolerance"])
    reports = resolve(settings["paths"]["reports"])
    (reports / "metrics").mkdir(parents=True, exist_ok=True)
    table.to_csv(reports / "metrics" / f"cascade_sweep_{split}.csv", index=False)
    front = frontier(table)
    fig = reports / "figures" / "cost_vs_f1.png"
    plot(table, pick, fig, f"Cascade on {split}: {first} -> {llm}")
    only_first = table[table["mode"] == "first_only"].iloc[0]
    only_llm = table[table["mode"] == "llm_only"].iloc[0]
    summary = {
        "split": split,
        "first_stage": first,
        "llm": llm,
        "chosen": _clean(pick),
        "first_stage_only": _clean(only_first),
        "llm_only": _clean(only_llm),
        "frontier": [_clean(r) for _, r in front.iterrows()],
        "rule": f"cheapest band within {settings['cascade']['tolerance']} macro F1 of the best",
        "prices_per_1k": {
            k: settings["cascade"][k] for k in ("price_in_per_1k", "price_out_per_1k")
        },
        "price_source": settings["cascade"]["price_source"],
    }
    out = reports / "metrics" / f"cascade_{split}.json"
    out.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    metrics = {k: v for k, v in _clean(pick).items() if isinstance(v, int | float)}
    log_run(settings, f"cascade-{split}", {"first": first, "llm": llm}, metrics, [out, fig])
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Cascade band sweep.")
    p.add_argument("cmd", choices=["sweep", "score"], help="score: fixed bands, no tuning")
    p.add_argument("--first", default="modernbert_teacher")
    p.add_argument("--llm", default="llm_teacher_rag")
    p.add_argument("--split", default="gold_dev", choices=["gold_dev", "gold_test"])
    p.add_argument("--final", action="store_true")
    args = p.parse_args(argv)
    if args.split == "gold_test" and not args.final:
        p.error("gold_test is only for final numbers; pass --final if you mean it")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    if args.cmd == "score":
        out = final_score(settings, args.first, args.llm, args.split)
    else:
        out = run_sweep(settings, args.first, args.llm, args.split)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()

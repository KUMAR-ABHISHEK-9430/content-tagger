"""Compare every model that has predictions for a split.

    python -m tagger.evaluate.compare --split gold_dev

Scores are on the tags all models cover, so a model is not punished for tags it never saw,
and also on each model's own tags.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from tagger.common.config import load_settings, resolve
from tagger.common.tags import load_tags
from tagger.data.load import load_split, tag_matrix
from tagger.evaluate.metrics import f1_scores
from tagger.evaluate.predictions import load_predictions, pred_dir

EXTRA = ("invalid_rate", "latency_p50_s", "latency_p95_s", "cost_usd")


def compare(settings: dict, split: str) -> pd.DataFrame:
    """One row per model."""
    tags = load_tags()
    df, Y, M = load_split(settings, split, tags)
    truth = pd.DataFrame(Y, index=df["film_id"], columns=tags.names)
    runs = [load_predictions(p) for p in sorted(pred_dir(settings).glob(f"*_{split}.parquet"))]
    if not runs:
        raise SystemExit(f"no predictions for {split} yet")
    common = [n for n in tags.names if all(n in meta["covered"] for _, meta in runs)]

    rows = []
    for preds, meta in runs:
        preds = preds[preds["film_id"].isin(truth.index)]
        y = truth.loc[preds["film_id"]]
        p = pd.DataFrame(tag_matrix(preds["tags"], tags.names), index=y.index, columns=tags.names)
        own = meta["covered"]
        s_common = f1_scores(y[common].values, p[common].values, common)
        s_own = f1_scores(y[own].values, p[own].values, own)
        row = {
            "model": meta["model"],
            "n_films": len(preds),
            "micro_f1_common": round(s_common["micro_f1"], 4),
            "macro_f1_common": round(s_common["macro_f1"], 4),
            "macro_f1_own": round(s_own["macro_f1"], 4),
            "tags_own": s_own["n_tags_scored"],
        }
        row |= {k: meta.get(k) for k in EXTRA}
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("macro_f1_common", ascending=False)
    out.attrs["common_tags"] = common
    return out


def to_markdown(table: pd.DataFrame, split: str) -> str:
    """Plain markdown table, no extra dependency."""
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    n = len(table.attrs.get("common_tags", []))
    note = f"`_common` columns use the {n} tags all models cover."
    return f"# Model comparison on {split}\n\n{note}\n\n" + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Compare models on a gold split.")
    p.add_argument("--split", default="gold_dev", choices=["gold_dev", "gold_test"])
    p.add_argument("--final", action="store_true")
    args = p.parse_args(argv)
    if args.split == "gold_test" and not args.final:
        p.error("gold_test is only for final numbers; pass --final if you mean it")
    settings = load_settings()
    table = compare(settings, args.split)
    out = resolve(settings["paths"]["reports"]) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    md = to_markdown(table, args.split)
    (out / f"comparison_{args.split}.md").write_text(md, encoding="utf-8")
    rec = {"common_tags": table.attrs["common_tags"], "models": table.to_dict("records")}
    (out / f"comparison_{args.split}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

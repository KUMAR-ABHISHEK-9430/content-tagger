"""Score the exported ONNX model (the one the API serves) on a split.

python -m tagger.serve.score --split gold_test --final
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np

from tagger.common.config import load_settings, resolve
from tagger.common.tags import load_tags
from tagger.data.load import load_split
from tagger.evaluate.metrics import f1_scores
from tagger.evaluate.predictions import save_predictions
from tagger.serve.onnx_model import OnnxEncoder

log = logging.getLogger(__name__)
NAME = "modernbert_onnx"


def score(settings: dict, split: str, batch: int = 4) -> dict:
    """Predictions and F1 for the served model, over the tags it covers."""
    tags = load_tags()
    enc = OnnxEncoder(resolve(settings["serve"]["model_dir"]), settings["serve"]["threads"])
    df, Y, M = load_split(settings, split, tags)
    plots = df["plot"].tolist()
    t0 = time.time()
    proba = np.concatenate(
        [enc.predict_proba(plots[i : i + batch]) for i in range(0, len(plots), batch)]
    )
    secs = time.time() - t0
    covered = [n for n in tags.names if n in enc.covered]
    with np.errstate(invalid="ignore"):
        pred = (proba >= enc.th) & enc.keep
    cols = [tags.names.index(n) for n in covered]
    scores = f1_scores(Y[:, cols], pred[:, cols], covered, M[:, cols])
    scores.update(n_films=len(df), n_draft_labels=df.attrs.get("n_draft_labels", 0))
    scores["cpu_seconds_per_film"] = round(secs / len(df), 3)
    out = resolve(settings["paths"]["reports"]) / "metrics" / f"{NAME}_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    save_predictions(
        settings, NAME, split, df["film_id"].tolist(), pred, tags.names, covered, proba
    )
    return scores


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Score the ONNX model on a split.")
    p.add_argument("--split", default="gold_dev", choices=["val", "gold_dev", "gold_test"])
    p.add_argument("--final", action="store_true", help="needed to touch gold_test")
    args = p.parse_args(argv)
    if args.split == "gold_test" and not args.final:
        p.error("gold_test is only for final numbers; pass --final if you mean it")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    res = score(load_settings(), args.split)
    keys = ("micro_f1", "macro_f1", "n_tags_scored", "n_films", "cpu_seconds_per_film")
    print(json.dumps({k: res[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()

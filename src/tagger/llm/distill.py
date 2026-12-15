"""Label training films with a strong LLM (the teacher) so encoders can learn every tag.

    python -m tagger.llm.distill --backend teacher --split train --n 8000
    python -m tagger.llm.distill --backend teacher --split val --n 1000

Labels are appended to ``data/distill/<backend>.jsonl``; a rerun skips films already done.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tagger.common.config import load_settings, resolve
from tagger.llm.run import BEDROCK_LIMIT, make_tagger

log = logging.getLogger(__name__)


def distill_path(settings: dict, name: str) -> Path:
    """Where one teacher's labels live."""
    return resolve(settings["paths"]["processed"]).parent / "distill" / f"{name}.jsonl"


def load_distilled(path: Path) -> dict[str, list[str]]:
    """film_id -> tags, valid replies only. Later lines win."""
    out: dict[str, list[str]] = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["valid"]:
                    out[r["film_id"]] = r["tags"]
    return out


def pick_films(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Seeded random sample. A bigger ``n`` keeps the films a smaller one picked."""
    order = np.random.default_rng(seed).permutation(len(df))[:n]
    return df.iloc[np.sort(order)]


def distill(settings: dict, name: str, split: str, n: int, chunk: int = 512, backend=None) -> dict:
    """Label ``n`` films of a split, resuming where a previous run stopped."""
    df = pd.read_parquet(resolve(settings["paths"]["processed"]) / f"{split}.parquet")
    films = pick_films(df, n, settings["seed"])
    path = distill_path(settings, name)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    done = {json.loads(x)["film_id"] for x in lines if x.strip()}
    todo = films[~films["film_id"].isin(done)]
    log.info("%s: %d films picked, %d already labelled", split, len(films), len(films) - len(todo))

    tagger = make_tagger(settings, name, backend)
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(todo), chunk):
        part = todo.iloc[i : i + chunk]
        res = tagger.tag_many([(r.film_id, r.plot, None) for r in part.itertuples()])
        with open(path, "a", encoding="utf-8") as f:
            for fid, r in zip(part["film_id"], res, strict=True):
                rec = {
                    "film_id": fid,
                    "split": split,
                    "tags": r.tags,
                    "valid": r.valid,
                    "model": tagger.backend.model_id,
                    "prompt_version": tagger.prompt_version,
                }
                f.write(json.dumps(rec) + "\n")
        log.info("%d/%d labelled", min(i + chunk, len(todo)), len(todo))

    labels = load_distilled(path)
    return {"split": split, "picked": len(films), "valid_total": len(labels), "file": str(path)}


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Label films with a teacher LLM.")
    p.add_argument("--backend", required=True)
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--allow-over-50", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    kind = settings["llm"]["backends"][args.backend]["kind"]
    if kind == "bedrock" and args.n > BEDROCK_LIMIT and not args.allow_over_50:
        p.error(f"Bedrock on more than {BEDROCK_LIMIT} films needs --allow-over-50")
    print(json.dumps(distill(settings, args.backend, args.split, args.n, args.chunk), indent=2))


if __name__ == "__main__":
    main()

"""Tag a split with the LLM alone and score it.

python -m tagger.llm.run --backend qwen05 --split gold_dev
python -m tagger.llm.run --backend qwen15 --split gold_dev --limit 10
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from tagger.common.config import load_settings, resolve
from tagger.common.tags import load_tags
from tagger.common.tracking import log_run
from tagger.data.load import load_split, tag_matrix
from tagger.evaluate.metrics import f1_scores
from tagger.evaluate.predictions import save_predictions
from tagger.llm.backends import make_backend
from tagger.llm.client import LLMTagger, total_cost
from tagger.llm.schema import json_schema

log = logging.getLogger(__name__)
BEDROCK_LIMIT = 50


def make_tagger(settings: dict, name: str, backend=None) -> LLMTagger:
    """LLM tagger for one ``llm.backends`` entry; per-backend keys override the llm defaults."""
    cfg, tags = settings["llm"], load_tags()
    bcfg = cfg["backends"][name]
    schema = json_schema(tags.names)
    backend = backend or make_backend(bcfg, settings["aws"]["region"], schema)
    return LLMTagger(
        backend,
        tags,
        bcfg.get("prompt_version", cfg["prompt_version"]),
        resolve(settings["paths"]["processed"]).parent / "llm_logs" / "calls.jsonl",
        bcfg.get("max_plot_words", cfg["max_plot_words"]),
        bcfg.get("max_new_tokens", cfg["max_new_tokens"]),
        prices=bcfg,
    )


def similar_films(settings: dict, df, k: int, embedder=None) -> list:
    """K retrieved examples per film from the FAISS index."""
    from tagger.models.baseline import embed_films, make_embedder
    from tagger.retrieval.index import Retriever, index_dir

    ret = Retriever.load(index_dir(settings))
    vecs = embed_films(settings, df, embedder or make_embedder(settings["baseline"]))
    return ret.search(vecs, k, exclude=df["film_id"].tolist())


def tag_frame(tagger: LLMTagger, df, chunk: int, examples: list | None = None) -> list:
    """Tag every row of a frame in chunks, logging progress."""
    results = []
    examples = examples or [None] * len(df)
    for i in range(0, len(df), chunk):
        part = df.iloc[i : i + chunk]
        ex = examples[i : i + chunk]
        items = [(r.film_id, r.plot, e) for r, e in zip(part.itertuples(), ex, strict=True)]
        results += tagger.tag_many(items)
        bad = sum(not r.valid for r in results)
        log.info("%d/%d films, %d invalid", len(results), len(df), bad)
    return results


def run(
    settings: dict,
    name: str,
    split: str,
    limit: int | None = None,
    backend=None,
    k: int = 0,
    embedder=None,
) -> dict:
    """Tag every film in the split, write predictions and metrics.

    ``k > 0`` adds that many similar films from the FAISS index to each prompt.
    """
    cfg, tags = settings["llm"], load_tags()
    bcfg = cfg["backends"][name]
    tagger = make_tagger(settings, name, backend)
    log_path = tagger.log_path
    df, Y, M = load_split(settings, split, tags)
    if limit:
        df, Y, M = df.iloc[:limit], Y[:limit], M[:limit]

    examples = similar_films(settings, df, k, embedder) if k else None
    results = tag_frame(tagger, df, bcfg.get("batch", 10), examples)
    tag = f"llm_{name}_rag" if k else f"llm_{name}"

    pred = tag_matrix([r.tags for r in results], tags.names).astype(bool)
    lat = np.array([r.latency_s for r in results])
    scores = f1_scores(Y, pred, tags.names, M)
    stats = {
        "n_films": len(df),
        "n_draft_labels": df.attrs.get("n_draft_labels", 0),
        "invalid_rate": round(float(np.mean([not r.valid for r in results])), 4),
        "retry_rate": round(float(np.mean([r.attempts > 1 for r in results])), 4),
        "latency_p50_s": round(float(np.percentile(lat, 50)), 3),
        "latency_p95_s": round(float(np.percentile(lat, 95)), 3),
        "input_tokens": int(sum(r.input_tokens for r in results)),
        "output_tokens": int(sum(r.output_tokens for r in results)),
        "cost_usd": round(sum(r.cost_usd for r in results), 4),
        "model_id": tagger.backend.model_id,
        "prompt_version": tagger.prompt_version,
        "examples_k": k,
    }
    scores.update(stats)

    out = resolve(settings["paths"]["reports"]) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tag}_{split}.json"
    path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    ids = df["film_id"].tolist()
    save_predictions(settings, tag, split, ids, pred, tags.names, tags.names, None, stats)
    params = {"backend": bcfg, "split": split, "prompt_version": tagger.prompt_version}
    log_run(settings, f"{tag}-{split}", params, {split: scores}, [path], {"model": tag})
    scores["all_time"] = total_cost(log_path)
    return scores


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Tag a split with the LLM only.")
    p.add_argument("--backend", required=True, help="a key under llm.backends in settings")
    p.add_argument("--split", default="gold_dev", choices=["val", "gold_dev", "gold_test"])
    p.add_argument("--limit", type=int, help="only the first N films")
    p.add_argument("--examples", type=int, default=0, help="similar films per prompt (FAISS)")
    p.add_argument("--final", action="store_true", help="needed to touch gold_test")
    p.add_argument("--allow-over-50", action="store_true", help="Bedrock runs over 50 films")
    args = p.parse_args(argv)
    if args.split == "gold_test" and not args.final:
        p.error("gold_test is only for final numbers; pass --final if you mean it")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    kind = settings["llm"]["backends"][args.backend]["kind"]
    if kind == "bedrock" and not args.allow_over_50 and (args.limit or 10**9) > BEDROCK_LIMIT:
        p.error(f"Bedrock on more than {BEDROCK_LIMIT} films needs --allow-over-50")
    res = run(settings, args.backend, args.split, args.limit, k=args.examples)
    keys = ("micro_f1", "macro_f1", "n_tags_scored", "invalid_rate", "latency_p50_s", "cost_usd")
    print(json.dumps({k: res[k] for k in keys} | {"all_time": res["all_time"]}, indent=2))


if __name__ == "__main__":
    main()

"""FAISS index over teacher-labelled training films.

    python -m tagger.retrieval.index build
    python -m tagger.retrieval.index upload     # to S3, once the bucket exists

Uses the baseline's embedding model, so the train vectors are usually already cached.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tagger.common.config import load_settings, resolve
from tagger.llm.distill import distill_path, load_distilled
from tagger.models.baseline import embed_films, make_embedder

log = logging.getLogger(__name__)


def index_dir(settings: dict) -> Path:
    """Local folder for the index and its film table."""
    return resolve(settings["paths"]["processed"]).parent / "index"


class Retriever:
    """Inner-product search over unit vectors, i.e. cosine similarity."""

    def __init__(self, index, films: pd.DataFrame):
        self.index = index
        self.films = films.reset_index(drop=True)

    @classmethod
    def build(cls, vectors: np.ndarray, films: pd.DataFrame) -> Retriever:
        """Index ``vectors``; row i of ``films`` describes vector i."""
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        return cls(index, films)

    def search(self, vectors: np.ndarray, k: int = 5, exclude: list[str] | None = None) -> list:
        """Top-k films per query as ``[{film_id, title, tags, score}]``; never the film itself."""
        scores, idx = self.index.search(np.ascontiguousarray(vectors, dtype=np.float32), k + 1)
        out = []
        for q, (row_s, row_i) in enumerate(zip(scores, idx, strict=True)):
            skip = exclude[q] if exclude else None
            hits = []
            for s, i in zip(row_s, row_i, strict=True):
                if i < 0 or self.films.at[i, "film_id"] == skip:
                    continue
                f = self.films.iloc[i]
                hits.append(
                    {
                        "film_id": f.film_id,
                        "title": f.title,
                        "tags": list(f.tags),
                        "score": float(s),
                    }
                )
            out.append(hits[:k])
        return out

    def save(self, folder: Path) -> None:
        """Write ``films.index`` and ``films.parquet``."""
        import faiss

        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "films.index"))
        self.films.to_parquet(folder / "films.parquet", index=False)

    @classmethod
    def load(cls, folder: Path) -> Retriever:
        """Read an index written by ``save``."""
        import faiss

        return cls(
            faiss.read_index(str(folder / "films.index")), pd.read_parquet(folder / "films.parquet")
        )


def build(settings: dict, teacher: str = "teacher", embedder=None) -> dict:
    """Index the training films the teacher labelled, with the teacher's tags."""
    labels = load_distilled(distill_path(settings, teacher))
    train = pd.read_parquet(resolve(settings["paths"]["processed"]) / "train.parquet")
    vecs = embed_films(settings, train, embedder or make_embedder(settings["baseline"]))
    keep = train["film_id"].isin(labels).to_numpy()
    films = train.loc[keep, ["film_id", "title", "year"]].copy()
    films["tags"] = films["film_id"].map(labels)
    if films.empty:
        raise SystemExit("no teacher labels for train films; run tagger.llm.distill first")
    ret = Retriever.build(vecs[keep], films)
    ret.save(index_dir(settings))
    info = {"films": len(films), "dim": int(vecs.shape[1]), "teacher": teacher}
    (index_dir(settings) / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def upload(settings: dict) -> list[str]:
    """Copy the index to ``s3://<bucket>/index/``. Needs the bucket from settings."""
    import boto3

    bucket = settings["aws"].get("bucket")
    if not bucket:
        raise SystemExit("set aws.bucket in settings (or TAGGER__AWS__BUCKET) first")
    s3 = boto3.client("s3", region_name=settings["aws"]["region"])
    keys = []
    for f in sorted(index_dir(settings).glob("*")):
        key = f"index/{f.name}"
        s3.upload_file(str(f), bucket, key)
        keys.append(f"s3://{bucket}/{key}")
    return keys


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Build or upload the FAISS index.")
    p.add_argument("cmd", choices=["build", "upload"])
    p.add_argument("--teacher", default="teacher")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    out = build(settings, args.teacher) if args.cmd == "build" else upload(settings)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

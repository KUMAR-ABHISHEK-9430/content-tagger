import json

import numpy as np
import pandas as pd
import pytest

from tagger.common.config import resolve
from tagger.common.tags import load_tags
from tagger.data import prepare
from tagger.data.gold import append_label
from tagger.data.labels import label_matrix
from tagger.evaluate.metrics import f1_scores
from tagger.models import baseline


class FakeEmbedder:
    """Bag of words hashed into 64 dims: enough signal for a test."""

    model_name = "fake"

    def encode(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                out[i, hash(w) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_prepare_end_to_end(workspace):
    summary = prepare.run(workspace)
    proc = resolve(workspace["paths"]["processed"])
    films = pd.read_parquet(proc / "films.parquet")
    assert summary["rows"]["films"] == len(films) == 120
    assert summary["tmdb_matched"] == 40
    assert films["has_advisory"].sum() == 40
    assert set(films["split"]) == {"train", "val", "catalogue_holdout", "gold"}
    assert (films["split"] == "gold").sum() == 20
    gold = pd.read_parquet(resolve(workspace["paths"]["gold"]) / "gold_candidates.parquet")
    assert set(gold["film_id"]) == set(films.loc[films["split"] == "gold", "film_id"])

    # a second run must not resample the gold set
    first = set(gold["film_id"])
    workspace["seed"] = 7
    prepare.run(workspace)
    gold2 = pd.read_parquet(resolve(workspace["paths"]["gold"]) / "gold_candidates.parquet")
    assert set(gold2["film_id"]) == first


def test_label_matrix_masks_unknown_groups():
    tags = load_tags()
    df = pd.DataFrame(
        {
            "genre_tags": [["drama"], []],
            "has_genre": [True, False],
            "theme_tags": [[], ["revenge"]],
            "has_theme": [False, True],
        }
    )
    y, m = label_matrix(df, tags)
    d, r = tags.names.index("drama"), tags.names.index("revenge")
    assert y[0, d] == 1 and m[0, d] == 1 and m[0, r] == 0
    assert y[1, r] == 1 and m[1, d] == 0
    assert m[:, tags.names.index("dark")].sum() == 0


def test_metrics():
    y = np.array([[1, 0], [1, 1], [0, 0]])
    p = np.array([[1, 0], [0, 1], [1, 0]])
    s = f1_scores(y, p, ["a", "b"])
    assert s["per_tag"]["a"]["f1"] == pytest.approx(0.5)
    assert s["per_tag"]["b"]["f1"] == 1.0
    assert s["macro_f1"] == pytest.approx(0.75)
    assert s["micro_f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))


def test_baseline_train_and_score(workspace):
    prepare.run(workspace)
    val = baseline.train(workspace, embedder=FakeEmbedder())
    assert 0 <= val["macro_f1"] <= 1
    assert set(val["thresholds"]) == set(load_tags().names)

    gold_dir = resolve(workspace["paths"]["gold"])
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    for _, row in cand[cand["split"] == "gold_dev"].iterrows():
        append_label(gold_dir / "gold_labels.jsonl", row["film_id"], list(row["genre_tags"]), "t")
    res = baseline.score(workspace, "gold_dev", embedder=FakeEmbedder())
    assert res["n_films"] == 8
    assert res["n_draft_labels"] == 0
    assert "dark" in res["untrained_tags"]
    out = resolve(workspace["paths"]["reports"]) / "metrics" / "baseline_gold_dev.json"
    saved = json.loads(out.read_text())
    assert saved["macro_f1"] == res["macro_f1"]


def test_gold_test_needs_final_flag():
    with pytest.raises(SystemExit):
        baseline.main(["score", "--split", "gold_test"])

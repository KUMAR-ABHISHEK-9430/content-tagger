import json

import numpy as np
import pandas as pd

from tagger.common.config import resolve
from tagger.data import prepare
from tagger.data.gold import append_label
from tagger.evaluate.compare import compare, to_markdown
from tagger.llm import run as llm_run
from tagger.llm.backends import Reply
from tagger.models import baseline


class FakeEmbedder:
    model_name = "fake"

    def encode(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                out[i, hash(w) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class EchoBackend:
    """Tags every film as drama."""

    kind = "fake"
    model_id = "fake-1"

    def chat(self, messages, max_tokens=384):
        return Reply('{"tags": [{"tag": "drama", "reason": "x"}]}', 50, 10, 0.2)


def test_llm_run_and_compare(workspace):
    workspace["llm"]["backends"]["fake"] = {"kind": "local", "model": "fake-1"}
    prepare.run(workspace)
    gold_dir = resolve(workspace["paths"]["gold"])
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    for _, row in cand[cand["split"] == "gold_dev"].iterrows():
        append_label(gold_dir / "gold_labels.jsonl", row["film_id"], list(row["genre_tags"]), "t")

    baseline.train(workspace, embedder=FakeEmbedder())
    baseline.score(workspace, "gold_dev", embedder=FakeEmbedder())
    res = llm_run.run(workspace, "fake", "gold_dev", backend=EchoBackend())
    assert res["invalid_rate"] == 0 and res["n_films"] == 8
    assert res["all_time"]["calls"] == 8

    table = compare(workspace, "gold_dev")
    assert set(table["model"]) == {"baseline", "llm_fake"}
    assert "dark" not in table.attrs["common_tags"]
    llm_row = table[table["model"] == "llm_fake"].iloc[0]
    assert llm_row["tags_own"] >= 1 and llm_row["invalid_rate"] == 0
    assert "| model |" in to_markdown(table, "gold_dev")

    saved = json.loads(
        (resolve(workspace["paths"]["reports"]) / "metrics" / "llm_fake_gold_dev.json").read_text()
    )
    assert saved["prompt_version"] == "tagger_v2"


def test_bedrock_guard():
    import pytest

    with pytest.raises(SystemExit):
        llm_run.main(["--backend", "gptoss20b", "--split", "gold_dev"])


def test_llm_run_builds_its_own_backend(workspace, monkeypatch):
    workspace["llm"]["backends"]["fake"] = {"kind": "local", "model": "fake-1"}
    prepare.run(workspace)
    gold_dir = resolve(workspace["paths"]["gold"])
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    for _, row in cand[cand["split"] == "gold_dev"].iterrows():
        append_label(gold_dir / "gold_labels.jsonl", row["film_id"], ["drama"], "t")
    monkeypatch.setattr(llm_run, "make_backend", lambda *a, **k: EchoBackend())
    res = llm_run.run(workspace, "fake", "gold_dev")
    assert res["model_id"] == "fake-1" and res["micro_f1"] == 1.0

import numpy as np
import pandas as pd

from tagger.common.config import resolve
from tagger.data import prepare
from tagger.data.gold import append_label
from tagger.evaluate.predictions import pred_dir
from tagger.llm import distill
from tagger.llm import run as llm_run
from tagger.llm.backends import Reply
from tagger.retrieval.index import Retriever, build, index_dir


class FakeEmbedder:
    model_name = "fake"

    def encode(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                out[i, hash(w) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class TeacherBackend:
    kind = "fake"
    model_id = "teacher-1"

    def chat_batch(self, convs, max_tokens=384):
        text = '{"tags": [{"tag": "drama", "reason": "x"}]}'
        return [Reply(text, 10, 5, 0.1) for _ in convs]


class PromptCatcher:
    kind = "fake"
    model_id = "fake-1"

    def __init__(self):
        self.prompts = []

    def chat(self, messages, max_tokens=384):
        self.prompts.append(messages[-1]["content"])
        return Reply('{"tags": [{"tag": "drama", "reason": "x"}]}', 50, 10, 0.2)


def test_search_skips_the_query_film():
    vecs = np.eye(4, dtype=np.float32)
    films = pd.DataFrame({"film_id": list("abcd"), "title": list("ABCD"), "tags": [["drama"]] * 4})
    ret = Retriever.build(vecs, films)
    hits = ret.search(vecs[:1], k=2)
    assert hits[0][0]["film_id"] == "a"
    hits = ret.search(vecs[:1], k=2, exclude=["a"])
    assert "a" not in [h["film_id"] for h in hits[0]]
    assert len(hits[0]) == 2


def test_save_and_load(tmp_path):
    vecs = np.eye(3, dtype=np.float32)
    films = pd.DataFrame({"film_id": list("abc"), "title": list("ABC"), "tags": [["war"]] * 3})
    Retriever.build(vecs, films).save(tmp_path)
    ret = Retriever.load(tmp_path)
    assert ret.index.ntotal == 3
    assert ret.search(vecs[1:2], k=1, exclude=["x"])[0][0]["film_id"] == "b"


def test_build_index_and_run_with_examples(workspace):
    workspace["llm"]["backends"]["teacher"]["kind"] = "local"
    workspace["llm"]["backends"]["fake"] = {"kind": "local", "model": "fake-1"}
    prepare.run(workspace)
    distill.distill(workspace, "teacher", "train", n=20, chunk=10, backend=TeacherBackend())
    info = build(workspace, "teacher", embedder=FakeEmbedder())
    assert info["films"] == 20 and (index_dir(workspace) / "films.index").exists()

    gold_dir = resolve(workspace["paths"]["gold"])
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    for _, row in cand[cand["split"] == "gold_dev"].iterrows():
        append_label(gold_dir / "gold_labels.jsonl", row["film_id"], ["drama"], "t")

    backend = PromptCatcher()
    res = llm_run.run(workspace, "fake", "gold_dev", backend=backend, k=3, embedder=FakeEmbedder())
    assert res["examples_k"] == 3 and res["micro_f1"] == 1.0
    assert all(p.count(": drama") >= 3 for p in backend.prompts)
    assert (pred_dir(workspace) / "llm_fake_rag_gold_dev.parquet").exists()

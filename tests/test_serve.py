import base64
import json

import numpy as np
import pytest

from tagger.common.config import load_settings
from tagger.llm.client import TagResult
from tagger.serve import app


class FakeEncoder:
    names = ["drama", "war", "comedy", "dark"]
    meta = {"run": "fake", "int8": True}

    def __init__(self, proba):
        self.proba = np.array(proba, dtype=np.float32)

    def predict_proba(self, texts):
        return self.proba[None, :]

    def tags(self, proba):
        return [[n for n, p in zip(self.names, row, strict=True) if p >= 0.5] for row in proba]


class FakeLLM:
    prompt_version = "tagger_v2"

    def __init__(self, tags, valid=True):
        self.res = TagResult(tags=tags, valid=valid, input_tokens=100, output_tokens=20)
        self.calls = 0

    def tag(self, film_id, plot):
        self.calls += 1
        return self.res


@pytest.fixture
def settings():
    s = load_settings()
    s["serve"]["route"] = {"mode": "film", "low": 0.4, "high": 0.6, "min_uncertain": 2}
    return s


def test_confident_film_stays_on_first_stage(settings):
    llm = FakeLLM(["war"])
    svc = app.Service(settings, FakeEncoder([0.9, 0.1, 0.55, np.nan]), llm)
    out = svc.tag("t", "plot")
    assert out["path"] == "first_stage" and llm.calls == 0
    assert out["tags"] == [
        {"tag": "drama", "confidence": 0.9},
        {"tag": "comedy", "confidence": 0.55},
    ]
    assert out["model_version"] == "fake-int8"


def test_uncertain_film_goes_to_llm(settings):
    svc = app.Service(settings, FakeEncoder([0.45, 0.5, 0.1, 0.2]), FakeLLM(["war", "dark"]))
    out = svc.tag("t", "plot")
    assert out["path"] == "llm" and out["prompt_version"] == "tagger_v2"
    assert [t["tag"] for t in out["tags"]] == ["war", "dark"]


def test_tags_mode_keeps_confident_first_stage_tags(settings):
    settings["serve"]["route"]["mode"] = "tags"
    svc = app.Service(settings, FakeEncoder([0.45, 0.5, 0.9, 0.2]), FakeLLM(["war", "dark"]))
    out = svc.tag("t", "plot")
    assert [t["tag"] for t in out["tags"]] == ["comedy", "war"]


def test_falls_back_without_llm_or_on_bad_output(settings):
    svc = app.Service(settings, FakeEncoder([0.45, 0.5, 0.9, 0.2]))  # llm_backend is null
    out = svc.tag("t", "plot")
    assert out["path"] == "first_stage" and out["llm_skipped"] == "no LLM configured"
    svc.llm = FakeLLM([], valid=False)
    assert svc.tag("t", "plot")["path"] == "first_stage"


def test_handler_routes(settings, monkeypatch):
    svc = app.Service(settings, FakeEncoder([0.9, 0.1, 0.2, 0.1]), FakeLLM([]))
    monkeypatch.setattr(app, "_service", svc)
    body = base64.b64encode(json.dumps({"title": "x", "plot": "a plot"}).encode()).decode()
    ev = {"requestContext": {"http": {"method": "POST"}}, "rawPath": "/tag"}
    r = app.handler(ev | {"body": body, "isBase64Encoded": True})
    assert r["statusCode"] == 200 and json.loads(r["body"])["cold_start"] is False
    assert app.handler(ev | {"body": "{}"})["statusCode"] == 400
    assert app.handler(ev | {"body": "not json"})["statusCode"] == 400
    health = {"requestContext": {"http": {"method": "GET"}}, "rawPath": "/health"}
    assert json.loads(app.handler(health)["body"])["ok"]
    assert app.handler(ev | {"rawPath": "/nope"})["statusCode"] == 404


def test_sagemaker_server(settings):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from tagger.serve import sagemaker

    sagemaker.Handler.service = app.Service(
        settings, FakeEncoder([0.9, 0.1, 0.2, 0.1]), FakeLLM([])
    )
    sagemaker.Handler.cold = True
    srv = ThreadingHTTPServer(("127.0.0.1", 0), sagemaker.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        assert json.loads(opener.open(base + "/ping").read())["ok"]
        req = urllib.request.Request(base + "/invocations", data=b'{"plot": "a plot"}')
        out = json.loads(opener.open(req).read())
        assert out["cold_start"] is True and out["tags"][0]["tag"] == "drama"
        assert json.loads(opener.open(req).read())["cold_start"] is False
        with pytest.raises(urllib.error.HTTPError):
            opener.open(urllib.request.Request(base + "/invocations", data=b"{}"))
    finally:
        srv.shutdown()


def test_onnx_score_on_gold(workspace, monkeypatch):
    import pandas as pd

    from tagger.common.config import resolve
    from tagger.common.tags import load_tags
    from tagger.data import prepare
    from tagger.data.gold import append_label
    from tagger.serve import score

    prepare.run(workspace)
    gold_dir = resolve(workspace["paths"]["gold"])
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    for fid in cand.loc[cand["split"] == "gold_dev", "film_id"]:
        append_label(gold_dir / "gold_labels.jsonl", fid, ["drama"], "t")
    names = load_tags().names

    class Enc:
        covered = {"drama", "war"}
        keep = np.array([n in {"drama", "war"} for n in names])
        th = np.full(len(names), 0.5, dtype=np.float32)

        def __init__(self, *a):
            pass

        def predict_proba(self, texts):
            p = np.zeros((len(texts), len(names)), dtype=np.float32)
            p[:, names.index("drama")] = 0.9
            p[:, ~self.keep] = np.nan
            return p

    monkeypatch.setattr(score, "OnnxEncoder", Enc)
    res = score.score(workspace, "gold_dev")
    assert res["macro_f1"] == 1.0 and res["n_films"] == len(cand[cand["split"] == "gold_dev"])
    assert (
        resolve(workspace["paths"]["reports"]) / "metrics" / "modernbert_onnx_gold_dev.json"
    ).exists()
    with pytest.raises(SystemExit):
        score.main(["--split", "gold_test"])

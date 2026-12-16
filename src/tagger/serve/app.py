"""Real-time tagging: ONNX first stage, uncertain films to the LLM.

Runs as a Lambda behind a function URL (``handler``) or locally:

    python -m tagger.serve.app "Some title" "The plot ..."
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from tagger.common.config import load_settings, resolve
from tagger.serve.onnx_model import OnnxEncoder

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)
MODEL_FILES = ("model.onnx", "tokenizer.json", "tagger.json")


def fetch_model(settings: dict, dest: Path = Path("/tmp/model")) -> Path:
    """Local model folder, or a copy from S3 when ``aws.bucket`` is set."""
    local = resolve(settings["serve"]["model_dir"])
    bucket = settings["aws"].get("bucket")
    if not bucket:
        return local
    if all((dest / f).exists() for f in MODEL_FILES):
        return dest
    import boto3

    s3 = boto3.client("s3", region_name=settings["aws"]["region"])
    dest.mkdir(parents=True, exist_ok=True)
    for f in MODEL_FILES:
        s3.download_file(bucket, settings["serve"]["model_s3_prefix"] + f, str(dest / f))
    return dest


def make_llm(settings: dict):
    """LLM tagger for ``serve.llm_backend``, or None."""
    name = settings["serve"].get("llm_backend")
    if not name:
        return None
    from tagger.common.tags import load_tags
    from tagger.llm.backends import make_backend
    from tagger.llm.client import LLMTagger

    cfg, tags = settings["llm"], load_tags()
    bcfg = cfg["backends"][name]
    return LLMTagger(
        make_backend(bcfg, settings["aws"]["region"]),
        tags,
        bcfg.get("prompt_version", cfg["prompt_version"]),
        resolve(settings["serve"]["llm_log"]),
        bcfg.get("max_plot_words", cfg["max_plot_words"]),
        bcfg.get("max_new_tokens", cfg["max_new_tokens"]),
        prices=bcfg,
    )


class Service:
    """First stage on every film; the LLM only when the film is uncertain."""

    def __init__(self, settings: dict, encoder: OnnxEncoder | None = None, llm=None):
        self.cfg = settings["serve"]
        self.encoder = encoder or OnnxEncoder(fetch_model(settings), self.cfg.get("threads", 0))
        self.llm = llm if llm is not None else make_llm(settings)
        m = self.encoder.meta
        self.model_version = f"{m['run']}{'-int8' if m.get('int8') else ''}"

    def tag(self, title: str, plot: str) -> dict:
        """Tags with confidences, the path taken and timings."""
        t0 = time.perf_counter()
        r = self.cfg["route"]
        proba = self.encoder.predict_proba([plot])[0]
        first = self.encoder.tags(proba[None, :])[0]
        names = self.encoder.names
        with np.errstate(invalid="ignore"):
            unsure = [n for n, p in zip(names, proba, strict=True) if r["low"] <= p <= r["high"]]
        conf = {n: round(float(p), 4) for n, p in zip(names, proba, strict=True) if not np.isnan(p)}

        out = {
            "title": title,
            "path": "first_stage",
            "uncertain_tags": unsure,
            "model_version": self.model_version,
            "prompt_version": None,
        }
        tags = first
        if len(unsure) >= r["min_uncertain"]:
            if self.llm is None:
                out["llm_skipped"] = "no LLM configured"
            else:
                res = self.llm.tag("api", plot)
                if res.valid:
                    out["path"] = "llm"
                    out["prompt_version"] = self.llm.prompt_version
                    out["llm"] = {
                        "input_tokens": res.input_tokens,
                        "output_tokens": res.output_tokens,
                        "cost_usd": round(res.cost_usd, 6),
                    }
                    if r["mode"] == "film":
                        tags = res.tags
                    else:
                        keep = [t for t in first if t not in unsure]
                        tags = keep + [t for t in res.tags if t in unsure]
                else:
                    out["llm_skipped"] = f"invalid LLM output: {res.error}"
        out["tags"] = [{"tag": t, "confidence": conf.get(t)} for t in tags]
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out


_service: Service | None = None


def _reply(status: int, body: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body),
    }


def handler(event: dict, context=None) -> dict:
    """Lambda function URL entry point: ``POST /tag`` and ``GET /health``."""
    global _service
    cold = _service is None
    if cold:
        _service = Service(load_settings())
    http = event.get("requestContext", {}).get("http", {})
    method, path = http.get("method", "POST"), event.get("rawPath", "/tag")
    if method == "GET" and path == "/health":
        return _reply(200, {"ok": True, "model_version": _service.model_version})
    if method != "POST" or path != "/tag":
        return _reply(404, {"error": f"no route {method} {path}"})
    try:
        raw = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw).decode("utf-8")
        body = json.loads(raw)
        title, plot = str(body.get("title", "")), str(body.get("plot", "")).strip()
    except (ValueError, AttributeError):
        return _reply(400, {"error": "body must be JSON with title and plot"})
    if not plot:
        return _reply(400, {"error": "plot is required"})
    if len(plot) > _service.cfg["max_plot_chars"]:
        return _reply(400, {"error": f"plot longer than {_service.cfg['max_plot_chars']} chars"})
    out = _service.tag(title, plot)
    out["cold_start"] = cold
    log.info(json.dumps({k: out[k] for k in ("path", "latency_ms", "cold_start")}))
    return _reply(200, out)


def main(argv: list[str] | None = None) -> None:
    """Tag one film from the command line."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit('usage: python -m tagger.serve.app "title" "plot"')
    print(json.dumps(Service(load_settings()).tag(*argv), indent=2))


if __name__ == "__main__":
    main()

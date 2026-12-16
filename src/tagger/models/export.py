"""Export a trained encoder run to ONNX (int8) for the API.

    python -m tagger.models.export --run modernbert_teacher

Writes ``data/models/onnx/<run>/`` and checks the int8 model against the torch one on
``gold_dev``: how often the tags agree and both macro F1 scores.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from tagger.common.config import load_settings, resolve
from tagger.common.tags import load_tags
from tagger.data.load import load_split
from tagger.evaluate.metrics import f1_scores
from tagger.models.encoder import Encoder, predict_tags, run_config

log = logging.getLogger(__name__)


def onnx_dir(settings: dict, run: str) -> Path:
    """Where the exported run goes."""
    return resolve(settings["paths"]["models"]) / "onnx" / run


def _meta(cfg: dict, enc: Encoder, saved: dict, names: list[str]) -> dict:
    return {
        "run": cfg["run"],
        "checkpoint": cfg["checkpoint"],
        "names": names,
        "covered": saved["covered"],
        "thresholds": saved["thresholds"],
        "max_length": cfg["max_length"],
        "truncation": cfg["truncation"],
        "head_tokens": cfg["head_tokens"],
        "start": enc.start,
        "end": enc.end,
        "pad_id": enc.tok.pad_token_id or 0,
    }


def _saved_proba(settings: dict, run: str, split: str, df, names: list[str]):
    """Probabilities from ``encoder score`` (run on the GPU), in ``df`` order, if saved."""
    from tagger.evaluate.predictions import load_predictions, pred_dir

    path = pred_dir(settings) / f"{run}_{split}.parquet"
    if not path.exists():
        return None
    preds, _ = load_predictions(path)
    preds = preds.set_index("film_id").loc[df["film_id"]]
    cols = [f"p__{n}" for n in names]
    return np.stack(
        [preds[c].to_numpy() if c in preds else np.full(len(preds), np.nan) for c in cols], axis=1
    ).astype(np.float32)


def to_onnx(enc: Encoder, path: Path, opset: int = 17) -> None:
    """Trace the model on CPU with dynamic batch and length."""
    torch = enc.torch
    model = enc.model.to("cpu").float().eval()
    ids = torch.ones((2, 16), dtype=torch.long)
    att = torch.ones((2, 16), dtype=torch.long)

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(
        Logits(model),
        (ids, att),
        str(path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )


def quantize(src: Path, dst: Path) -> None:
    """8-bit weights, float activations (MatMulNBits).

    Dynamic int8 also quantizes activations; ModernBERT's activation outliers made that lose
    7 points of macro F1. Weight-only keeps it within 0.002.
    """
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    q = MatMulNBitsQuantizer(onnx.load(str(src)), bits=8, block_size=32, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(str(dst), use_external_data_format=False)


def export(settings: dict, run: str, int8: bool = True, check_split: str = "gold_dev") -> dict:
    """Export, quantize and compare with torch on a split."""
    from tagger.serve.onnx_model import OnnxEncoder

    cfg, tags = run_config(settings, run), load_tags()
    mdir = resolve(settings["paths"]["models"]) / "encoder" / run
    saved = json.loads((mdir / "tagger.json").read_text(encoding="utf-8"))
    cfg["device"] = "cpu"
    enc = Encoder(cfg, len(tags.names), model_dir=mdir, attn="eager")

    out = onnx_dir(settings, run)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    fp32 = out / "model.fp32.onnx"
    to_onnx(enc, fp32)
    if int8:
        quantize(fp32, out / "model.onnx")
        fp32.unlink()
        for extra in out.glob("*.data"):
            extra.unlink()
    else:
        fp32.rename(out / "model.onnx")
    enc.tok.save_pretrained(out / "_tok")
    shutil.move(out / "_tok" / "tokenizer.json", out / "tokenizer.json")
    shutil.rmtree(out / "_tok")
    meta = _meta(cfg, enc, saved, tags.names) | {"int8": int8}
    (out / "tagger.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    df, Y, M = load_split(settings, check_split, tags)
    texts = df["plot"].tolist()
    p_torch = _saved_proba(settings, run, check_split, df, tags.names)
    if p_torch is None:
        # eager attention on CPU at 1,024 tokens is memory hungry; keep batches tiny
        enc.cfg["eval_batch_size"] = 2
        p_torch = enc.predict_proba(enc.encode(texts))
    del enc
    onx = OnnxEncoder(out)
    t0 = time.time()
    p_onnx = np.concatenate([onx.predict_proba([t]) for t in texts])
    per_film = (time.time() - t0) / len(texts)

    covered = saved["covered"]
    cols = [tags.names.index(n) for n in covered]
    a = predict_tags(p_torch, tags.names, saved["thresholds"], covered)
    b = predict_tags(np.nan_to_num(p_onnx), tags.names, saved["thresholds"], covered)
    f1 = {
        k: f1_scores(Y[:, cols], x[:, cols], covered, M[:, cols])
        for k, x in [("torch", a), ("onnx", b)]
    }
    report = {
        "run": run,
        "int8": int8,
        "size_mb": round((out / "model.onnx").stat().st_size / 1e6, 1),
        "max_abs_diff": round(float(np.nanmax(np.abs(p_torch[:, cols] - p_onnx[:, cols]))), 4),
        "tag_agreement": round(float((a[:, cols] == b[:, cols]).mean()), 4),
        "macro_f1_torch": round(f1["torch"]["macro_f1"], 4),
        "macro_f1_onnx": round(f1["onnx"]["macro_f1"], 4),
        "cpu_seconds_per_film": round(per_film, 3),
        "split": check_split,
    }
    (out / "export_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Export an encoder run to ONNX.")
    p.add_argument("--run", default="modernbert_teacher")
    p.add_argument("--fp32", action="store_true", help="skip int8 quantization")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print(json.dumps(export(load_settings(), args.run, int8=not args.fp32), indent=2))


if __name__ == "__main__":
    main()

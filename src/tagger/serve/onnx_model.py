"""ONNX encoder for serving: tokenizers + onnxruntime only.

The folder comes from ``tagger.models.export``: ``model.onnx``, ``tokenizer.json`` and
``tagger.json`` (tag order, thresholds, truncation).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tagger.models.truncation import truncate


class OnnxEncoder:
    """Plot in, per-tag probabilities and tags out."""

    def __init__(self, folder: Path, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.meta = json.loads((folder / "tagger.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        m = self.meta
        self.names = m["names"]
        self.covered = set(m["covered"])
        self.th = np.array([m["thresholds"].get(n, 0.5) for n in self.names], dtype=np.float32)
        self.keep = np.array([n in self.covered for n in self.names])

    def encode(self, text: str) -> list[int]:
        """Token ids with the run's truncation and special tokens."""
        m = self.meta
        ids = self.tok.encode(text, add_special_tokens=False).ids
        n = m["max_length"] - len(m["start"]) - len(m["end"])
        return m["start"] + truncate(ids, n, m["truncation"], m["head_tokens"]) + m["end"]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Sigmoid scores, one row per text; uncovered tags are NaN."""
        seqs = [self.encode(t) for t in texts]
        width = max(len(s) for s in seqs)
        ids = np.full((len(seqs), width), self.meta["pad_id"], dtype=np.int64)
        att = np.zeros((len(seqs), width), dtype=np.int64)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
            att[i, : len(s)] = 1
        (logits,) = self.session.run(["logits"], {"input_ids": ids, "attention_mask": att})
        proba = 1 / (1 + np.exp(-logits.astype(np.float32)))
        proba[:, ~self.keep] = np.nan
        return proba

    def tags(self, proba: np.ndarray) -> list[list[str]]:
        """Tags at or above their thresholds."""
        with np.errstate(invalid="ignore"):
            on = (proba >= self.th) & self.keep
        return [[n for n, x in zip(self.names, row, strict=True) if x] for row in on]

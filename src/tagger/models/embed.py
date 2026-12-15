"""Sentence embeddings with an on-disk cache."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class Embedder:
    """Wraps a sentence-transformers model. Loaded lazily so tests never need torch."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        max_seq_length: int = 512,
        device: str = "auto",
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.device = device
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """Unit-length embeddings, one row per text."""
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = SentenceTransformer(self.model_name, device=device)
            self._model.max_seq_length = self.max_seq_length
            if device == "cuda":
                self._model.half()  # half the VRAM, same vectors for our purpose
            log.info("embedding on %s, batch size %d", device, self.batch_size)
        return self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 500,
        ).astype(np.float32)


def cached_encode(embedder, ids: list[str], texts: list[str], cache_dir: Path) -> np.ndarray:
    """Encode texts, reusing vectors saved for the same ids and model."""
    tag = hashlib.sha1(getattr(embedder, "model_name", "x").encode()).hexdigest()[:8]
    key = hashlib.sha1("\n".join(ids).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"{tag}_{key}.npy"
    if path.exists():
        return np.load(path)
    vecs = embedder.encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs

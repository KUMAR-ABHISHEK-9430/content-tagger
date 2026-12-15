"""Token truncation shared by training and serving (no torch needed)."""

from __future__ import annotations


def truncate(ids: list[int], max_tokens: int, strategy: str, head: int = 128) -> list[int]:
    """Cut a token list to ``max_tokens`` (special tokens not included)."""
    if len(ids) <= max_tokens:
        return ids
    if strategy == "head":
        return ids[:max_tokens]
    if strategy == "head_tail":
        return ids[:head] + ids[-(max_tokens - head) :]
    raise ValueError(f"unknown truncation: {strategy}")

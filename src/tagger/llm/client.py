"""LLM tagger: prompt, call, validate, retry once, log every call."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from tagger.common.tags import TagSet
from tagger.llm.prompt import RETRY, load_template, render
from tagger.llm.schema import InvalidOutputError, parse_output


@dataclass
class TagResult:
    """Tags for one film plus the call stats."""

    tags: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    valid: bool = False
    attempts: int = 0
    error: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0


def call_cost(in_tok: int, out_tok: int, prices: dict) -> float:
    """USD from per-1k-token prices; 0 when no price is set (local models)."""
    p_in = prices.get("price_in_per_1k") or 0.0
    p_out = prices.get("price_out_per_1k") or 0.0
    return in_tok / 1000 * p_in + out_tok / 1000 * p_out


class LLMTagger:
    """Wraps one backend. Every call goes to a JSONL log with tokens, latency and cost."""

    def __init__(
        self,
        backend,
        tags: TagSet,
        prompt_version: str,
        log_path: Path,
        max_plot_words: int = 400,
        max_new_tokens: int = 384,
        prices: dict | None = None,
    ):
        self.backend = backend
        self.tags = tags
        self.allowed = set(tags.names)
        self.prompt_version = prompt_version
        self.template = load_template(prompt_version)
        self.log_path = Path(log_path)
        self.max_plot_words = max_plot_words
        self.max_new_tokens = max_new_tokens
        self.prices = prices or {}

    def tag(self, film_id: str, plot: str, examples: list[dict] | None = None) -> TagResult:
        """Tag one film. On invalid output, retry once with the error, then give up."""
        prompt = render(self.template, self.tags, plot, self.max_plot_words, examples)
        messages = [{"role": "user", "content": prompt}]
        res = TagResult()
        for attempt in (1, 2):
            reply = self.backend.chat(messages, self.max_new_tokens)
            cost = call_cost(reply.input_tokens, reply.output_tokens, self.prices)
            res.attempts = attempt
            res.input_tokens += reply.input_tokens
            res.output_tokens += reply.output_tokens
            res.latency_s += reply.latency_s
            res.cost_usd += cost
            try:
                out = parse_output(reply.text, self.allowed)
                res.tags = out.names()
                res.reasons = {t.tag: t.reason for t in out.tags}
                res.valid, res.error = True, ""
            except InvalidOutputError as e:
                res.error = str(e)
            self._log(film_id, attempt, reply, cost, res.valid, res.error)
            if res.valid:
                break
            messages += [
                {"role": "assistant", "content": reply.text},
                {"role": "user", "content": RETRY.format(error=res.error)},
            ]
        return res

    def _log(self, film_id, attempt, reply, cost, valid, error) -> None:
        rec = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "backend": self.backend.kind,
            "model": self.backend.model_id,
            "prompt_version": self.prompt_version,
            "film_id": film_id,
            "attempt": attempt,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "latency_s": round(reply.latency_s, 3),
            "cost_usd": round(cost, 6),
            "valid": valid,
            "error": error,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def total_cost(log_path: Path) -> dict:
    """Running totals over the whole call log."""
    tot = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    if Path(log_path).exists():
        for line in Path(log_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                tot["calls"] += 1
                tot["input_tokens"] += r["input_tokens"]
                tot["output_tokens"] += r["output_tokens"]
                tot["cost_usd"] += r["cost_usd"]
    tot["cost_usd"] = round(tot["cost_usd"], 4)
    return tot

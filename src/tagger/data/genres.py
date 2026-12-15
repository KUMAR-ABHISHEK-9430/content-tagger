"""Map messy Wikipedia genre strings and TMDB keywords to tags."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable

_SPLIT = re.compile(r"\s*(?:[,/;|]|\band\b|&)\s*")


def _norm(text: str) -> str:
    return " ".join(re.split(r"[\s\-]+", text.strip()))


class GenreMapper:
    """Turns a raw genre string into genre tags using ``genre_map.yaml``."""

    def __init__(self, mapping: dict, known_tags: Iterable[str] | None = None):
        phrases = {_norm(k.lower()): v for k, v in (mapping.get("phrases") or {}).items()}
        # longest first, so "romantic comedy" wins over "comedy"
        self.phrases = dict(sorted(phrases.items(), key=lambda kv: -len(kv[0])))
        self.tokens = {k.lower(): v for k, v in (mapping.get("tokens") or {}).items()}
        self.ignore = {s.lower() for s in mapping.get("ignore") or []}
        self.unmapped: Counter[str] = Counter()
        if known_tags is not None:
            check_targets({**self.phrases, **self.tokens}, set(known_tags))

    def map(self, raw: str) -> list[str]:
        """Tags for one raw genre string, sorted. Unknown words are counted in ``unmapped``."""
        tags: set[str] = set()
        text = str(raw or "").lower().replace("_", " ").strip()
        for part in filter(None, _SPLIT.split(text)):
            part = _norm(part.strip(" .'\"()[]"))
            if not part or part in self.ignore:
                continue
            for phrase, targets in self.phrases.items():
                pattern = rf"\b{re.escape(phrase)}\b"
                if re.search(pattern, part):
                    tags.update(targets)
                    part = re.sub(pattern, " ", part)
            for word in part.split():
                word = word.removesuffix("'s")
                if word in self.tokens:
                    tags.update(self.tokens[word])
                elif word not in self.ignore:
                    self.unmapped[word] += 1
        return sorted(tags)


def check_targets(mapping: dict[str, list[str]], known: set[str]) -> None:
    """Fail if a mapping points at a tag that is not in the tag list."""
    bad = {t for targets in mapping.values() for t in targets} - known
    if bad:
        raise ValueError(f"mapping uses unknown tags: {sorted(bad)}")


def parse_json_names(raw: str) -> list[str]:
    """Names from a TMDB JSON list like ``[{"id": 1, "name": "revenge"}]``."""
    if not raw or not isinstance(raw, str):
        return []
    try:
        return [d["name"].strip().lower() for d in json.loads(raw)]
    except (ValueError, KeyError, TypeError):
        return []


def map_keywords(keywords: Iterable[str], mapping: dict[str, list[str]]) -> list[str]:
    """Theme tags for a film's TMDB keywords."""
    return sorted({t for k in keywords for t in mapping.get(k.lower(), [])})

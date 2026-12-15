"""The JSON the LLM must return, checked with Pydantic."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator


class TagItem(BaseModel):
    """One tag and why it fits."""

    tag: str
    reason: str = Field(default="", max_length=300)

    @field_validator("tag")
    @classmethod
    def known_tag(cls, v: str, info: ValidationInfo) -> str:
        """Normalise spacing/case, then reject anything not in the tag list."""
        v = re.sub(r"[\s\-]+", "_", v.strip().lower())
        allowed = (info.context or {}).get("allowed")
        if allowed is not None and v not in allowed:
            raise ValueError(f"unknown tag '{v}'")
        return v


class TagOutput(BaseModel):
    """Full reply."""

    tags: list[TagItem]

    def names(self) -> list[str]:
        """Tag names without duplicates, in order."""
        return list(dict.fromkeys(t.tag for t in self.tags))


class InvalidOutputError(ValueError):
    """The reply was not valid JSON for the schema."""


def json_schema(allowed: list[str], max_tags: int = 15) -> dict:
    """JSON schema for constrained decoding: tag names can only come from the list."""
    item = {
        "type": "object",
        "properties": {"tag": {"enum": list(allowed)}, "reason": {"type": "string"}},
        "required": ["tag", "reason"],
    }
    return {
        "type": "object",
        "properties": {"tags": {"type": "array", "items": item, "maxItems": max_tags}},
        "required": ["tags"],
    }


def _json_part(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise InvalidOutputError("no JSON object in the reply")
    return text[start : end + 1]


def parse_output(text: str, allowed: set[str]) -> TagOutput:
    """Pull the JSON object out of a reply and validate it."""
    try:
        data = json.loads(_json_part(text))
    except json.JSONDecodeError as e:
        raise InvalidOutputError(f"bad JSON: {e.msg}") from e
    try:
        return TagOutput.model_validate(data, context={"allowed": allowed})
    except ValidationError as e:
        msgs = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
        raise InvalidOutputError(msgs) from e

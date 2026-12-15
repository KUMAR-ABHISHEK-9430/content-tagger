"""Build prompts from the versioned files in ``prompts/``."""

from __future__ import annotations

from string import Template

from tagger.common.config import ROOT
from tagger.common.tags import TagSet

RETRY = (
    "That reply was not valid: {error}. Reply again with JSON only, using only tag names "
    "from the list."
)


def load_template(version: str) -> Template:
    """Read ``prompts/<version>.txt``."""
    return Template((ROOT / "prompts" / f"{version}.txt").read_text(encoding="utf-8"))


def tag_block(tags: TagSet) -> str:
    """Tag list grouped by type, one ``name: definition`` per line."""
    lines = []
    for group in ("genre", "theme", "mood", "advisory"):
        lines.append(f"[{group}]")
        lines += [f"{t.name}: {t.definition}" for t in tags.tags if t.group == group]
    return "\n".join(lines)


def example_block(examples: list[dict] | None) -> str:
    """Similar films with their tags (filled from the FAISS index in week 9)."""
    if not examples:
        return ""
    rows = [f"- {e['title']}: {', '.join(e['tags'])}" for e in examples]
    return "\nSimilar films and their tags:\n" + "\n".join(rows) + "\n"


def shorten(plot: str, max_words: int) -> str:
    """Keep the first ``max_words`` words."""
    words = plot.split()
    return plot if len(words) <= max_words else " ".join(words[:max_words]) + " ..."


def render(template: Template, tags: TagSet, plot: str, max_words: int, examples=None) -> str:
    """Fill the template for one film. v1 uses ``$tags``, v2 one block per group."""
    groups = {
        f"{g}_tags": "\n".join(f"{t.name}: {t.definition}" for t in tags.tags if t.group == g)
        for g in ("genre", "theme", "mood", "advisory")
    }
    return template.substitute(
        tags=tag_block(tags),
        examples=example_block(examples),
        plot=shorten(plot, max_words),
        **groups,
    )

"""The tag list from ``config/tags.yaml``."""

from __future__ import annotations

from dataclasses import dataclass

from tagger.common.config import load_yaml

GROUPS = ("genre", "theme", "mood", "advisory")


@dataclass(frozen=True)
class Tag:
    """One tag with its group and definition."""

    name: str
    group: str
    definition: str


@dataclass(frozen=True)
class TagSet:
    """Ordered tag list. The order fixes the label matrix columns."""

    version: int
    tags: tuple[Tag, ...]

    @property
    def names(self) -> list[str]:
        """All tag names in order."""
        return [t.name for t in self.tags]

    def in_group(self, group: str) -> list[str]:
        """Tag names in one group."""
        return [t.name for t in self.tags if t.group == group]

    def group_of(self, name: str) -> str:
        """Group of a tag."""
        return next(t.group for t in self.tags if t.name == name)


def load_tags(raw: dict | None = None) -> TagSet:
    """Build the tag set and check names are unique."""
    raw = raw or load_yaml("tags.yaml")
    tags = []
    for group in GROUPS:
        for item in raw["groups"].get(group, []):
            tags.append(Tag(item["name"], group, item["definition"]))
    names = [t.name for t in tags]
    if len(names) != len(set(names)):
        raise ValueError("duplicate tag names in tags.yaml")
    return TagSet(version=raw["version"], tags=tuple(tags))

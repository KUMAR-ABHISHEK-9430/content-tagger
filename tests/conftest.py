import json

import pandas as pd
import pytest

from tagger.common.config import load_settings

WORDS = [
    "the",
    "hero",
    "travels",
    "far",
    "to",
    "find",
    "a",
    "lost",
    "treasure",
    "while",
    "friends",
    "help",
    "him",
    "on",
    "the",
    "way",
]


def plot(n: int, seed: int) -> str:
    return " ".join(WORDS[(i + seed) % len(WORDS)] for i in range(n)) + f" film{seed}"


GENRES = [
    "comedy", "drama", "romantic comedy", "sci-fi", "western", "horror", "unknown", "war drama"
]  # fmt: skip


@pytest.fixture
def wiki_df():
    rows = []
    for i in range(120):
        rows.append(
            {
                "Release Year": str(1950 + i % 40),
                "Title": f"Film {i}",
                "Origin/Ethnicity": "American",
                "Director": "x",
                "Cast": "y",
                "Genre": GENRES[i % len(GENRES)],
                "Wiki Page": f"https://en.wikipedia.org/wiki/Film_{i}",
                "Plot": plot(60, i),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def tmdb_df():
    kws = [["revenge"], ["friendship", "survival"], ["coming of age"], []]
    rows = []
    for i in range(0, 120, 3):
        rows.append(
            {
                "title": f"Film {i}",
                "original_title": f"Film {i}",
                "release_date": f"{1950 + i % 40 + (1 if i % 2 else 0)}-05-01",
                "genres": "[]",
                "keywords": json.dumps([{"id": 1, "name": k} for k in kws[i % 4]]),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def workspace(tmp_path, wiki_df, tmdb_df):
    raw = tmp_path / "raw"
    raw.mkdir()
    wiki_df.to_csv(raw / "wiki.csv", index=False)
    tmdb_df.to_csv(raw / "tmdb.csv", index=False)
    env = {
        "TAGGER__PATHS__RAW": str(raw),
        "TAGGER__PATHS__PROCESSED": str(tmp_path / "processed"),
        "TAGGER__PATHS__GOLD": str(tmp_path / "gold"),
        "TAGGER__PATHS__MODELS": str(tmp_path / "models"),
        "TAGGER__PATHS__REPORTS": str(tmp_path / "reports"),
        "TAGGER__DATA__WIKI_FILE": "wiki.csv",
        "TAGGER__DATA__TMDB_FILE": "tmdb.csv",
        "TAGGER__GOLD__SIZE": "20",
        "TAGGER__GOLD__DEV_SIZE": "8",
        "TAGGER__GOLD__MIN_PER_TAG": "2",
        "TAGGER__TRACKING__ENABLED": "false",
    }
    return load_settings(environ=env)

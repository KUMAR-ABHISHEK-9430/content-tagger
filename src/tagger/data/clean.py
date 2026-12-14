"""Load and clean the Wikipedia Movie Plots file."""

from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd

WIKI_COLUMNS = {
    "Release Year": "year",
    "Title": "title",
    "Origin/Ethnicity": "origin",
    "Director": "director",
    "Cast": "cast",
    "Genre": "genre_raw",
    "Wiki Page": "wiki_page",
    "Plot": "plot",
}

_ARTICLE_SUFFIX = re.compile(r",\s*(the|a|an)$")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def normalise_title(title: str) -> str:
    """Lowercase, strip accents and punctuation, drop a leading or trailing article."""
    t = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode()
    t = t.lower().strip().replace("&", " and ")
    t = _ARTICLE_SUFFIX.sub("", t)
    t = _NON_ALNUM.sub(" ", t)
    words = t.split()
    if len(words) > 1 and words[0] in {"the", "a", "an"}:
        words = words[1:]
    return " ".join(words)


def make_film_id(title: str, year: int) -> str:
    """Stable id from normalised title and year."""
    key = f"{normalise_title(title)}|{int(year)}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def read_wiki(path) -> pd.DataFrame:
    """Read the raw CSV and rename columns. Fails if an expected column is missing."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(WIKI_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"wiki file is missing columns: {sorted(missing)}")
    df = df.rename(columns=WIKI_COLUMNS)[list(WIKI_COLUMNS.values())]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df


def clean_plots(df: pd.DataFrame, min_words: int = 50) -> tuple[pd.DataFrame, dict]:
    """Drop empty, short and duplicate plots and keep one row per film.

    Returns the cleaned frame and row counts after each step.
    """
    counts = {"raw": len(df)}
    df = df.copy()
    df["plot"] = df["plot"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    df["title"] = df["title"].fillna("").str.strip()
    df = df[(df["plot"] != "") & (df["title"] != "") & df["year"].notna()]
    counts["non_empty"] = len(df)

    df["plot_words"] = df["plot"].str.split().str.len()
    df = df[df["plot_words"] >= min_words]
    counts["min_words"] = len(df)

    df = df.drop_duplicates(subset="plot")
    counts["unique_plot"] = len(df)

    df["year"] = df["year"].astype(int)
    df["title_norm"] = df["title"].map(normalise_title)
    df["film_id"] = [make_film_id(t, y) for t, y in zip(df["title"], df["year"], strict=True)]
    # same film listed twice (e.g. under two origins): keep the longest plot
    df = df.sort_values("plot_words", ascending=False).drop_duplicates("film_id")
    counts["films"] = len(df)
    return df.sort_values(["year", "title"]).reset_index(drop=True), counts

"""Match TMDB films to Wikipedia films by normalised title and year."""

from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz, process

from tagger.data.clean import normalise_title
from tagger.data.genres import parse_json_names

TMDB_COLUMNS = ["title", "original_title", "release_date", "genres", "keywords"]


def read_tmdb(path) -> pd.DataFrame:
    """Read ``tmdb_5000_movies.csv`` with parsed keyword lists."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(TMDB_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"tmdb file is missing columns: {sorted(missing)}")
    df = df[TMDB_COLUMNS].copy()
    df["tmdb_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df = df[df["tmdb_year"].notna()].copy()
    df["tmdb_year"] = df["tmdb_year"].astype(int)
    df["title_norm"] = df["title"].map(normalise_title)
    df["tmdb_keywords"] = df["keywords"].map(parse_json_names)
    df["tmdb_genres"] = df["genres"].map(parse_json_names)
    return df.reset_index(drop=True)


def match_tmdb(
    wiki: pd.DataFrame, tmdb: pd.DataFrame, year_tol: int = 1, threshold: float = 92
) -> pd.DataFrame:
    """Link each TMDB film to at most one wiki film.

    Exact normalised titles are tried first, then fuzzy titles within the year window.
    Fuzzy matches scoring under ``threshold`` (0-100) are dropped.

    Returns one row per match: ``film_id``, ``tmdb_idx``, ``match_type``, ``score``.
    """
    by_year: dict[int, list[tuple[str, str]]] = {}
    for fid, title, year in zip(wiki["film_id"], wiki["title_norm"], wiki["year"], strict=True):
        by_year.setdefault(int(year), []).append((title, fid))

    rows = []
    for idx, title, year in zip(tmdb.index, tmdb["title_norm"], tmdb["tmdb_year"], strict=True):
        candidates = [
            (t, f, abs(y - year))
            for y in range(year - year_tol, year + year_tol + 1)
            for t, f in by_year.get(y, [])
        ]
        if not candidates:
            continue
        exact = [c for c in candidates if c[0] == title]
        if exact:
            best = min(exact, key=lambda c: c[2])
            rows.append((best[1], idx, "exact", 100.0, best[2]))
            continue
        hit = process.extractOne(
            title, [c[0] for c in candidates], scorer=fuzz.ratio, score_cutoff=threshold
        )
        if hit:
            _, score, pos = hit
            rows.append((candidates[pos][1], idx, "fuzzy", float(score), candidates[pos][2]))

    out = pd.DataFrame(rows, columns=["film_id", "tmdb_idx", "match_type", "score", "year_diff"])
    # one wiki film per TMDB film and vice versa: best score, then closest year
    out = out.sort_values(["score", "year_diff"], ascending=[False, True])
    out = out.drop_duplicates("film_id").drop_duplicates("tmdb_idx")
    return out.reset_index(drop=True)

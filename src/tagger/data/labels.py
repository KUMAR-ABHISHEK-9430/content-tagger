"""Silver labels: genres from Wikipedia, themes and advisories from TMDB keywords."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tagger.common.tags import TagSet
from tagger.data.genres import GenreMapper, map_keywords


def add_silver_labels(
    films: pd.DataFrame,
    tmdb: pd.DataFrame,
    matches: pd.DataFrame,
    genre_mapper: GenreMapper,
    keyword_map: dict,
) -> pd.DataFrame:
    """Add ``<group>_tags`` and ``has_<group>`` for genre, theme and advisory.

    A film without a mapped genre or without a TMDB match has *unknown* labels for that
    group, not negative ones, so models must skip it for that group.
    """
    df = films.copy()
    df["genre_tags"] = df["genre_raw"].map(genre_mapper.map)
    df["has_genre"] = df["genre_tags"].str.len() > 0

    m = matches.merge(
        tmdb[["tmdb_keywords"]], left_on="tmdb_idx", right_index=True, how="left"
    ).set_index("film_id")
    df["tmdb_match"] = df["film_id"].map(m["match_type"]).fillna("none")
    kws = df["film_id"].map(m["tmdb_keywords"])
    for group in ("theme", "advisory"):
        gmap = keyword_map.get(group, {})
        df[f"{group}_tags"] = [map_keywords(k, gmap) if isinstance(k, list) else [] for k in kws]
        df[f"has_{group}"] = df["tmdb_match"] != "none"
    return df


def label_matrix(df: pd.DataFrame, tags: TagSet) -> tuple[np.ndarray, np.ndarray]:
    """Label matrix ``Y`` and mask ``M`` (1 where the label is known), both films x tags."""
    names = tags.names
    col = {n: i for i, n in enumerate(names)}
    y = np.zeros((len(df), len(names)), dtype=np.int8)
    mask = np.zeros_like(y)
    for group in ("genre", "theme", "mood", "advisory"):
        tag_col, flag = f"{group}_tags", f"has_{group}"
        if tag_col not in df or flag not in df:
            continue
        idx = [col[n] for n in tags.in_group(group)]
        known = df[flag].to_numpy(bool)
        mask[np.ix_(known, idx)] = 1
        for r, film_tags in enumerate(df[tag_col]):
            if known[r]:
                for t in film_tags:
                    y[r, col[t]] = 1
    return y, mask

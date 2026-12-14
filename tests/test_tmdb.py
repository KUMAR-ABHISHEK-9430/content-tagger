import pandas as pd

from tagger.data.clean import make_film_id, normalise_title
from tagger.data.tmdb import match_tmdb


def films(rows):
    df = pd.DataFrame(rows, columns=["title", "year"])
    df["title_norm"] = df["title"].map(normalise_title)
    df["film_id"] = [make_film_id(t, y) for t, y in zip(df["title"], df["year"], strict=True)]
    return df


def tmdb(rows):
    df = pd.DataFrame(rows, columns=["title", "tmdb_year"])
    df["title_norm"] = df["title"].map(normalise_title)
    return df


def test_exact_match_with_year_tolerance():
    w = films([("The Matrix", 1999), ("Heat", 1995)])
    t = tmdb([("Matrix, The", 2000), ("Heat", 1998)])
    m = match_tmdb(w, t, year_tol=1)
    assert len(m) == 1
    assert m.iloc[0]["match_type"] == "exact"
    assert m.iloc[0]["year_diff"] == 1


def test_fuzzy_threshold():
    w = films([("Spider-Man 2", 2004), ("Alien", 1979)])
    t = tmdb([("Spiderman 2", 2004), ("Aliens", 1986)])
    m = match_tmdb(w, t, threshold=90)
    assert m["match_type"].tolist() == ["fuzzy"]
    assert match_tmdb(w, t, threshold=99.9).empty


def test_one_to_one():
    w = films([("Hamlet", 1990), ("Hamlet", 1991)])
    t = tmdb([("Hamlet", 1990), ("Hamlet", 1991)])
    m = match_tmdb(w, t)
    assert m["film_id"].is_unique and m["tmdb_idx"].is_unique
    assert len(m) == 2

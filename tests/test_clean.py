import pandas as pd
import pytest

from tagger.data.clean import clean_plots, make_film_id, normalise_title, read_wiki


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("The Matrix", "matrix"),
        ("Matrix, The", "matrix"),
        ("Amélie", "amelie"),
        ("Fast & Furious", "fast and furious"),
        ("A", "a"),
        ("  Star Wars: Episode IV  ", "star wars episode iv"),
    ],
)
def test_normalise_title(raw, expected):
    assert normalise_title(raw) == expected


def test_film_id_stable_and_title_insensitive():
    assert make_film_id("The Matrix", 1999) == make_film_id("matrix, the", 1999)
    assert make_film_id("The Matrix", 1999) != make_film_id("The Matrix", 2003)
    assert len(make_film_id("x", 2000)) == 12


def test_clean_drops_short_empty_and_duplicates():
    long = " ".join(["word"] * 60)
    df = pd.DataFrame(
        {
            "title": ["A", "B", "C", "D", "E", "E"],
            "year": [2000, 2000, 2000, 2000, 2001, 2001],
            "plot": [long, long, "too short", "", long + " x", long + " x y z"],
            "genre_raw": [""] * 6,
            "origin": ["American", "British", "American", "American", "American", "Bollywood"],
        }
    )
    out, counts = clean_plots(df, min_words=50)
    assert counts == {"raw": 6, "non_empty": 5, "min_words": 4, "unique_plot": 3, "films": 2}
    # E appears twice with different plots: the longer one is kept
    assert out.loc[out["title"] == "E", "plot"].item().endswith("x y z")
    assert out["film_id"].is_unique


def test_read_wiki_checks_columns(tmp_path, wiki_df):
    p = tmp_path / "w.csv"
    wiki_df.drop(columns="Genre").to_csv(p, index=False)
    with pytest.raises(ValueError, match="Genre"):
        read_wiki(p)
    wiki_df.to_csv(p, index=False)
    assert {"film_id"} - set(read_wiki(p).columns) == {"film_id"}

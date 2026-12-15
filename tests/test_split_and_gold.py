import pandas as pd

from tagger.data.gold import (
    append_label,
    gold_frame,
    load_labels,
    parse_selection,
    sample_gold,
    split_gold,
)
from tagger.data.split import split_films


def make_films(n=200):
    genres = [["drama"], ["comedy"], ["drama", "romance"], ["western"], ["horror"]]
    rare = {7: ["revenge"], 50: ["revenge"], 90: ["revenge"]}
    return pd.DataFrame(
        {
            "film_id": [f"f{i:03d}" for i in range(n)],
            "genre_tags": [genres[i % 5] if i % 40 else ["war"] for i in range(n)],
            "theme_tags": [rare.get(i, []) for i in range(n)],
            "has_genre": True,
        }
    )


def test_split_is_seeded_and_excludes_gold():
    df = make_films()
    gold = {"f000", "f001"}
    a = split_films(df, gold, seed=1)
    b = split_films(df.sample(frac=1, random_state=3), gold, seed=1).sort_index()
    assert (a == b).all()
    assert set(a[df["film_id"].isin(gold)]) == {"gold"}
    counts = a.value_counts()
    assert counts["train"] == 158 and counts["val"] == 20


def test_gold_sampling_covers_rare_tags():
    df = make_films()
    g = sample_gold(df, ["genre_tags", "theme_tags"], size=30, min_per_tag=3, seed=0)
    assert len(g) == 30 and g["film_id"].is_unique
    tags = [t for col in ("genre_tags", "theme_tags") for ts in g[col] for t in ts]
    assert tags.count("revenge") == 3
    assert tags.count("war") >= 3


def test_gold_split_sizes_and_rare_tag_in_both():
    df = make_films()
    g = sample_gold(df, ["genre_tags", "theme_tags"], size=30, min_per_tag=3, seed=0)
    s = split_gold(g, ["genre_tags", "theme_tags"], dev_size=10, seed=0)
    assert s.value_counts().to_dict() == {"gold_test": 20, "gold_dev": 10}
    rev = g["theme_tags"].map(lambda ts: "revenge" in ts)
    assert set(s[rev]) == {"gold_dev", "gold_test"}


def test_parse_selection():
    assert parse_selection("3 1,1", 5) == [0, 2]
    assert parse_selection("", 5) == []
    assert parse_selection("6", 5) is None
    assert parse_selection("x", 5) is None


def test_label_store_roundtrip(tmp_path):
    p = tmp_path / "labels.jsonl"
    append_label(p, "f1", ["drama"], "me")
    append_label(p, "f1", ["comedy", "drama"], "me")
    append_label(p, "f2", [], "me")
    labels = load_labels(p)
    assert labels["f1"]["tags"] == ["comedy", "drama"]
    cand = pd.DataFrame({"film_id": ["f1", "f2", "f3"]})
    assert gold_frame(cand, labels)["film_id"].tolist() == ["f1", "f2"]


def test_drafts_until_reviewed(tmp_path):
    from tagger.data.gold import count_drafts

    p = tmp_path / "labels.jsonl"
    append_label(p, "f1", ["drama"], "draft", reviewed=False)
    append_label(p, "f2", ["comedy"], "draft", reviewed=False)
    assert count_drafts(load_labels(p)) == 2
    append_label(p, "f1", ["drama"], "me")
    assert count_drafts(load_labels(p)) == 1

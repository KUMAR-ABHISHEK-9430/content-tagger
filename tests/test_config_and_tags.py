from tagger.common.config import load_settings, load_yaml
from tagger.common.tags import load_tags
from tagger.data.genres import check_targets


def test_env_override():
    s = load_settings(environ={"TAGGER__DATA__MIN_PLOT_WORDS": "80", "TAGGER__AWS__BUCKET": "b"})
    assert s["data"]["min_plot_words"] == 80
    assert s["aws"]["bucket"] == "b"
    assert s["seed"] == 42


def test_tag_list_shape():
    tags = load_tags()
    assert 35 <= len(tags.names) <= 45
    assert len(tags.in_group("advisory")) == 5
    assert all(t.definition for t in tags.tags)


def test_maps_only_use_known_tags():
    tags = load_tags()
    gm = load_yaml("genre_map.yaml")
    check_targets({**gm["phrases"], **gm["tokens"]}, set(tags.in_group("genre")))
    km = load_yaml("keyword_map.yaml")
    check_targets(km["theme"], set(tags.in_group("theme")))
    check_targets(km["advisory"], set(tags.in_group("advisory")))

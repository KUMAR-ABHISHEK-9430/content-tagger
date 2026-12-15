import pytest

from tagger.common.config import load_yaml
from tagger.common.tags import load_tags
from tagger.data.genres import GenreMapper, check_targets, map_keywords, parse_json_names


@pytest.fixture
def mapper():
    return GenreMapper(load_yaml("genre_map.yaml"), known_tags=load_tags().in_group("genre"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("comedy-drama", ["comedy", "drama"]),
        ("romantic comedy", ["comedy", "romance"]),
        ("Sci-Fi", ["science_fiction"]),
        ("crime, thriller", ["crime", "thriller"]),
        ("action/adventure", ["action", "adventure"]),
        ("war drama", ["drama", "war"]),
        ("comedy and horror", ["comedy", "horror"]),
        ("science-fiction film", ["science_fiction"]),
        ("world war ii drama", ["drama", "war"]),
        ("kung fu", ["action"]),
        ("rom-com", ["comedy", "romance"]),
        ("tokusatsu kaiju", ["action", "science_fiction"]),
        ("romantic comedy drama", ["comedy", "drama", "romance"]),
        ("children's", ["family"]),
        ("wuxia", ["action", "fantasy"]),
        ("comedy (live action)", ["comedy"]),
        ("national board of review", []),
        ("unknown", []),
        ("", []),
        (None, []),
    ],
)
def test_genre_mapping(mapper, raw, expected):
    assert mapper.map(raw) == expected


def test_unmapped_words_are_counted(mapper):
    mapper.map("zorbaflux comedy")
    assert mapper.unmapped["zorbaflux"] == 1
    assert "comedy" not in mapper.unmapped


def test_unknown_target_fails():
    with pytest.raises(ValueError, match="nonsense"):
        check_targets({"x": ["nonsense"]}, {"drama"})


def test_keywords():
    kws = parse_json_names('[{"id": 1, "name": "Revenge"}, {"id": 2, "name": "dog"}]')
    assert kws == ["revenge", "dog"]
    km = load_yaml("keyword_map.yaml")
    assert map_keywords(kws, km["theme"]) == ["revenge"]
    assert map_keywords(["murder", "drug"], km["advisory"]) == ["substance_use", "violence"]
    assert parse_json_names("not json") == []
    assert parse_json_names(None) == []

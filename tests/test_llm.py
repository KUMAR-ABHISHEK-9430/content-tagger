import json

import pytest

from tagger.common.tags import load_tags
from tagger.llm.backends import Bedrock, Reply, make_backend
from tagger.llm.client import LLMTagger, call_cost, total_cost
from tagger.llm.prompt import load_template, render, shorten
from tagger.llm.schema import InvalidOutputError, parse_output

ALLOWED = set(load_tags().names)


class FakeBackend:
    kind = "fake"
    model_id = "fake-1"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, max_tokens=384):
        self.seen.append(list(messages))
        return Reply(self.replies.pop(0), 100, 20, 0.5)


def test_parse_plain_json():
    out = parse_output('{"tags": [{"tag": "drama", "reason": "sad"}]}', ALLOWED)
    assert out.names() == ["drama"]


def test_parse_strips_fences_think_and_normalises_names():
    text = (
        "<think>hmm {not json}</think>```json\n"
        '{"tags": [{"tag": "Science Fiction"}, {"tag": "coming-of-age"}, {"tag": "drama"},'
        ' {"tag": "drama"}]}\n```'
    )
    assert parse_output(text, ALLOWED).names() == ["science_fiction", "coming_of_age", "drama"]


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        '{"tags": [{"tag": "drama"}',
        '{"labels": ["drama"]}',
        '{"tags": [{"tag": "mystery"}]}',
    ],
)
def test_parse_rejects_bad_output(text):
    with pytest.raises(InvalidOutputError):
        parse_output(text, ALLOWED)


def test_prompt_has_every_tag_and_the_plot():
    tags = load_tags()
    text = render(load_template("tagger_v1"), tags, "A cowboy rides into town.", 400)
    assert all(n in text for n in tags.names)
    assert "A cowboy rides into town." in text
    assert "Similar films" not in text
    with_ex = render(
        load_template("tagger_v1"), tags, "x", 400, [{"title": "Shane", "tags": ["western"]}]
    )
    assert "Shane: western" in with_ex


def test_shorten():
    assert shorten("a b c", 5) == "a b c"
    assert shorten("a b c d e f", 3) == "a b c ..."


def test_tagger_retries_once_then_succeeds(tmp_path):
    backend = FakeBackend(['{"tags": [{"tag": "mystery"}]}', '{"tags": [{"tag": "crime"}]}'])
    tagger = LLMTagger(backend, load_tags(), "tagger_v1", tmp_path / "calls.jsonl")
    res = tagger.tag("f1", "A detective hunts a killer.")
    assert res.valid and res.tags == ["crime"] and res.attempts == 2
    assert res.input_tokens == 200
    retry_msgs = backend.seen[1]
    assert retry_msgs[1]["role"] == "assistant" and "mystery" in retry_msgs[2]["content"]
    log = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r["valid"] for r in log] == [False, True]
    assert log[0]["prompt_version"] == "tagger_v1"


def test_tagger_records_failure_after_two_bad_replies(tmp_path):
    backend = FakeBackend(["nope", "still nope"])
    tagger = LLMTagger(backend, load_tags(), "tagger_v1", tmp_path / "calls.jsonl")
    res = tagger.tag("f1", "plot")
    assert not res.valid and res.tags == [] and res.attempts == 2 and res.error


def test_cost(tmp_path):
    prices = {"price_in_per_1k": 0.1, "price_out_per_1k": 0.4}
    assert call_cost(1000, 500, prices) == pytest.approx(0.3)
    assert call_cost(1000, 500, {"price_in_per_1k": None}) == 0.0
    backend = FakeBackend(['{"tags": []}'])
    LLMTagger(backend, load_tags(), "tagger_v1", tmp_path / "c.jsonl", prices=prices).tag("f", "p")
    tot = total_cost(tmp_path / "c.jsonl")
    assert tot["calls"] == 1 and tot["cost_usd"] == pytest.approx(0.018)


def test_bedrock_backend_with_stub_client():
    class Stub:
        def converse(self, **kw):
            assert kw["messages"][0]["content"][0]["text"] == "hi"
            return {
                "output": {"message": {"content": [{"text": '{"tags": []}'}]}},
                "usage": {"inputTokens": 5, "outputTokens": 3},
            }

    r = Bedrock("m", client=Stub()).chat([{"role": "user", "content": "hi"}])
    assert r.text == '{"tags": []}' and r.input_tokens == 5


def test_make_backend_kinds():
    assert make_backend({"kind": "local", "model": "x"}).kind == "local"
    with pytest.raises(ValueError):
        make_backend({"kind": "nope", "model": "x"})


class BatchBackend(FakeBackend):
    def chat_batch(self, convs, max_tokens=384):
        return [self.chat(c, max_tokens) for c in convs]


def test_tag_many_retries_only_the_bad_ones(tmp_path):
    backend = BatchBackend(['{"tags": [{"tag": "drama"}]}', "oops", '{"tags": [{"tag": "war"}]}'])
    tagger = LLMTagger(backend, load_tags(), "tagger_v2", tmp_path / "c.jsonl")
    res = tagger.tag_many([("a", "plot a", None), ("b", "plot b", None)])
    assert [r.tags for r in res] == [["drama"], ["war"]]
    assert [r.attempts for r in res] == [1, 2]
    assert len(backend.seen) == 3


def test_prompt_v2_lists_groups_without_brackets():
    tags = load_tags()
    text = render(load_template("tagger_v2"), tags, "plot", 400)
    assert "Mood tags:\ndark:" in text and "[mood]" not in text
    assert all(n in text for n in tags.names)


def test_json_schema_limits_tags_to_the_list():
    from tagger.llm.schema import json_schema

    s = json_schema(["drama", "war"])
    assert s["properties"]["tags"]["items"]["properties"]["tag"]["enum"] == ["drama", "war"]

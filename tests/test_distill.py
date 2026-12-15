import json

import numpy as np
import pandas as pd

from tagger.common.tags import load_tags
from tagger.data import prepare
from tagger.data.load import apply_teacher
from tagger.llm import distill
from tagger.llm.backends import Reply


class TeacherBackend:
    kind = "fake"
    model_id = "teacher-1"

    def __init__(self):
        self.calls = 0

    def chat_batch(self, convs, max_tokens=384):
        self.calls += len(convs)
        text = '{"tags": [{"tag": "drama", "reason": "x"}, {"tag": "dark", "reason": "y"}]}'
        return [Reply(text, 10, 5, 0.1) for _ in convs]


def test_apply_teacher():
    tags = load_tags()
    i = {n: k for k, n in enumerate(tags.names)}
    df = pd.DataFrame({"film_id": ["a", "b", "c"]})
    Y = np.zeros((3, len(tags.names)), dtype=np.int8)
    M = np.zeros_like(Y)
    Y[0, i["comedy"]] = 1
    M[0, [i[n] for n in tags.in_group("genre")]] = 1  # a has silver genres
    teacher = {"a": ["drama", "dark"], "b": ["war", "revenge"]}
    Y2, M2 = apply_teacher(df, Y, M, tags, teacher)
    assert Y2[0, i["comedy"]] == 1 and Y2[0, i["drama"]] == 0  # silver genre kept
    assert Y2[0, i["dark"]] == 1 and M2[0, i["dark"]] == 1
    assert Y2[1, i["war"]] == 1 and M2[1, i["war"]] == 1  # no silver genre: teacher's
    assert M2[2].sum() == 0  # untouched film
    assert M[0, i["dark"]] == 0  # inputs not modified


def test_distill_resumes(workspace):
    workspace["llm"]["backends"]["teacher"]["kind"] = "local"
    prepare.run(workspace)
    b = TeacherBackend()
    out = distill.distill(workspace, "teacher", "train", n=10, chunk=4, backend=b)
    assert out["picked"] == 10 and out["valid_total"] == 10 and b.calls == 10
    b2 = TeacherBackend()
    distill.distill(workspace, "teacher", "train", n=12, chunk=4, backend=b2)
    assert b2.calls == 2
    labels = distill.load_distilled(distill.distill_path(workspace, "teacher"))
    assert len(labels) == 12 and all(v == ["drama", "dark"] for v in labels.values())
    first = json.loads(distill.distill_path(workspace, "teacher").read_text().splitlines()[0])
    assert first["model"] == "teacher-1" and first["prompt_version"] == "tagger_v2"

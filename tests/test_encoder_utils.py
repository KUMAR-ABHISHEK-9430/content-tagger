import numpy as np
import pytest

from tagger.evaluate.thresholds import tune_thresholds
from tagger.models.encoder import pos_weights, run_config, trained_tags, truncate


def test_truncate():
    ids = list(range(10))
    assert truncate(ids, 20, "head") == ids
    assert truncate(ids, 4, "head") == [0, 1, 2, 3]
    assert truncate(ids, 5, "head_tail", head=2) == [0, 1, 7, 8, 9]
    with pytest.raises(ValueError):
        truncate(ids, 4, "middle")


def test_pos_weights_use_known_cells_only():
    Y = np.array([[1, 0], [0, 0], [0, 0], [0, 1]])
    M = np.array([[1, 0], [1, 0], [1, 1], [1, 1]])
    w = pos_weights(Y, M, cap=30)
    assert w[0] == pytest.approx(3.0) and w[1] == pytest.approx(1.0)
    assert pos_weights(np.array([[1]] + [[0]] * 99), np.ones((100, 1)), cap=10)[0] == 10


def test_trained_tags():
    Y = np.array([[1, 0]] * 5 + [[0, 0]] * 5)
    M = np.ones_like(Y)
    assert trained_tags(Y, M, ["a", "b"]) == ["a"]


def test_run_config_merges_run_settings():
    settings = {"encoder": {"lr": 1, "batch_size": 8, "runs": {"r": {"batch_size": 4}}}}
    cfg = run_config(settings, "r")
    assert cfg["batch_size"] == 4 and cfg["lr"] == 1 and cfg["run"] == "r"
    with pytest.raises(SystemExit):
        run_config(settings, "missing")


def test_tune_thresholds():
    proba = np.array([[0.9, 0.1], [0.7, 0.2], [0.2, 0.3], [0.1, 0.4]])
    Y = np.array([[1, 0], [1, 0], [0, 0], [0, 0]])
    th = tune_thresholds(proba, Y, np.ones_like(Y), ["a", "b"], {"a", "b"})
    assert 0.2 < th["a"] <= 0.7
    assert th["b"] == 0.5


def test_masked_bce_ignores_unknown_cells():
    torch = pytest.importorskip("torch")
    from tagger.models.encoder import masked_bce

    logits = torch.tensor([[2.0, -1.0]])
    y = torch.tensor([[1.0, 1.0]])
    pw = torch.ones(2)
    only_first = masked_bce(logits, y, torch.tensor([[1.0, 0.0]]), pw)
    assert only_first.item() == pytest.approx(torch.nn.functional.softplus(-logits[0, 0]).item())

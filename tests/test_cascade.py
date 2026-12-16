import json

import numpy as np
import pandas as pd
import pytest

from tagger import cascade
from tagger.common.config import resolve
from tagger.common.tags import load_tags
from tagger.data import prepare
from tagger.data.gold import append_label
from tagger.evaluate.predictions import save_predictions


def test_route_and_combine():
    proba = np.array([[0.1, 0.9], [0.5, np.nan], [0.02, 0.97]])
    routed = cascade.route(proba, 0.2, 0.8)
    assert routed.tolist() == [False, True, False]
    assert not cascade.route(proba, 0.2, 0.8, min_uncertain=2).any()
    first = np.array([[1, 0], [0, 0], [1, 1]], bool)
    llm = np.array([[0, 1], [1, 1], [0, 0]], bool)
    assert cascade.combine(first, llm, routed).tolist() == [[1, 0], [1, 1], [1, 1]]
    cells = cascade.uncertain(proba, 0.2, 0.8)
    assert cascade.combine(first, llm, routed, cells).tolist() == [[1, 0], [1, 0], [1, 1]]


def test_cost_per_1k():
    prices = {"price_in_per_1k": 0.001, "price_out_per_1k": 0.002}
    assert cascade.cost_per_1k(0.5, 1000, 500, prices) == pytest.approx(1.0)
    assert cascade.cost_per_1k(0.0, 1000, 500, prices) == 0


def test_choose_takes_cheapest_within_tolerance():
    table = pd.DataFrame(
        {
            "low": [None, 0.2, 0.0],
            "high": [None, 0.8, 1.0],
            "macro_f1": [0.50, 0.595, 0.60],
            "cost_per_1k_usd": [0.0, 0.1, 0.3],
        }
    )
    assert cascade.choose(table, 0.01)["low"] == 0.2
    assert cascade.choose(table, 0.2)["cost_per_1k_usd"] == 0.0
    assert len(cascade.frontier(table)) == 3


def test_sweep_writes_table_figure_and_summary(workspace):
    prepare.run(workspace)
    tags = load_tags()
    gold_dir = resolve(workspace["paths"]["gold"])
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    dev = cand[cand["split"] == "gold_dev"]
    for _, row in dev.iterrows():
        append_label(gold_dir / "gold_labels.jsonl", row["film_id"], ["drama", "war"], "t")

    ids = dev["film_id"].tolist()
    n = len(ids)
    i = {t: k for k, t in enumerate(tags.names)}
    rng = np.random.default_rng(0)
    proba = rng.uniform(0, 1, (n, len(tags.names))).astype(np.float32)
    first = proba > 0.5
    llm = np.zeros_like(first)
    llm[:, [i["drama"], i["war"]]] = True
    save_predictions(workspace, "first", "gold_dev", ids, first, tags.names, tags.names, proba)
    meta = {"n_films": n, "input_tokens": 1000 * n, "output_tokens": 100 * n}
    save_predictions(workspace, "llm_x", "gold_dev", ids, llm, tags.names, tags.names, None, meta)

    out = cascade.run_sweep(workspace, "first", "llm_x")
    reports = resolve(workspace["paths"]["reports"])
    table = pd.read_csv(reports / "metrics" / "cascade_sweep_gold_dev.csv")
    n_grid = len(cascade.LOWS) * len(cascade.HIGHS) * len(cascade.MIN_UNCERTAIN) * 2
    assert len(table) == n_grid + 2
    assert out["llm_only"]["macro_f1"] == 1.0 and out["llm_only"]["routed_share"] == 1.0
    assert out["first_stage_only"]["cost_per_1k_usd"] == 0
    assert out["first_stage_only"]["low"] is None
    assert (reports / "figures" / "cost_vs_f1.png").exists()
    saved = json.loads((reports / "metrics" / "cascade_gold_dev.json").read_text())
    assert saved["chosen"]["macro_f1"] >= 1.0 - workspace["cascade"]["tolerance"]

    final = cascade.final_score(workspace, "first", "llm_x", "gold_dev")["results"]
    assert set(final) == {"first_stage_only", "llm_only", "served_band", "gold_dev_pick"}
    assert final["gold_dev_pick"]["macro_f1"] == saved["chosen"]["macro_f1"]
    assert final["llm_only"]["macro_f1"] == 1.0


def test_gold_test_needs_final():
    with pytest.raises(SystemExit):
        cascade.main(["sweep", "--split", "gold_test"])
    with pytest.raises(SystemExit):
        cascade.main(["score", "--split", "gold_test"])

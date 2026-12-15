import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tagger.common.config import resolve  # noqa: E402
from tagger.common.tags import load_tags  # noqa: E402
from tagger.data import prepare  # noqa: E402
from tagger.data.gold import append_label  # noqa: E402
from tagger.models.export import export, onnx_dir  # noqa: E402
from tagger.serve.onnx_model import OnnxEncoder  # noqa: E402


def tiny_model(folder, n_labels):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        ModernBertConfig,
        ModernBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    words = [
        "the",
        "hero",
        "travels",
        "far",
        "to",
        "find",
        "a",
        "lost",
        "treasure",
        "while",
        "friends",
        "help",
        "him",
        "on",
        "way",
    ]
    vocab = {
        w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *dict.fromkeys(words)])
    }
    vocab.update({f"film{i}": len(vocab) + i for i in range(200)})
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    cfg = ModernBertConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=2, max_position_embeddings=128, pad_token_id=0, cls_token_id=2,
        sep_token_id=3, bos_token_id=2, eos_token_id=3, num_labels=n_labels,
        problem_type="multi_label_classification", global_attn_every_n_layers=2,
        local_attention=8,
    )  # fmt: skip
    torch.manual_seed(0)
    ModernBertForSequenceClassification(cfg).save_pretrained(folder)
    tok.save_pretrained(folder)


def test_export_matches_torch(workspace):
    prepare.run(workspace)
    gold_dir = resolve(workspace["paths"]["gold"])
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    for _, row in cand[cand["split"] == "gold_dev"].iterrows():
        append_label(gold_dir / "gold_labels.jsonl", row["film_id"], ["drama"], "t")

    tags = load_tags()
    run = "modernbert_teacher"
    workspace["encoder"]["runs"][run].update(max_length=48, head_tokens=8)
    mdir = resolve(workspace["paths"]["models"]) / "encoder" / run
    tiny_model(mdir, len(tags.names))
    covered = tags.names[:30]
    saved = {"thresholds": {n: 0.5 for n in covered}, "covered": covered}
    (mdir / "tagger.json").write_text(json.dumps(saved))

    rep = export(workspace, run, int8=False)
    assert rep["max_abs_diff"] < 1e-4 and rep["tag_agreement"] == 1.0
    onx = OnnxEncoder(onnx_dir(workspace, run))
    p = onx.predict_proba(["the hero travels far " * 20, "a lost treasure"])
    assert p.shape == (2, len(tags.names)) and np.isnan(p[:, -1]).all()
    assert len(onx.encode("the hero " * 100)) == 48

    rep8 = export(workspace, run, int8=True)
    assert rep8["tag_agreement"] > 0.9

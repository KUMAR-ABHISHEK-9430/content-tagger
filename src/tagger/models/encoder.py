"""Fine-tuned transformer encoder (DistilBERT, DeBERTa, ...) with a multi-label head.

    python -m tagger.models.encoder train --run distilbert_head --max-train 2000
    python -m tagger.models.encoder score --run distilbert_head --split gold_dev

Runs are defined under ``encoder.runs`` in settings. Plots are long, so each run picks a
truncation: ``head`` keeps the first tokens, ``head_tail`` keeps the start and the end.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from tagger.common.config import load_settings, resolve
from tagger.common.tags import load_tags
from tagger.common.tracking import log_run
from tagger.data.load import apply_teacher, load_split
from tagger.evaluate.metrics import f1_scores
from tagger.evaluate.predictions import save_predictions
from tagger.evaluate.thresholds import tune_thresholds

log = logging.getLogger(__name__)


def truncate(ids: list[int], max_tokens: int, strategy: str, head: int = 128) -> list[int]:
    """Cut a token list to ``max_tokens`` (special tokens not included)."""
    if len(ids) <= max_tokens:
        return ids
    if strategy == "head":
        return ids[:max_tokens]
    if strategy == "head_tail":
        return ids[:head] + ids[-(max_tokens - head) :]
    raise ValueError(f"unknown truncation: {strategy}")


def pos_weights(Y: np.ndarray, mask: np.ndarray, cap: float = 30.0) -> np.ndarray:
    """neg/pos ratio per tag over known cells, between 1 and ``cap``."""
    known = mask.astype(bool)
    pos = (Y.astype(bool) & known).sum(0)
    neg = (~Y.astype(bool) & known).sum(0)
    w = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
    return np.clip(w, 1.0, cap).astype(np.float32)


def trained_tags(Y: np.ndarray, mask: np.ndarray, names: list[str], min_pos: int = 5) -> list[str]:
    """Tags with enough known positives and negatives to learn from."""
    known = mask.astype(bool)
    pos = (Y.astype(bool) & known).sum(0)
    neg = (~Y.astype(bool) & known).sum(0)
    return [n for n, p, q in zip(names, pos, neg, strict=True) if p >= min_pos and q >= min_pos]


def masked_bce(logits, y, mask, pos_weight):
    """BCE averaged over cells whose label is known."""
    from torch.nn.functional import binary_cross_entropy_with_logits as bce

    loss = bce(logits, y, pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def run_config(settings: dict, run: str) -> dict:
    """Shared encoder settings overlaid with one run's settings."""
    cfg = dict(settings["encoder"])
    runs = cfg.pop("runs")
    if run not in runs:
        raise SystemExit(f"unknown run {run}; pick one of {sorted(runs)}")
    return {**cfg, **runs[run], "run": run}


class Encoder:
    """Tokenizer + model + thresholds for one run."""

    def __init__(self, cfg: dict, n_labels: int, model_dir: Path | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from tagger.common.device import fp16_ok, pick_device

        self.cfg = cfg
        self.device = pick_device(cfg.get("device", "auto"))
        self.fp16 = fp16_ok(self.device)
        src = str(model_dir) if model_dir else cfg["checkpoint"]
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            src,
            num_labels=n_labels,
            problem_type="multi_label_classification",
            dtype=torch.float32,  # some checkpoints ship fp16 weights; autocast does the fp16 part
            ignore_mismatched_sizes=model_dir is None,
        ).to(self.device)
        self.torch = torch
        cls, sep = self.tok.cls_token_id, self.tok.sep_token_id
        self.start = [] if cls is None else [cls]
        self.end = [] if sep is None else [sep]

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Token ids with truncation and special tokens."""
        ids = self.tok(texts, add_special_tokens=False, truncation=False)["input_ids"]
        n = self.cfg["max_length"] - len(self.start) - len(self.end)
        how, head = self.cfg["truncation"], self.cfg["head_tokens"]
        return [self.start + truncate(x, n, how, head) + self.end for x in ids]

    def _batch(self, seqs: list[list[int]]):
        torch = self.torch
        width = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id or 0
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        return ids.to(self.device), att.to(self.device)

    def _logits(self, ids, att):
        with self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.fp16):
            return self.model(input_ids=ids, attention_mask=att).logits.float()

    def fit(self, seqs, Y: np.ndarray, M: np.ndarray, pw: np.ndarray) -> list[float]:
        """Train for ``epochs``; returns the mean loss per epoch."""
        from tqdm.auto import tqdm
        from transformers import get_linear_schedule_with_warmup

        torch, cfg = self.torch, self.cfg
        bs, accum = cfg["batch_size"], cfg["grad_accum"]
        steps = int(np.ceil(len(seqs) / bs / accum)) * cfg["epochs"]
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg["lr"], weight_decay=0.01)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=self.fp16)
        pw_t = torch.tensor(pw, device=self.device)
        rng = np.random.default_rng(cfg.get("seed", 42))
        history = []

        self.model.train()
        for epoch in range(cfg["epochs"]):
            order, losses = rng.permutation(len(seqs)), []
            bar = tqdm(range(0, len(order), bs), desc=f"epoch {epoch + 1}")
            for k, i in enumerate(bar):
                idx = order[i : i + bs]
                ids, att = self._batch([seqs[j] for j in idx])
                y = torch.tensor(Y[idx], dtype=torch.float32, device=self.device)
                m = torch.tensor(M[idx], dtype=torch.float32, device=self.device)
                loss = masked_bce(self._logits(ids, att), y, m, pw_t) / accum
                scaler.scale(loss).backward()
                if (k + 1) % accum == 0 or i + bs >= len(order):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                losses.append(loss.item() * accum)
                if k % 50 == 0:
                    bar.set_postfix(loss=f"{np.mean(losses[-200:]):.4f}")
            history.append(float(np.mean(losses)))
            log.info("epoch %d mean loss %.4f", epoch + 1, history[-1])
        return history

    def predict_proba(self, seqs) -> np.ndarray:
        """Sigmoid scores, one row per film."""
        torch, bs = self.torch, self.cfg["eval_batch_size"]
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(seqs), bs):
                ids, att = self._batch(seqs[i : i + bs])
                out.append(torch.sigmoid(self._logits(ids, att)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def save(self, path: Path, extra: dict) -> None:
        """Weights, tokenizer and a JSON with thresholds and settings."""
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "tagger.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")


def _model_dir(settings: dict, run: str) -> Path:
    return resolve(settings["paths"]["models"]) / "encoder" / run


def _subset(df, Y, M, n: int | None, seed: int):
    if not n or n >= len(df):
        return df, Y, M
    idx = np.sort(np.random.default_rng(seed).choice(len(df), n, replace=False))
    return df.iloc[idx].reset_index(drop=True), Y[idx], M[idx]


def _predict(proba: np.ndarray, names: list[str], th: dict, covered: list[str]) -> np.ndarray:
    t = np.array([th.get(n, 0.5) for n in names])
    keep = np.array([n in covered for n in names])
    return (proba >= t) & keep


def train(settings: dict, run: str, max_train: int | None = None) -> dict:
    """Fine-tune on ``train``, tune thresholds on ``val``, save the model and val scores."""
    cfg, tags = run_config(settings, run), load_tags()
    tr, Ytr, Mtr = load_split(settings, "train", tags)
    va, Yva, Mva = load_split(settings, "val", tags)
    if cfg.get("teacher"):
        from tagger.llm.distill import distill_path, load_distilled

        teacher = load_distilled(distill_path(settings, cfg["teacher"]))
        if not teacher:
            raise SystemExit(f"no labels from teacher {cfg['teacher']}; run tagger.llm.distill")
        Ytr, Mtr = apply_teacher(tr, Ytr, Mtr, tags, teacher)
        Yva, Mva = apply_teacher(va, Yva, Mva, tags, teacher)
        log.info(
            "teacher labels: %d train, %d val films",
            tr["film_id"].isin(teacher).sum(),
            va["film_id"].isin(teacher).sum(),
        )
    tr, Ytr, Mtr = _subset(tr, Ytr, Mtr, max_train, settings["seed"])
    if max_train:
        va, Yva, Mva = _subset(va, Yva, Mva, max(500, max_train // 4), settings["seed"])
    covered = trained_tags(Ytr, Mtr, tags.names)
    Mtr = Mtr * np.array([n in covered for n in tags.names], dtype=Mtr.dtype)

    enc = Encoder(cfg, len(tags.names))
    log.info("%s on %s, fp16=%s, %d films", cfg["checkpoint"], enc.device, enc.fp16, len(tr))
    t0 = time.time()
    seqs_tr, seqs_va = enc.encode(tr["plot"].tolist()), enc.encode(va["plot"].tolist())
    history = enc.fit(seqs_tr, Ytr, Mtr, pos_weights(Ytr, Mtr, cfg["max_pos_weight"]))
    minutes = (time.time() - t0) / 60

    proba = enc.predict_proba(seqs_va)
    th = tune_thresholds(proba, Yva, Mva, tags.names, set(covered))
    cols = [tags.names.index(n) for n in covered]
    pred = _predict(proba, tags.names, th, covered)
    scores = f1_scores(Yva[:, cols], pred[:, cols], covered, Mva[:, cols])
    scores.update(thresholds=th, train_minutes=round(minutes, 1), loss_per_epoch=history)

    keys = ("checkpoint", "truncation", "max_length", "epochs", "lr", "batch_size", "grad_accum")
    params = {k: cfg[k] for k in keys} | {"n_train": len(tr), "fp16": enc.fp16}
    params["teacher"] = cfg.get("teacher", "none")
    enc.save(_model_dir(settings, run), {"thresholds": th, "covered": covered, **params})
    path = _write(settings, f"{run}_val.json", scores)
    metrics = {"val": scores, "train_minutes": minutes, "final_loss": history[-1]}
    log_run(settings, f"{run}-train", params, metrics, [path], {"model": run})
    return scores


def score(settings: dict, run: str, split: str) -> dict:
    """Score a saved run on a split, over the tags it was trained on."""
    cfg, tags = run_config(settings, run), load_tags()
    mdir = _model_dir(settings, run)
    saved = json.loads((mdir / "tagger.json").read_text(encoding="utf-8"))
    enc = Encoder(cfg, len(tags.names), model_dir=mdir)
    df, Y, M = load_split(settings, split, tags)
    proba = enc.predict_proba(enc.encode(df["plot"].tolist()))
    covered = saved["covered"]
    pred = _predict(proba, tags.names, saved["thresholds"], covered)
    cols = [tags.names.index(n) for n in covered]
    scores = f1_scores(Y[:, cols], pred[:, cols], covered, M[:, cols])
    scores["n_films"] = len(df)
    scores["n_draft_labels"] = df.attrs.get("n_draft_labels", 0)
    scores["untrained_tags"] = [n for n in tags.names if n not in covered]
    path = _write(settings, f"{run}_{split}.json", scores)
    ids = df["film_id"].tolist()
    save_predictions(settings, run, split, ids, pred, tags.names, covered, proba)
    log_run(settings, f"{run}-{split}", {"split": split}, {split: scores}, [path], {"model": run})
    return scores


def _write(settings: dict, name: str, obj: dict) -> Path:
    out = resolve(settings["paths"]["reports"]) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return out / name


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Fine-tune or score an encoder run.")
    sub = p.add_subparsers(dest="cmd", required=True)
    tp = sub.add_parser("train")
    tp.add_argument("--run", required=True)
    tp.add_argument("--max-train", type=int, help="train on a random subset first")
    sp = sub.add_parser("score")
    sp.add_argument("--run", required=True)
    sp.add_argument("--split", default="gold_dev", choices=["val", "gold_dev", "gold_test"])
    sp.add_argument("--final", action="store_true", help="needed to touch gold_test")
    args = p.parse_args(argv)
    if args.cmd == "score" and args.split == "gold_test" and not args.final:
        p.error("gold_test is only for final numbers; pass --final if you mean it")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    if args.cmd == "train":
        res = train(settings, args.run, args.max_train)
    else:
        res = score(settings, args.run, args.split)
    keys = ("micro_f1", "macro_f1", "n_tags_scored", "n_draft_labels", "train_minutes")
    print(json.dumps({k: res[k] for k in keys if k in res}, indent=2))


if __name__ == "__main__":
    main()

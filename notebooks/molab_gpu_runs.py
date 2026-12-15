"""GPU runs on molab: local LLM taggers and the three encoder runs.

Make the two zips with ``python scripts/pack_molab.py``, upload them next to this notebook,
turn the GPU on, press the run button, then download ``molab_results.zip``.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import os
    import shutil
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    import marimo as mo

    HERE = Path(mo.notebook_dir() or Path.cwd())
    WORK = HERE / "content-tagger"

    def find_upload(name):
        """Uploaded files land next to the notebook or one folder down."""
        for base in dict.fromkeys([HERE, Path.cwd()]):
            hits = list(base.glob(name)) + list(base.glob(f"*/{name}"))
            if hits:
                return hits[0]
        raise FileNotFoundError(f"upload {name} first")

    def sh(cmd, env=None):
        """Run a command in the repo and stream its output into the cell."""
        print("$", " ".join(cmd), flush=True)
        proc = subprocess.Popen(
            cmd,
            cwd=WORK,
            env={**os.environ, **(env or {})},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
        if proc.wait():
            raise RuntimeError(f"exit code {proc.returncode}: {' '.join(cmd)}")

    return HERE, WORK, find_upload, mo, sh, shutil, sys, zipfile


@app.cell
def _(WORK, find_upload, shutil, sh, sys, zipfile):
    # unpack code and data, install, check the GPU
    if not (WORK / "pyproject.toml").exists():
        with zipfile.ZipFile(find_upload("molab_code.zip")) as _zf:
            _zf.extractall(WORK)
        tmp = WORK / "_upload"
        with zipfile.ZipFile(find_upload("molab_data.zip")) as _zf:
            _zf.extractall(tmp)
        (WORK / "data" / "processed").mkdir(parents=True, exist_ok=True)
        for name in ("train.parquet", "val.parquet"):
            shutil.move(next(tmp.rglob(name)), WORK / "data" / "processed" / name)
        shutil.move(next(tmp.rglob("gold_candidates.parquet")).parent, WORK / "data" / "gold")
        shutil.rmtree(tmp)

    pip = [sys.executable, "-m", "pip", "install", "-q"]
    try:
        import torch

        ok = torch.cuda.is_available()
    except ImportError:
        ok = False
    if not ok:
        sh(pip + ["torch", "--index-url", "https://download.pytorch.org/whl/cu128"])
    sh(pip + ["-e", ".[train,track]", "accelerate>=1.0"])
    sh([sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0))"])
    return


@app.cell
def _(mo):
    run = mo.ui.run_button(label="Run all GPU jobs")
    run
    return (run,)


@app.cell
def _(WORK, mo, run, sh, sys):
    mo.stop(not run.value, mo.md("Press the button to start."))

    # 96 GB of VRAM: bigger batches, no 4-bit
    env = {
        "TAGGER__ENCODER__BATCH_SIZE": "32",
        "TAGGER__ENCODER__GRAD_ACCUM": "1",
        "TAGGER__ENCODER__EVAL_BATCH_SIZE": "128",
        "TAGGER__ENCODER__RUNS__DEBERTA_SMALL__BATCH_SIZE": "32",
        "TAGGER__ENCODER__RUNS__DEBERTA_SMALL__GRAD_ACCUM": "1",
        "TAGGER__LLM__BACKENDS__QWEN15__QUANTIZE": "none",
    }
    py = [sys.executable, "-m"]
    metrics = WORK / "reports" / "metrics"
    jobs = [
        ("llm_qwen05_gold_dev.json", [py + ["tagger.llm.run", "--backend", "qwen05"]]),
        ("llm_qwen15_gold_dev.json", [py + ["tagger.llm.run", "--backend", "qwen15"]]),
    ]
    for r in ("distilbert_head", "distilbert_head_tail", "deberta_small"):
        jobs.append(
            (
                f"{r}_gold_dev.json",
                [
                    py + ["tagger.models.encoder", "train", "--run", r],
                    py + ["tagger.models.encoder", "score", "--run", r, "--split", "gold_dev"],
                ],
            )
        )

    status = {}
    for done_file, cmds in jobs:
        if (metrics / done_file).exists():
            status[done_file] = "already done"
            continue
        try:
            for c in cmds:
                sh(c, env)
            status[done_file] = "ok"
        except RuntimeError as e:
            status[done_file] = f"failed: {e}"
    print(status)
    return


@app.cell
def _(HERE, WORK, mo, run, zipfile):
    mo.stop(not run.value)
    _out = HERE / "molab_results.zip"
    _keep = ["data/predictions", "data/llm_logs", "reports/metrics", "mlruns", "mlflow.db"]
    with zipfile.ZipFile(_out, "w", zipfile.ZIP_DEFLATED) as _z:
        for _k in _keep:
            _p = WORK / _k
            _files = [_p] if _p.is_file() else [f for f in _p.rglob("*") if f.is_file()]
            for _f in _files:
                _z.write(_f, _f.relative_to(WORK))
    mo.md(f"Download **{_out.name}** from the file tree ({_out.stat().st_size / 1e6:.1f} MB).")
    return


if __name__ == "__main__":
    app.run()

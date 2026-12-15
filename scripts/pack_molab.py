"""Zip the code and the data the molab notebook needs.

    python scripts/pack_molab.py

Writes ``data/molab_code.zip`` (committed code at HEAD) and ``data/molab_data.zip``
(train/val splits and the gold set). Upload both next to ``notebooks/molab_gpu_runs.py``.
"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = ["processed/train.parquet", "processed/val.parquet", "gold"]


def main() -> None:
    out = ROOT / "data"
    code = out / "molab_code.zip"
    subprocess.run(["git", "archive", "-o", str(code), "HEAD"], cwd=ROOT, check=True)

    data = out / "molab_data.zip"
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for name in DATA_FILES:
            p = out / name
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                z.write(f, f.relative_to(out).as_posix())
    for f in (code, data):
        print(f"{f}  {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

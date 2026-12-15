"""MLflow logging. Quietly does nothing if mlflow isn't installed or tracking is off."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from tagger.common.config import resolve

log = logging.getLogger(__name__)


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def log_run(
    settings: dict,
    name: str,
    params: dict,
    metrics: dict,
    artifacts: list[Path] | None = None,
    tags: dict | None = None,
) -> str | None:
    """Log one run and return its id, or None when tracking is skipped."""
    cfg = settings.get("tracking", {})
    if not cfg.get("enabled", False):
        return None
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; run not tracked")
        return None

    uri = cfg.get("uri", "sqlite:///mlflow.db")
    if uri.startswith("sqlite:///") and not Path(uri[10:]).is_absolute():
        uri = "sqlite:///" + resolve(uri[10:]).as_posix()
    mlflow.set_tracking_uri(uri)
    exp = cfg.get("experiment", "content-tagger")
    if mlflow.get_experiment_by_name(exp) is None:
        mlflow.create_experiment(exp, artifact_location=resolve("mlruns").as_uri())
    mlflow.set_experiment(exp)

    nums = {k: float(v) for k, v in _flat(metrics).items() if isinstance(v, int | float)}
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k: str(v)[:500] for k, v in _flat(params).items()})
        mlflow.log_metrics(nums)
        mlflow.set_tags(tags or {})
        for path in artifacts or []:
            if Path(path).exists():
                mlflow.log_artifact(str(path))
    return run.info.run_id

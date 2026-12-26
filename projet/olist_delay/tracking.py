"""Suivi des entraînements avec MLflow et empreinte MD5 des données (style TP5)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import mlflow
import sklearn

from olist_delay import __version__

EXPERIMENT = "olist-delay"


def file_md5(path: Path) -> str:
    """Empreinte MD5 d'un fichier de données pour tracer la version exacte du dataset."""
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log_training_run(
    params: dict[str, Any],
    metrics: dict[str, float],
    data_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> str:
    """Enregistre un run d'entraînement complet dans MLflow (SQLite local par défaut)."""
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri:
        mlflow.set_tracking_uri(uri)
    else:
        db = Path("mlflow.db").resolve()
        mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        logged_params = {
            **params,
            "package_version": __version__,
            "sklearn_version": sklearn.__version__,
            "smote_used": False,
        }
        if data_path is not None and data_path.exists():
            logged_params["data_md5"] = file_md5(data_path)
        mlflow.log_params({k: str(v) for k, v in logged_params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        if artifacts_dir is not None and artifacts_dir.exists():
            for name in ("metrics.json", "model_info.json"):
                p = artifacts_dir / name
                if p.exists():
                    mlflow.log_artifact(str(p))
        return run.info.run_id

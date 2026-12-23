"""Paths and settings. Everything a deployment may change is an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PARQUET = ROOT / "data" / "raw" / "news.parquet"
PROCESSED = ROOT / "data" / "processed"

EXPERIMENT = "urdu-news"
MODEL_NAME = "urdu-news-classifier"
PRODUCTION = "production"
PREVIOUS = "previous"


def tracking_uri() -> str:
    """The MLflow server when set (compose uses http://mlflow:5000), else a local SQLite file."""
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")


@dataclass(frozen=True)
class ServeSettings:
    # A registry alias ("models:/name@production") or a model folder exported from the registry.
    model_uri: str = f"models:/{MODEL_NAME}@{PRODUCTION}"
    # How often to check whether the alias moved to a new version (also the retry delay).
    refresh_seconds: float = 30.0
    # Predictions kept for drift, and how many are needed before drift is reported.
    drift_window: int = 1000
    drift_min: int = 200
    # Texts with a smaller share of Urdu letters are flagged in_scope = false.
    min_urdu_ratio: float = 0.6
    # Prediction log (JSON lines, never the text itself). Empty = stdout only.
    log_file: str = ""

    @classmethod
    def from_env(cls) -> ServeSettings:
        env = os.environ.get
        return cls(
            model_uri=env("MODEL_URI", cls.model_uri),
            refresh_seconds=float(env("REFRESH_SECONDS", cls.refresh_seconds)),
            drift_window=int(env("DRIFT_WINDOW", cls.drift_window)),
            drift_min=int(env("DRIFT_MIN", cls.drift_min)),
            min_urdu_ratio=float(env("MIN_URDU_RATIO", cls.min_urdu_ratio)),
            log_file=env("PREDICTION_LOG", cls.log_file),
        )

"""Score a model on a split, and write/log model bundles."""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from newsops.profile import build_profile
from newsops.settings import MODEL_NAME

MODEL_CODE = Path(__file__).with_name("pyfunc_model.py")
# Recorded in the model so MLflow doesn't have to guess them. Same pins as requirements-serve.txt.
_REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements-serve.txt"


def metrics_from_probs(y_true, probs: pd.DataFrame) -> dict[str, float]:
    pred = probs.idxmax(axis=1)
    names = list(probs.columns)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", labels=names, zero_division=0)),
    }
    per_class = f1_score(y_true, pred, average=None, labels=names, zero_division=0)
    return out | {f"f1_{n}": float(v) for n, v in zip(names, per_class, strict=True)}


def reference_profile(texts, probs: pd.DataFrame) -> dict:
    return build_profile(
        probs.idxmax(axis=1).tolist(), probs.max(axis=1).tolist(), [len(t) for t in texts], list(probs.columns)
    )


def write_bundle(out: Path, info: dict, profile: dict, sklearn_model=None, hf_dir: Path | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "bundle.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (out / "reference.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    if sklearn_model is not None:
        import joblib

        joblib.dump(sklearn_model, out / "model.joblib", compress=3)
    if hf_dir is not None:
        shutil.copytree(hf_dir, out / "hf", dirs_exist_ok=True, ignore=shutil.ignore_patterns("checkpoint-*"))
    return out


def log_bundle(bundle: Path) -> str:
    """Log the bundle to the active MLflow run, register it, and return the new version."""
    import mlflow

    logged = mlflow.pyfunc.log_model(
        name="model",
        python_model=str(MODEL_CODE),
        artifacts={"bundle": str(bundle)},
        pip_requirements=str(_REQUIREMENTS),
        registered_model_name=MODEL_NAME,
    )
    return str(logged.registered_model_version)


@contextmanager
def temp_bundle():
    """A temporary folder called `bundle`; MLflow keeps the name inside the model."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp) / "bundle"

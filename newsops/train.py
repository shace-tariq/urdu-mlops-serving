"""Tracked training: project 2's baseline, with parameters, metrics and the model in MLflow.

    python -m newsops.train                       # values from params.yaml
    python -m newsops.train --C 10 --ngram-max 1  # another run to compare

Every run is scored on validation only and becomes a new registry version. Nothing is
served until `python -m newsops.registry promote` moves the production alias.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import mlflow
import pandas as pd
from sklearn.metrics import confusion_matrix

from newsops.bundle import log_bundle, metrics_from_probs, reference_profile, temp_bundle, write_bundle
from newsops.data import load_params, load_split
from newsops.settings import EXPERIMENT, PROCESSED, ROOT, tracking_uri
from urduclf.baseline import BaselineConfig, build


def data_fingerprint() -> str:
    """Short hash of the training file, so a run can be traced back to its data."""
    with open(PROCESSED / "train.jsonl", "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()[:12]


def train(cfg: BaselineConfig, train_df: pd.DataFrame, val_df: pd.DataFrame, data_md5: str = "") -> dict:
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    name = f"tfidf-{cfg.ngram_range[1]}gram-C{cfg.C:g}"
    with mlflow.start_run(run_name=name), temp_bundle() as bundle:
        mlflow.log_params(
            {"kind": "sklearn", "C": cfg.C, "ngram_max": cfg.ngram_range[1], "max_features": cfg.max_features,
             "seed": cfg.seed, "train_rows": len(train_df)}
        )
        mlflow.set_tag("data_md5", data_md5)

        model = build(cfg).fit(train_df["text"], train_df["label"])
        labels = sorted(train_df["label"].unique())
        probs = pd.DataFrame(model.predict_proba(val_df["text"]), columns=model.classes_)[labels]
        metrics = {f"val_{k}": v for k, v in metrics_from_probs(val_df["label"], probs).items()}
        mlflow.log_metrics(metrics)
        cm = confusion_matrix(val_df["label"], probs.idxmax(axis=1), labels=labels)
        mlflow.log_text(pd.DataFrame(cm, index=labels, columns=labels).to_csv(), "val_confusion.csv")

        info = {"kind": "sklearn", "labels": labels, "run_name": name}
        write_bundle(bundle, info, reference_profile(val_df["text"], probs), sklearn_model=model)
        version = log_bundle(bundle)
    print(f"{name}: val macro-F1 {metrics['val_macro_f1']:.4f} -> registered version {version}")
    return {"run": name, **metrics}


def main() -> None:
    p = load_params()["train"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--C", type=float, default=p["C"])
    parser.add_argument("--ngram-max", type=int, default=p["ngram_max"])
    parser.add_argument("--max-features", type=int, default=p["max_features"])
    a = parser.parse_args()
    cfg = BaselineConfig(max_features=a.max_features, ngram_range=(1, a.ngram_max), C=a.C)
    result = train(cfg, load_split("train"), load_split("val"), data_fingerprint())
    # metrics.json belongs to the DVC stage, so a one-off run with other values must not touch it.
    if (a.C, a.ngram_max, a.max_features) == (p["C"], p["ngram_max"], p["max_features"]):
        (ROOT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

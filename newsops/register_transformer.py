"""Register project 2's fine-tuned transformer as a new version of the same model.

    python -m newsops.register_transformer shace-tariq/urdu-news-classifier --max-length 256
    python -m newsops.register_transformer path/to/runs/finetune/model --no-shrink

Needs requirements-transformers.txt. By default the model is shrunk first (newsops/shrink.py),
and the scores and the drift reference come from the shrunk model, because that is what gets
served. Scoring all 11k validation articles takes a while on a CPU; --limit scores fewer.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import mlflow
import pandas as pd

from newsops.bundle import log_bundle, metrics_from_probs, reference_profile, temp_bundle, write_bundle
from newsops.data import load_split
from newsops.pyfunc_model import BACKENDS
from newsops.settings import EXPERIMENT, tracking_uri
from newsops.shrink import shrink


def register(source: str | Path, val_df: pd.DataFrame, max_length: int, train_texts: Iterable[str] | None) -> str:
    """`train_texts` decide the trimmed vocabulary; None registers the full PyTorch model."""
    name = Path(source).name
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"transformer-{name}"), temp_bundle() as bundle:
        bundle.mkdir()
        if train_texts is not None:
            kind, model_labels = "onnx", shrink(source, bundle, train_texts)
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model = AutoModelForSequenceClassification.from_pretrained(source)
            model.save_pretrained(bundle / "hf")
            AutoTokenizer.from_pretrained(source).save_pretrained(bundle / "hf")
            kind, model_labels = "transformers", list(model.config.id2label.values())
        info = {"kind": kind, "labels": sorted(model_labels), "model_labels": model_labels,
                "max_length": max_length, "run_name": name}

        texts = val_df["text"].tolist()
        probs = pd.DataFrame(BACKENDS[kind](bundle, info)(texts), columns=info["labels"])
        write_bundle(bundle, info, reference_profile(texts, probs))
        mlflow.log_params({"kind": kind, "source": str(source), "max_length": max_length, "val_rows": len(val_df)})
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics_from_probs(val_df["label"], probs).items()})
        return log_bundle(bundle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="Hugging Face model id or a save_pretrained folder")
    parser.add_argument("--max-length", type=int, default=256, help="must match training")
    parser.add_argument("--limit", type=int, help="score only this many validation articles")
    parser.add_argument("--no-shrink", action="store_true", help="keep the full PyTorch model")
    a = parser.parse_args()
    train = None if a.no_shrink else load_split("train")["text"]
    print("registered version", register(a.source, load_split("val", a.limit), a.max_length, train))

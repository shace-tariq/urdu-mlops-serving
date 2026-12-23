"""Register project 2's fine-tuned transformer as a new version of the same model.

    python -m newsops.register_transformer path/to/runs/finetune/model

Needs requirements-transformers.txt. It scores validation to record metrics and build the
drift reference; without a GPU use --limit 1000, because all 11k articles take hours on CPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import pandas as pd

from newsops.bundle import log_bundle, metrics_from_probs, reference_profile, temp_bundle, write_bundle
from newsops.data import load_split
from newsops.pyfunc_model import TransformersBackend
from newsops.settings import EXPERIMENT, tracking_uri


def register(hf_dir: Path, val_df: pd.DataFrame, max_length: int = 512) -> str:
    config = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    info = {"kind": "transformers", "labels": sorted(config["id2label"].values()),
            "max_length": max_length, "run_name": hf_dir.name}
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"transformer-{hf_dir.name}"), temp_bundle() as bundle:
        write_bundle(bundle, info, {}, hf_dir=hf_dir)
        texts = val_df["text"].tolist()
        probs = pd.DataFrame(TransformersBackend(bundle, info)(texts), columns=info["labels"])
        write_bundle(bundle, info, reference_profile(texts, probs))
        mlflow.log_params({"kind": "transformers", "base_model": config.get("_name_or_path", ""),
                           "max_length": max_length, "val_rows": len(val_df)})
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics_from_probs(val_df["label"], probs).items()})
        return log_bundle(bundle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, help="score only this many validation articles")
    a = parser.parse_args()
    print("registered version", register(a.model_dir, load_split("val", a.limit), a.max_length))

"""DVC stages: download the pinned dataset revision, then clean and split it.

    python -m newsops.data fetch
    python -m newsops.data prepare
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd
import yaml

from newsops.settings import PROCESSED, RAW_PARQUET, ROOT
from urduclf.config import DataConfig
from urduclf.data import class_table, prepare


def load_params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def fetch() -> None:
    from datasets import load_dataset

    p = load_params()["data"]
    # Same pooling as project 2: both source splits together, re-split later.
    ds = load_dataset(p["repo"], revision=p["revision"], split="train+test")
    RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    ds.to_pandas()[["inputs", "targets"]].to_parquet(RAW_PARQUET, index=False)
    print(f"Wrote {len(ds):,} rows to {RAW_PARQUET}")


def prepare_splits() -> dict[str, pd.DataFrame]:
    cfg = replace(DataConfig(), source=str(RAW_PARQUET), processed_dir=PROCESSED)
    splits, report = prepare(cfg)
    print(report)
    print(class_table(splits).to_string())
    return splits


def load_split(name: str, limit: int | None = None) -> pd.DataFrame:
    """One processed split. `limit` takes the same random rows every time."""
    df = pd.read_json(PROCESSED / f"{name}.jsonl", lines=True)
    if limit and limit < len(df):
        df = df.sample(limit, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fetch", "prepare"])
    {"fetch": fetch, "prepare": prepare_splits}[parser.parse_args().stage]()

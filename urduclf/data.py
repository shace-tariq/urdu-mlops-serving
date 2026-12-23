"""Load a raw Urdu dataset, clean it, and write stratified train/val/test splits."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .clean import normalize, urdu_ratio
from .config import DataConfig

SPLITS = ("train", "val", "test")


@dataclass
class CleanReport:
    raw_rows: int
    dropped_empty: int
    dropped_short: int
    dropped_non_urdu: int
    dropped_duplicates: int
    dropped_conflicting: int
    dropped_small_classes: list[str]
    final_rows: int
    class_counts: dict[str, int] | None = None


# Instruction-format datasets: the article follows one of these markers, and the
# label is the quoted category in the target sentence.
_INSTRUCT_TEXT = re.compile(r"(?:پیراگراف|خبریں)\s*:\s*(.*)\Z", re.S)
_INSTRUCT_LABEL = re.compile(r'"([^"]+)"')

# Urdu category names -> short English ids (used as label names everywhere).
LABEL_NAMES = {
    "کھیل": "sports",
    "تفریح": "entertainment",
    "کاروبار و معیشت": "business",
    "سائنس اور ٹیکنالوجی": "science_tech",
}


def unwrap_instruct(df: pd.DataFrame) -> pd.DataFrame:
    """Turn `inputs`/`targets` prompt pairs into `text`/`label` rows.

    Rows whose article or label can't be found are dropped (counted as empty later).
    """
    text = df["inputs"].str.extract(_INSTRUCT_TEXT, expand=False)
    label = df["targets"].str.extract(_INSTRUCT_LABEL, expand=False).str.strip(" ،,")
    # One source row has the literal label "nan"; treat it as missing.
    label = label.mask(label.str.lower() == "nan")
    label = label.map(lambda x: LABEL_NAMES.get(x, x) if isinstance(x, str) else x)
    return pd.DataFrame({"text": text, "label": label})


def load_raw(cfg: DataConfig) -> pd.DataFrame:
    """Load `cfg.source` (local file or HF dataset id) as a DataFrame with `text`, `label`."""
    path = Path(cfg.source)
    if path.exists():
        if path.suffix == ".csv":
            df = pd.read_csv(path)
        elif path.suffix in (".jsonl", ".json"):
            df = pd.read_json(path, lines=path.suffix == ".jsonl")
        elif path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")
    else:
        from datasets import load_dataset  # heavy import, only when needed

        ds = load_dataset(cfg.source, split=cfg.hf_split)
        label_feature = ds.features.get(cfg.label_column)
        df = ds.to_pandas()
        # ClassLabel columns come as ints; turn them into readable names.
        if label_feature is not None and hasattr(label_feature, "int2str"):
            df[cfg.label_column] = df[cfg.label_column].map(label_feature.int2str)

    if {"inputs", "targets"} <= set(df.columns) and cfg.text_column not in df.columns:
        # Rows without a recognisable article or label come back as NaN and
        # are dropped (and counted) in `clean`.
        return unwrap_instruct(df)

    missing = {cfg.text_column, cfg.label_column} - set(df.columns)
    if missing:
        raise KeyError(
            f"Columns {sorted(missing)} not in dataset; it has {list(df.columns)}. "
            "Set URDU_TEXT_COLUMN / URDU_LABEL_COLUMN."
        )
    df = df[[cfg.text_column, cfg.label_column]].rename(
        columns={cfg.text_column: "text", cfg.label_column: "label"}
    )
    df["label"] = df["label"].astype(str).str.strip()
    return df


def clean(df: pd.DataFrame, cfg: DataConfig) -> tuple[pd.DataFrame, CleanReport]:
    """Normalise text and drop empty, short, non-Urdu, duplicate and conflicting rows."""
    raw_rows = len(df)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).map(lambda t: normalize(t, cfg.strip_diacritics))

    n = len(df)
    df = df[df["text"] != ""]
    dropped_empty = raw_rows - len(df)

    n = len(df)
    df = df[df["text"].str.len() >= cfg.min_chars]
    dropped_short = n - len(df)

    n = len(df)
    df = df[df["text"].map(urdu_ratio) >= cfg.min_urdu_ratio]
    dropped_non_urdu = n - len(df)

    # Same text with two different labels is label noise: drop every copy.
    labels_per_text = df.groupby("text")["label"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    n = len(df)
    df = df[~df["text"].isin(conflicting)]
    dropped_conflicting = n - len(df)

    # Exact duplicates would leak between train and test.
    n = len(df)
    df = df.drop_duplicates(subset="text")
    dropped_duplicates = n - len(df)

    counts = df["label"].value_counts()
    small = sorted(counts[counts < cfg.min_class_count].index.tolist())
    df = df[~df["label"].isin(small)].reset_index(drop=True)

    report = CleanReport(
        class_counts={k: int(v) for k, v in df["label"].value_counts().items()},
        raw_rows=raw_rows,
        dropped_empty=dropped_empty,
        dropped_short=dropped_short,
        dropped_non_urdu=dropped_non_urdu,
        dropped_duplicates=dropped_duplicates,
        dropped_conflicting=dropped_conflicting,
        dropped_small_classes=small,
        final_rows=len(df),
    )
    return df, report


def split(df: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.DataFrame]:
    """Stratified train/val/test split, reproducible with `cfg.seed`."""
    holdout = cfg.val_size + cfg.test_size
    train, rest = train_test_split(
        df, test_size=holdout, stratify=df["label"], random_state=cfg.seed
    )
    val, test = train_test_split(
        rest,
        test_size=cfg.test_size / holdout,
        stratify=rest["label"],
        random_state=cfg.seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def save_splits(splits: dict[str, pd.DataFrame], report: CleanReport, out_dir: Path) -> None:
    """Write `<split>.jsonl`, `labels.json` (id order) and `clean_report.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_json(out_dir / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    labels = sorted(splits["train"]["label"].unique())
    (out_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "clean_report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def load_splits(out_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the splits written by `save_splits`."""
    return {name: pd.read_json(out_dir / f"{name}.jsonl", lines=True) for name in SPLITS}


def class_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Class counts per split, with a total column, largest class first."""
    table = pd.DataFrame({name: part["label"].value_counts() for name, part in splits.items()})
    table = table.fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    return table.sort_values("total", ascending=False)


def examples_per_class(df: pd.DataFrame, n: int = 5, seed: int = 42, max_chars: int = 200) -> pd.DataFrame:
    """`n` random examples per class, text cut to `max_chars`."""
    # Shuffle, then take the first n rows of each class (works on pandas 2 and 3).
    shuffled = df.sample(frac=1.0, random_state=seed)
    sample = shuffled.groupby("label").head(n).copy()
    sample["text"] = sample["text"].str.slice(0, max_chars)
    return sample.sort_values("label").reset_index(drop=True)


def prepare(cfg: DataConfig) -> tuple[dict[str, pd.DataFrame], CleanReport]:
    """Load, clean, split and save. Returns the splits and the cleaning report."""
    df, report = clean(load_raw(cfg), cfg)
    if df.empty:
        raise ValueError("No rows left after cleaning; check the columns and filters.")
    splits = split(df, cfg)
    save_splits(splits, report, cfg.processed_dir)
    return splits, report

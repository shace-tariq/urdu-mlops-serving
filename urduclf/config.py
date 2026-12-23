"""Settings, overridable with URDU_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"URDU_{name}", default)


@dataclass(frozen=True)
class DataConfig:
    # A Hugging Face dataset id, or a local .csv / .jsonl / .parquet file.
    # Default: ~112k Urdu news articles in 4 categories (Hussain et al.), wrapped in
    # instruction prompts; `load_raw` unwraps them (see `unwrap_instruct`).
    source: str = _env("DATASET", "AhmadMustafa/Urdu-Instruct-News-Category-Classification")
    text_column: str = _env("TEXT_COLUMN", "text")
    label_column: str = _env("LABEL_COLUMN", "label")
    # Both source splits are pooled, de-duplicated and re-split by `split()`.
    hf_split: str = _env("HF_SPLIT", "train+test")

    min_chars: int = int(_env("MIN_CHARS", "20"))
    # Share of letters that must be Urdu/Arabic script; drops Roman Urdu and English rows.
    min_urdu_ratio: float = float(_env("MIN_URDU_RATIO", "0.6"))
    # Classes with fewer cleaned rows than this are dropped (too small to split 3 ways).
    min_class_count: int = int(_env("MIN_CLASS_COUNT", "30"))
    strip_diacritics: bool = _env("STRIP_DIACRITICS", "1") == "1"

    val_size: float = 0.1
    test_size: float = 0.1
    seed: int = int(_env("SEED", "42"))

    processed_dir: Path = field(default_factory=lambda: Path(_env("PROCESSED_DIR", str(ROOT / "data" / "processed"))))

"""TF-IDF + logistic regression baseline. Every later model is compared against this."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline


@dataclass(frozen=True)
class BaselineConfig:
    max_features: int = 200_000
    ngram_range: tuple[int, int] = (1, 2)
    C: float = 4.0
    max_iter: int = 1000
    seed: int = 42


def build(cfg: BaselineConfig):
    """TF-IDF over words and word pairs, then a class-balanced logistic regression."""
    return make_pipeline(
        TfidfVectorizer(
            max_features=cfg.max_features,
            ngram_range=cfg.ngram_range,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        ),
        LogisticRegression(
            C=cfg.C,
            max_iter=cfg.max_iter,
            class_weight="balanced",
            random_state=cfg.seed,
        ),
    )


def evaluate(model, df: pd.DataFrame) -> dict:
    """Accuracy, macro-F1 and per-class F1 on one split."""
    y_true = df["label"].to_numpy()
    y_pred = model.predict(df["text"])
    per_class = f1_score(y_true, y_pred, average=None, labels=sorted(set(y_true)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class_f1": {k: float(v) for k, v in zip(sorted(set(y_true)), per_class)},
        "report": classification_report(y_true, y_pred, digits=3),
    }


def run(splits: dict[str, pd.DataFrame], cfg: BaselineConfig = BaselineConfig()) -> dict:
    """Fit on train, score val and test. Returns metrics and the fitted model."""
    model = build(cfg)
    model.fit(splits["train"]["text"], splits["train"]["label"])
    return {
        "config": asdict(cfg),
        "val": evaluate(model, splits["val"]),
        "test": evaluate(model, splits["test"]),
        "model": model,
    }

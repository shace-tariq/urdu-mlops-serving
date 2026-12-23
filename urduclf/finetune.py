"""Fine-tune a multilingual transformer for Urdu news classification.

Needs a GPU for the full run (~90k articles). `--smoke` runs a few steps on CPU to
check the pipeline end to end.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


@dataclass(frozen=True)
class FinetuneConfig:
    model_name: str = "xlm-roberta-base"
    max_length: int = 512
    epochs: int = 3
    lr: float = 2e-5
    batch_size: int = 16
    eval_batch_size: int = 64
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    early_stopping_patience: int = 2
    seed: int = 42
    fp16: bool = True
    out_dir: str = "runs/finetune"


def class_weights(labels: list[int], n_classes: int) -> np.ndarray:
    """Inverse-frequency weights, normalised to mean 1 (same idea as sklearn 'balanced')."""
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return w / w.mean()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def build_datasets(splits: dict[str, pd.DataFrame], label_names: list[str], tokenizer, max_length: int):
    """Tokenise each split into a `datasets.DatasetDict` with integer `labels`."""
    from datasets import Dataset, DatasetDict

    to_id = {name: i for i, name in enumerate(label_names)}

    def encode(df: pd.DataFrame):
        ds = Dataset.from_pandas(
            pd.DataFrame({"text": df["text"].tolist(), "labels": df["label"].map(to_id).tolist()}),
            preserve_index=False,
        )
        return ds.map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )

    return DatasetDict({name: encode(df) for name, df in splits.items()})



def train(splits: dict[str, pd.DataFrame], label_names: list[str], cfg: FinetuneConfig, max_train: int | None = None):
    """Train, then return (trainer, tokenised datasets, the splits actually used)."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    torch.manual_seed(cfg.seed)
    if max_train is not None:  # smoke test only
        splits = {k: v.sample(min(len(v), max_train), random_state=cfg.seed) for k, v in splits.items()}

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(label_names),
        id2label=dict(enumerate(label_names)),
        label2id={n: i for i, n in enumerate(label_names)},
    )
    ds = build_datasets(splits, label_names, tokenizer, cfg.max_length)
    weights = torch.tensor(
        class_weights(ds["train"]["labels"], len(label_names)), dtype=torch.float
    )

    class _WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits, labels, weight=weights.to(outputs.logits.device)
            )
            return (loss, outputs) if return_outputs else loss

    steps_per_epoch = -(-len(ds["train"]) // cfg.batch_size)
    args = TrainingArguments(
        output_dir=cfg.out_dir,
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        warmup_steps=int(cfg.warmup_ratio * steps_per_epoch * cfg.epochs),  # ratio -> steps (warmup_ratio was removed in transformers 5)
        weight_decay=cfg.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=cfg.seed,
    )
    trainer = _WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )
    trainer.train()
    return trainer, ds, splits


def score_test(trainer, ds, label_names: list[str], out_dir: Path, texts: list[str]) -> dict:
    """Score the test split once, after training, and write the metrics file."""
    from sklearn.metrics import classification_report

    out = trainer.predict(ds["test"])
    y_true = out.label_ids
    y_pred = np.argmax(out.predictions, axis=-1)
    metrics = {
        "test": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "per_class_f1": dict(zip(label_names, map(float, f1_score(y_true, y_pred, average=None)))),
        }
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    # One row per test article, with its text, so error analysis can read the misses.
    pd.DataFrame(
        {
            "text": texts,
            "y_true": [label_names[i] for i in y_true],
            "y_pred": [label_names[i] for i in y_pred],
        }
    ).to_csv(out_dir / "test_predictions.csv", index=False)
    print(classification_report(y_true, y_pred, target_names=label_names, digits=3))
    return metrics


def save_run(cfg: FinetuneConfig, label_names: list[str], metrics: dict, trainer, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"config": asdict(cfg), "labels": label_names, **metrics}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    trainer.save_model(str(out_dir / "model"))
    trainer.processing_class.save_pretrained(str(out_dir / "model"))

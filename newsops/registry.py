"""Decide which registered version is served.

    python -m newsops.registry list
    python -m newsops.registry promote [--version 3] [--limit 2000]
    python -m newsops.registry rollback
    python -m newsops.registry export            # production -> model/, baked into the image
    python -m newsops.registry bootstrap         # fill an empty registry from model/

MLflow replaced registry stages with aliases, so "Production" is the alias `production`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from newsops.bundle import log_bundle, metrics_from_probs
from newsops.settings import EXPERIMENT, MODEL_NAME, PREVIOUS, PRODUCTION, ROOT, tracking_uri

EXPORT_DIR = ROOT / "model"
INFO_FILE = "export.json"
MIN_MACRO_F1 = 0.90  # never serve anything worse than this, even as the first version


class PromotionRefused(RuntimeError):
    pass


def client() -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri())
    return MlflowClient()


def alias_version(c: MlflowClient, alias: str) -> str | None:
    try:
        return str(c.get_model_version_by_alias(MODEL_NAME, alias).version)
    except MlflowException as e:
        # "No such alias/model" is an answer; a server that is down is not.
        if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def score(version: str, df: pd.DataFrame) -> dict[str, float]:
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
    return metrics_from_probs(df["label"], model.predict(df["text"].tolist()))


def best_version(c: MlflowClient) -> str:
    versions = c.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise PromotionRefused("nothing registered yet; run python -m newsops.train")
    return str(max(versions, key=lambda v: c.get_run(v.run_id).data.metrics.get("val_macro_f1", 0.0)).version)


def promote(version: str | None, val: pd.DataFrame, test: pd.DataFrame, min_f1: float = MIN_MACRO_F1) -> dict:
    """Move `production` to a version if it beats the current one on the same validation rows.

    The test split is scored once, for the version that wins, and only recorded.
    """
    c = client()
    version = version or best_version(c)
    current = alias_version(c, PRODUCTION)
    if version == current:
        raise PromotionRefused(f"version {version} is already in production")

    challenger = score(version, val)["macro_f1"]
    if challenger < min_f1:
        raise PromotionRefused(f"version {version} scores {challenger:.4f}, below the floor of {min_f1}")
    if current:
        champion = score(current, val)["macro_f1"]
        if challenger <= champion:
            raise PromotionRefused(
                f"version {version} ({challenger:.4f}) does not beat production version {current} ({champion:.4f})"
            )

    run_id = c.get_model_version(MODEL_NAME, version).run_id
    test_metrics = {f"test_{k}": v for k, v in score(version, test).items()}
    for k, v in test_metrics.items():
        c.log_metric(run_id, k, v)
    if current:
        c.set_registered_model_alias(MODEL_NAME, PREVIOUS, current)
    c.set_registered_model_alias(MODEL_NAME, PRODUCTION, version)
    return {"version": version, "replaced": current, "val_macro_f1": challenger, **test_metrics}


def rollback() -> str:
    """Swap `production` and `previous`."""
    c = client()
    previous, current = alias_version(c, PREVIOUS), alias_version(c, PRODUCTION)
    if not previous:
        raise PromotionRefused("no previous version to roll back to")
    c.set_registered_model_alias(MODEL_NAME, PRODUCTION, previous)
    c.set_registered_model_alias(MODEL_NAME, PREVIOUS, current)
    return previous


def export(out: Path = EXPORT_DIR) -> dict:
    """Copy the production version to a folder that serves without a registry."""
    c = client()
    version = alias_version(c, PRODUCTION)
    if not version:
        raise PromotionRefused("nothing in production to export")
    run = c.get_run(c.get_model_version(MODEL_NAME, version).run_id)
    if out.exists():
        shutil.rmtree(out)
    mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}/{version}", dst_path=str(out))
    info = {"name": MODEL_NAME, "version": version, "run_name": run.info.run_name,
            "params": run.data.params, "metrics": run.data.metrics}
    (out / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def bootstrap(source: Path = EXPORT_DIR) -> str:
    """Register the exported model when the registry has no production version (fresh compose stack)."""
    c = client()
    current = alias_version(c, PRODUCTION)
    if current:
        return current
    info = json.loads((source / INFO_FILE).read_text(encoding="utf-8"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=info["run_name"]):
        mlflow.log_params(info["params"])
        mlflow.log_metrics(info["metrics"])
        mlflow.set_tag("source", "bootstrap from model/")
        version = log_bundle(source / "artifacts" / "bundle")
    c.set_registered_model_alias(MODEL_NAME, PRODUCTION, version)
    return version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("list", "rollback", "export", "bootstrap"):
        sub.add_parser(name)
    p = sub.add_parser("promote")
    p.add_argument("--version", help="default: the version with the best recorded validation macro-F1")
    p.add_argument("--limit", type=int, help="compare on this many validation rows (slow models on CPU)")
    a = parser.parse_args()

    try:
        if a.cmd == "list":
            c = client()
            marks = {alias_version(c, al): al for al in (PREVIOUS, PRODUCTION)}
            for v in sorted(c.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)):
                run = c.get_run(v.run_id)
                f1 = run.data.metrics.get("val_macro_f1", float("nan"))
                print(f"v{v.version:<3} {run.info.run_name:<28} val macro-F1 {f1:.4f}  {marks.get(str(v.version), '')}")
        elif a.cmd == "promote":
            from newsops.data import load_split

            print(json.dumps(promote(a.version, load_split("val", a.limit), load_split("test", a.limit)), indent=2))
        elif a.cmd == "rollback":
            print("production is now version", rollback())
        elif a.cmd == "export":
            print("exported version", export()["version"], "to", EXPORT_DIR)
        else:
            print("production is version", bootstrap())
    except PromotionRefused as e:
        raise SystemExit(f"Refused: {e}") from None


if __name__ == "__main__":
    main()

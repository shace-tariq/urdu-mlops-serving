import mlflow
import pytest

from newsops import registry
from newsops.settings import MODEL_NAME, PRODUCTION
from newsops.train import train
from tests.conftest import make_split
from urduclf.baseline import BaselineConfig

GOOD = BaselineConfig(max_features=500)


def _broken_split():
    """Labels rotated, so the model learns the wrong answer everywhere."""
    df = make_split()
    names = sorted(df["label"].unique())
    return df.assign(label=df["label"].map(dict(zip(names, names[1:] + names[:1], strict=True))))


def test_train_logs_metrics_and_registers_a_version(mlflow_tmp, toy):
    result = train(GOOD, toy, toy, "abc")
    assert result["val_macro_f1"] == 1.0
    run = mlflow.search_runs(experiment_names=["urdu-news"]).iloc[0]
    assert run["params.C"] == "4.0" and run["tags.data_md5"] == "abc"
    assert registry.alias_version(registry.client(), PRODUCTION) is None  # training never deploys


def test_promote_gate_and_rollback(mlflow_tmp, toy):
    train(GOOD, toy, toy)  # v1 good
    train(GOOD, _broken_split(), toy)  # v2 wrong everywhere
    train(GOOD, toy, toy)  # v3 ties with v1

    with pytest.raises(registry.PromotionRefused, match="floor"):
        registry.promote("2", toy, toy)
    out = registry.promote("1", toy, toy)
    assert out["replaced"] is None and out["test_macro_f1"] == 1.0
    with pytest.raises(registry.PromotionRefused, match="already"):
        registry.promote("1", toy, toy)
    with pytest.raises(registry.PromotionRefused, match="does not beat"):
        registry.promote("3", toy, toy)
    with pytest.raises(registry.PromotionRefused, match="no previous"):
        registry.rollback()

    # Let the bad version in, then have the good one replace it and roll back.
    c = registry.client()
    c.set_registered_model_alias(MODEL_NAME, PRODUCTION, "2")
    assert registry.promote("3", toy, toy)["replaced"] == "2"
    assert registry.rollback() == "2"
    assert registry.rollback() == "3"


def test_export_then_bootstrap_into_an_empty_registry(mlflow_tmp, toy, monkeypatch):
    train(GOOD, toy, toy)
    registry.promote(None, toy, toy)
    out = mlflow_tmp / "model"
    assert registry.export(out)["version"] == "1"

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(mlflow_tmp / 'fresh.db').as_posix()}")
    assert registry.bootstrap(out) == "1"
    assert registry.bootstrap(out) == "1"  # second call changes nothing
    assert len(registry.client().search_model_versions(f"name='{MODEL_NAME}'")) == 1
    assert registry.score("1", toy)["macro_f1"] == 1.0

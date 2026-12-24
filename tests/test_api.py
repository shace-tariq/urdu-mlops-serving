import json
import time

import pytest
from fastapi.testclient import TestClient

from newsops import registry
from newsops.api import create_app
from newsops.settings import MODEL_NAME, PRODUCTION, ServeSettings
from newsops.train import train
from urduclf.baseline import BaselineConfig

SPORTS = "کرکٹ میچ ٹیم کھلاڑی"


def _wait(client, version=None):
    for _ in range(300):
        r = client.get("/health")
        if r.status_code == 200 and version in (None, r.json()["model"]["version"]):
            return r.json()
        time.sleep(0.05)
    raise AssertionError("model never loaded")


@pytest.fixture
def registered(mlflow_tmp, toy):
    train(BaselineConfig(max_features=500), toy, toy)
    registry.promote("1", toy, toy)
    return mlflow_tmp


@pytest.fixture
def client(registered):
    cfg = ServeSettings(refresh_seconds=0.1, drift_min=5, drift_window=20, log_file=str(registered / "p.jsonl"))
    with TestClient(create_app(cfg)) as c:
        _wait(c)
        yield c


def test_predict_contract(client):
    r = client.post("/predict", json={"text": SPORTS})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"label", "confidence", "scores", "in_scope", "model"}
    assert body["label"] == "sports" and body["in_scope"] is True
    assert body["confidence"] == max(body["scores"].values())
    assert abs(sum(body["scores"].values()) - 1) < 1e-6
    assert body["model"] == {"name": MODEL_NAME, "version": "1"}


def test_batch_keeps_order_and_flags_english(client):
    r = client.post("/predict/batch", json={"texts": [SPORTS, "بازار ڈالر بینک", "Plain English notes"]})
    preds = r.json()["predictions"]
    assert [p["label"] for p in preds[:2]] == ["sports", "business"]
    assert [p["in_scope"] for p in preds] == [True, True, False]


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * 20_001}])
def test_bad_input_is_422(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_home_page_and_its_font(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert client.get("/static/nastaliq.woff2").status_code == 200


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/predict/batch", json={"texts": [SPORTS] * 65}).status_code == 422


def test_metrics_drift_and_log(client, registered):
    client.post("/predict", json={"text": SPORTS})
    assert "drift_psi{" not in client.get("/metrics").text  # window still too small
    for _ in range(9):
        client.post("/predict", json={"text": SPORTS})
    client.get("/no/such/page")
    text = client.get("/metrics").text
    assert 'predictions_total{label="sports",version="1"} 10.0' in text
    assert 'http_requests_total{path="/predict",status="200"} 10.0' in text
    assert 'path="unmatched",status="404"' in text and "/no/such/page" not in text
    assert 'drift_psi{signal="label"}' in text
    drift = client.get("/drift").json()
    assert drift["ready"] and drift["psi"]["label"] > 0.25  # only sports, reference is a third each

    lines = (registered / "p.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    assert set(json.loads(lines[0])) == {"ts", "label", "confidence", "length", "in_scope", "version"}


def test_moving_the_alias_swaps_the_model_without_a_restart(client, toy):
    client.post("/predict", json={"text": SPORTS})
    train(BaselineConfig(max_features=400), toy, toy)
    registry.client().set_registered_model_alias(MODEL_NAME, PRODUCTION, "2")
    _wait(client, version="2")
    assert client.get("/drift").json()["count"] == 0  # new reference, new window
    assert client.post("/predict", json={"text": SPORTS}).json()["model"]["version"] == "2"


def test_serves_503_until_a_model_exists_then_recovers(mlflow_tmp, toy):
    with TestClient(create_app(ServeSettings(refresh_seconds=0.1))) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"text": SPORTS}).status_code == 503
        train(BaselineConfig(max_features=500), toy, toy)
        registry.promote("1", toy, toy)
        _wait(c)


def test_serves_an_exported_folder_without_a_registry(registered, monkeypatch):
    registry.export(registered / "model")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")  # nothing there
    with TestClient(create_app(ServeSettings(model_uri=str(registered / "model")))) as c:
        assert _wait(c)["model"]["version"] == "1"
        assert c.post("/predict", json={"text": SPORTS}).json()["label"] == "sports"

"""FastAPI service.

    uvicorn newsops.api:app --port 8000

Run one worker per container: the drift window lives in memory. Scale with containers.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from newsops.monitor import Monitor
from newsops.settings import MODEL_NAME, ServeSettings, tracking_uri
from urduclf.clean import normalize, urdu_ratio

log = logging.getLogger("uvicorn.error")
STATIC = Path(__file__).with_name("static")

Text = Annotated[str, Field(min_length=1, max_length=20_000)]


class PredictIn(BaseModel):
    text: Text = Field(examples=["پاکستان کرکٹ ٹیم نے آج سری لنکا کو ہرا کر سیریز اپنے نام کر لی"])


class BatchIn(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=64)


class ModelRef(BaseModel):
    name: str
    version: str


class Prediction(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    in_scope: bool = Field(description="False when the text is mostly not Urdu; ignore the label then")
    model: ModelRef


class BatchOut(BaseModel):
    predictions: list[Prediction]


class Health(BaseModel):
    status: str
    model: ModelRef | None = None


@dataclass(frozen=True)
class LoadedModel:
    ref: ModelRef
    predict: object  # callable: list[str] -> DataFrame of probabilities
    profile: dict


def resolve_version(uri: str) -> str:
    """The version `uri` points to now, without loading the model."""
    if uri.startswith("models:/") and "@" in uri:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri())
        name, alias = uri.removeprefix("models:/").split("@")
        return str(mlflow.MlflowClient().get_model_version_by_alias(name, alias).version)
    if uri.startswith("models:/"):
        return uri.rsplit("/", 1)[-1]
    info = Path(uri) / "export.json"
    return json.loads(info.read_text(encoding="utf-8"))["version"] if info.exists() else "local"


def load(uri: str, version: str) -> LoadedModel:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    name = MODEL_NAME
    if uri.startswith("models:/"):
        # Load the exact version we resolved, in case the alias moves in between.
        name = uri.removeprefix("models:/").split("@")[0].split("/")[0]
        uri = f"models:/{name}/{version}"
    model = mlflow.pyfunc.load_model(uri)
    return LoadedModel(ModelRef(name=name, version=version), model.predict, model.unwrap_python_model().profile)


def create_app(settings: ServeSettings | None = None) -> FastAPI:
    cfg = settings or ServeSettings.from_env()
    monitor = Monitor(cfg.drift_window, cfg.drift_min, cfg.log_file)
    stop = threading.Event()

    def refresh() -> None:
        """Load the model, or swap it if the alias has moved. A failure keeps the current model."""
        current: LoadedModel | None = app.state.model
        try:
            version = resolve_version(cfg.model_uri)
            if current is None or current.ref.version != version:
                model = load(cfg.model_uri, version)
                monitor.set_model(model.ref.name, model.ref.version, model.profile)
                app.state.model = model
                log.info("Serving %s version %s", model.ref.name, version)
        except Exception as e:  # the registry may be down or still empty; try again later
            log.warning("Could not refresh the model from %s: %s", cfg.model_uri, e)

    def watch() -> None:
        while not stop.is_set():
            refresh()
            stop.wait(cfg.refresh_seconds)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        stop.clear()
        # In the background, so /health can answer 503 while the model loads.
        threading.Thread(target=watch, daemon=True, name="model-watch").start()
        yield
        stop.set()

    app = FastAPI(
        title="Urdu news classifier",
        version="1.0.0",
        description="Sorts Urdu news into business, entertainment, science_tech or sports.",
        lifespan=lifespan,
    )
    app.state.model = None
    app.state.monitor = monitor
    app.state.refresh = refresh

    @app.middleware("http")
    async def measure(request: Request, call_next):
        start, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # The route template, never the raw URL, so scanners can't create endless series.
            path = getattr(request.scope.get("route"), "path", "unmatched")
            monitor.requests.labels(path, str(status)).inc()
            monitor.latency.labels(path).observe(time.perf_counter() - start)

    def classify(texts: list[str]) -> list[Prediction]:
        model: LoadedModel | None = app.state.model
        if model is None:
            raise HTTPException(503, "Model is not loaded yet")
        clean = [normalize(t) for t in texts]
        if not all(clean):
            raise HTTPException(422, "Text is empty after cleaning")
        rows = model.predict(clean).to_dict("records")
        out, items = [], []
        for text, scores in zip(clean, rows, strict=True):
            label = max(scores, key=scores.get)
            in_scope = urdu_ratio(text) >= cfg.min_urdu_ratio
            out.append(
                Prediction(label=label, confidence=scores[label], scores=scores, in_scope=in_scope, model=model.ref)
            )
            items.append({"label": label, "confidence": round(float(scores[label]), 4), "length": len(text),
                          "in_scope": in_scope, "version": model.ref.version})
        monitor.record(items)
        return out

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.post("/predict")
    def predict(body: PredictIn) -> Prediction:
        return classify([body.text])[0]

    @app.post("/predict/batch")
    def predict_batch(body: BatchIn) -> BatchOut:
        return BatchOut(predictions=classify(body.texts))

    @app.get("/health")
    def health(response: Response) -> Health:
        model: LoadedModel | None = app.state.model
        if model is None:
            response.status_code = 503
            return Health(status="loading")
        return Health(status="ok", model=model.ref)

    @app.get("/drift")
    def drift() -> dict:
        return monitor.drift()

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(monitor.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()

"""Prometheus metrics, the live drift window, and the prediction log."""

from __future__ import annotations

import json
import logging
import sys
import threading
from collections import Counter as Tally
from collections import deque
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily

from newsops.profile import drift_scores

LATENCY_BUCKETS = (0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5)


class Monitor:
    """One per app. Prometheus reads drift on scrape, so predictions pay nothing for it."""

    def __init__(self, window: int, min_count: int, log_file: str = ""):
        self.registry = CollectorRegistry()
        self.min_count = min_count
        self._window: deque[dict] = deque(maxlen=window)
        self._profile: dict | None = None
        self._lock = threading.Lock()

        kw = {"registry": self.registry}
        self.requests = Counter("http_requests", "Requests", ["path", "status"], **kw)
        self.latency = Histogram("http_request_seconds", "Request latency", ["path"], buckets=LATENCY_BUCKETS, **kw)
        self.predictions = Counter("predictions", "Predictions", ["label", "version"], **kw)
        self.out_of_scope = Counter("predictions_out_of_scope", "Texts that are mostly not Urdu", **kw)
        self.confidence = Histogram(
            "prediction_confidence", "Top-class probability", buckets=[i / 10 for i in range(1, 11)], **kw
        )
        self.model_info = Gauge("model_info", "1 for the version being served", ["name", "version"], **kw)
        self.registry.register(self)
        self._log = self._make_logger(log_file)

    @staticmethod
    def _make_logger(log_file: str) -> logging.Logger:
        log = logging.Logger("predictions")  # not in the global logger tree, so apps don't share handlers
        handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            handlers.append(RotatingFileHandler(log_file, maxBytes=20_000_000, backupCount=5, encoding="utf-8"))
        for h in handlers:
            h.setFormatter(logging.Formatter("%(message)s"))
            log.addHandler(h)
        return log

    def set_model(self, name: str, version: str, profile: dict) -> None:
        """Start a fresh window: old predictions can't be compared with the new reference."""
        with self._lock:
            self._profile = profile
            self._window.clear()
        self.model_info.clear()
        self.model_info.labels(name, version).set(1)

    def record(self, items: list[dict]) -> None:
        """Each item: label, confidence, length, in_scope, version."""
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        for it in items:
            self.predictions.labels(it["label"], it["version"]).inc()
            self.confidence.observe(it["confidence"])
            if not it["in_scope"]:
                self.out_of_scope.inc()
            self._log.info(json.dumps({"ts": now, **it}))
        with self._lock:
            self._window.extend(items)

    def drift(self) -> dict:
        with self._lock:
            rows, profile = list(self._window), self._profile
        out = {"count": len(rows), "min_count": self.min_count, "ready": False, "psi": {}, "label_share": {}}
        if not rows or profile is None:
            return out
        tally = Tally(r["label"] for r in rows)
        out["label_share"] = {n: tally[n] / len(rows) for n in profile["label"]["names"]}
        out["reference_label_share"] = dict(
            zip(profile["label"]["names"], profile["label"]["share"], strict=True)
        )
        if len(rows) >= self.min_count:
            out["ready"] = True
            columns = ([r[k] for r in rows] for k in ("label", "confidence", "length"))
            out["psi"] = drift_scores(profile, *columns)
        return out

    def collect(self):
        """Called by Prometheus on scrape. PSI is left out until the window is big enough."""
        d = self.drift()
        size = GaugeMetricFamily("drift_window_predictions", "Predictions in the drift window")
        size.add_metric([], d["count"])
        yield size
        psi = GaugeMetricFamily("drift_psi", "PSI of live predictions against validation", labels=["signal"])
        for signal, value in d["psi"].items():
            psi.add_metric([signal], value)
        yield psi

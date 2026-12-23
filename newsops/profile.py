"""Drift maths, shared by training (build the reference) and serving (compare against it).

The reference is what the model's own predictions look like on the validation split:
which labels it picks, how confident it is, and how long the texts are. It is saved
inside the model, so a new model version always brings its own reference.

PSI (population stability index) compares two histograms:
    sum((live - ref) * ln(live / ref))
Usual reading: below 0.1 stable, 0.1 to 0.25 worth a look, above 0.25 drifted.
"""

from __future__ import annotations

import numpy as np

SIGNALS = ("label", "confidence", "length")
_EPS = 1e-3  # floor for empty bins, so one missing bin can't make PSI infinite


def _histogram(values, edges: list[float]) -> list[float]:
    """Share of values per bin. `edges` are inner edges; the outer bins are open."""
    bins = np.searchsorted(edges, np.asarray(values, dtype=float), side="right")
    return (np.bincount(bins, minlength=len(edges) + 1) / len(values)).tolist()


def _shares(labels, names: list[str]) -> list[float]:
    labels = list(labels)
    return [labels.count(n) / len(labels) for n in names]


def build_profile(labels, confidences, lengths, label_names: list[str], bins: int = 10) -> dict:
    """Reference histograms. Numeric bins are quantiles, so each holds about the same share."""
    quantiles = np.linspace(0, 1, bins + 1)[1:-1]
    profile = {"n": len(labels), "label": {"names": label_names, "share": _shares(labels, label_names)}}
    for name, values in (("confidence", confidences), ("length", lengths)):
        edges = np.unique(np.quantile(values, quantiles)).tolist()
        profile[name] = {"edges": edges, "share": _histogram(values, edges)}
    return profile


def psi(ref: list[float], live: list[float]) -> float:
    r = np.clip(ref, _EPS, None)
    q = np.clip(live, _EPS, None)
    r, q = r / r.sum(), q / q.sum()
    return float(np.sum((q - r) * np.log(q / r)))


def drift_scores(profile: dict, labels, confidences, lengths) -> dict[str, float]:
    """PSI per signal for a window of live predictions."""
    return {
        "label": psi(profile["label"]["share"], _shares(labels, profile["label"]["names"])),
        "confidence": psi(profile["confidence"]["share"], _histogram(confidences, profile["confidence"]["edges"])),
        "length": psi(profile["length"]["share"], _histogram(lengths, profile["length"]["edges"])),
    }

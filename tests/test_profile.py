import json

import numpy as np

from newsops.profile import build_profile, drift_scores, psi

LABELS = ["a", "b"]


def _sample(rng, n, p_a=0.7, scale=1.0):
    return (
        rng.choice(LABELS, n, p=[p_a, 1 - p_a]).tolist(),
        rng.beta(8, 2, n).tolist(),
        (rng.lognormal(6, 0.5, n) * scale).tolist(),
    )


def test_psi_known_value_and_zero_for_identical():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
    expected = 0.3 * np.log(0.8 / 0.5) + -0.3 * np.log(0.2 / 0.5)
    assert abs(psi([0.5, 0.5], [0.8, 0.2]) - expected) < 1e-9


def test_psi_is_finite_when_a_bin_is_empty():
    assert np.isfinite(psi([0.5, 0.5], [1.0, 0.0]))


def test_same_distribution_is_stable_and_a_shift_only_moves_its_own_signal():
    rng = np.random.default_rng(0)
    ref = json.loads(json.dumps(build_profile(*_sample(rng, 5000), LABELS)))  # must survive JSON
    same = drift_scores(ref, *_sample(rng, 1000))
    assert max(same.values()) < 0.1
    shorter = drift_scores(ref, *_sample(rng, 1000, scale=0.3))
    assert shorter["length"] > 0.25 and shorter["label"] < 0.1 and shorter["confidence"] < 0.1
    assert drift_scores(ref, *_sample(rng, 1000, p_a=0.2))["label"] > 0.25


def test_values_outside_the_reference_range_are_counted():
    ref = build_profile(["a"] * 100, [0.9] * 100, list(range(100)), ["a"])
    assert drift_scores(ref, ["a"] * 10, [0.9] * 10, [10_000] * 10)["length"] > 0.25


def test_noise_at_the_minimum_window_stays_below_the_alert_threshold():
    rng = np.random.default_rng(1)
    ref = build_profile(*_sample(rng, 10_000), LABELS)
    worst = [max(drift_scores(ref, *_sample(rng, 200)).values()) for _ in range(200)]
    assert np.quantile(worst, 0.99) < 0.25

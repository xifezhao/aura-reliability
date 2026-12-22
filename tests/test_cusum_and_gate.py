"""Unit tests for Holdout CUSUM and 18-feature Stability Gate."""

from __future__ import annotations

import numpy as np

from aura_reliability.data.loaders import _build_smoke_fixture
from aura_reliability.read_path.stability_gate import DeployableStabilityGate, StabilityGateFeatureExtractor
from aura_reliability.write_path.cusum import HoldoutCUSUM


def test_cusum_detects_abrupt_negative_drift():
    cusum = HoldoutCUSUM(delta_baseline=0.10, gamma_cusum=0.03, alarm_threshold_h=3.0)
    # Stationary positive stream -> should not alarm quickly
    for _ in range(30):
        assert not cusum.update(0.15)
    # Abrupt negative drift -> must trigger alarm
    triggered = False
    for _ in range(100):
        if cusum.update(-0.20):
            triggered = True
            break
    assert triggered


def test_stability_gate_extracts_18_features_and_fits():
    records = _build_smoke_fixture("webarena", 60)
    extractor = StabilityGateFeatureExtractor(proxy_model_id="unigram_cpu").fit(records[:30])
    X = extractor.transform(records[30:])
    assert X.shape == (30, 18)
    assert np.all(np.isfinite(X))

    emp_vars = [0.4 if r.metadata.get("smoke_unstable") else 0.0 for r in records]
    gate = DeployableStabilityGate(
        n_estimators=15, max_depth=3, min_child_samples=3, cv_folds=3, proxy_model_id="unigram_cpu", seed=42
    ).fit(records[:40], emp_vars[:40], tau_noise=0.01)
    diag = gate.evaluate_diagnostics(records[40:], emp_vars[40:], tau_noise=0.01)
    assert 0.0 <= diag["precision"] <= 1.0
    assert 0.0 <= diag["recall"] <= 1.0
    assert diag["median_cpu_latency_ms"] >= 0.0

"""Holdout-Monitored CUSUM Degradation Detection (Section 5.5, Eq. eq:cusum_stat)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass
class HoldoutCUSUM:
    """One-sided Page CUSUM detecting downward uplift drift below delta_baseline.

    C_r = max(0, C_{r-1} + (delta_baseline - Z_r^{hold}) - gamma_cusum), C_0 = 0.
    Triggers quarantine when C_r >= h.
    """

    delta_baseline: float
    gamma_cusum: float = 0.03
    alarm_threshold_h: float = 5.0
    c_stat: float = 0.0
    r: int = 0

    def update(self, z_hold: float) -> bool:
        self.r += 1
        self.c_stat = max(0.0, self.c_stat + (self.delta_baseline - float(z_hold)) - self.gamma_cusum)
        return self.c_stat >= self.alarm_threshold_h

    def run_stream(self, z_stream: Sequence[float]) -> Optional[int]:
        """Return first holdout index r (1-based) where alarm triggers, or None."""
        for z in z_stream:
            if self.update(float(z)):
                return self.r
        return None


def calibrate_cusum_threshold_arl0(
    gamma_cusum: float = 0.03,
    target_arl0: int = 5000,
    p0: float = 0.50,
    delta_true: float = 0.12,
    n_sims: int = 400,
    seed: int = 42,
) -> float:
    """Calibrate alarm threshold h via binary search so in-control ARL_0 >= target_arl0.

    Under in-control baseline delta_baseline == delta_true, Z_r^{hold} = Y_1 - Y_0 has mean delta_true.
    """
    rng = np.random.default_rng(seed)
    p1 = float(np.clip(p0 + delta_true, 0.0, 1.0))
    horizon = int(target_arl0 * 2)

    # Pre-sample paired outcomes for fast, deterministic binary search
    y1 = rng.binomial(1, p1, size=(n_sims, horizon))
    y0 = rng.binomial(1, p0, size=(n_sims, horizon))
    z_mat = (y1 - y0).astype(np.float64)
    increments = (delta_true - z_mat) - gamma_cusum

    # Compute running CUSUM trajectories once
    c_mat = np.zeros_like(increments)
    for t in range(horizon):
        prev = c_mat[:, t - 1] if t > 0 else 0.0
        c_mat[:, t] = np.maximum(0.0, prev + increments[:, t])

    def estimate_arl0(h: float) -> float:
        crossed = c_mat >= h
        any_cross = np.any(crossed, axis=1)
        first_idx = np.where(any_cross, np.argmax(crossed, axis=1) + 1, horizon)
        return float(np.mean(first_idx))

    lo, hi = 1.0, 20.0
    while estimate_arl0(hi) < target_arl0 and hi < 60.0:
        hi *= 1.5
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if estimate_arl0(mid) >= target_arl0:
            hi = mid
        else:
            lo = mid
    return float(hi)

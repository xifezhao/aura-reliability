"""Read-path semantic caching baselines: GPTCache, Unconditional CRC, Uncalibrated Cross-Encoder."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def evaluate_gptcache_baseline(
    cosine_sims_test: np.ndarray,
    losses_test: np.ndarray,
    tau_cos: float = 0.90,
    gate_mask_test: np.ndarray | None = None,
) -> Dict[str, float]:
    """Raw cosine thresholding (GPTCache) without hard invariant filtering or conformal calibration."""
    sims = np.asarray(cosine_sims_test, dtype=np.float64)
    losses = np.asarray(losses_test, dtype=np.int64)
    n_total = len(sims)
    gmask = np.ones(n_total, dtype=bool) if gate_mask_test is None else np.asarray(gate_mask_test, dtype=bool)
    n_gated = int(np.sum(gmask))

    admitted_all = sims >= tau_cos
    admitted_gated = gmask & admitted_all

    n_hits_gated = int(np.sum(admitted_gated))
    n_false_gated = int(np.sum(losses[admitted_gated])) if n_hits_gated > 0 else 0
    r_sel = float(n_false_gated / n_hits_gated) if n_hits_gated > 0 else 0.0

    return {
        "r_sel": r_sel,
        "gated_hit_rate": float(n_hits_gated / n_gated) if n_gated > 0 else 0.0,
        "overall_hit_rate": float(np.sum(admitted_all) / n_total) if n_total > 0 else 0.0,
        "n_hits": n_hits_gated,
        "n_false_hits": n_false_gated,
    }


def calibrate_unconditional_crc(
    scores_cal: np.ndarray,
    losses_cal: np.ndarray,
    hard_pass_cal: np.ndarray,
    grid: Sequence[float],
    epsilon_risk: float,
) -> float:
    """Standard Unconditional Conformal Risk Control (Angelopoulos et al., 2024).

    Bounds marginal risk E[L_i(lambda) * Gamma_lambda] <= epsilon_risk via:
        (sum_{i=1}^N L_i(lambda) * Gamma_lambda + B) / (N + 1) <= epsilon_risk, with B = 1.
    Note: Does NOT condition on cache admission Gamma_lambda = 1 or stability gate g_psi = 1.
    """
    scores = np.asarray(scores_cal, dtype=np.float64)
    losses = np.asarray(losses_cal, dtype=np.float64)
    hard_pass = np.asarray(hard_pass_cal, dtype=bool)
    n = len(scores)
    if n == 0:
        return 0.0

    lambda_hat = 0.0
    for lam in sorted(float(x) for x in grid):
        admitted = hard_pass & (scores <= lam)
        marginal_loss_sum = float(np.sum(losses[admitted]))
        crc_upper = (marginal_loss_sum + 1.0) / (n + 1.0)
        if crc_upper <= epsilon_risk:
            lambda_hat = lam
        else:
            break
    return lambda_hat


def calibrate_uncalibrated_cross_encoder(
    scores_train: np.ndarray,
    losses_train: np.ndarray,
    hard_pass_train: np.ndarray,
    grid: Sequence[float],
    epsilon_risk: float,
    gate_mask_train: np.ndarray | None = None,
) -> float:
    """Uncalibrated Cross-Encoder baseline: picks largest threshold on D_train with empirical R_sel <= epsilon."""
    scores = np.asarray(scores_train, dtype=np.float64)
    losses = np.asarray(losses_train, dtype=np.float64)
    hard_pass = np.asarray(hard_pass_train, dtype=bool)
    if gate_mask_train is not None:
        gmask = np.asarray(gate_mask_train, dtype=bool)
        scores = scores[gmask]
        losses = losses[gmask]
        hard_pass = hard_pass[gmask]

    lambda_hat = 0.0
    for lam in sorted(float(x) for x in grid):
        admitted = hard_pass & (scores <= lam)
        n_hits = int(np.sum(admitted))
        if n_hits == 0:
            continue
        emp_r_sel = float(np.sum(losses[admitted]) / n_hits)
        if emp_r_sel <= epsilon_risk:
            lambda_hat = lam
    return lambda_hat

"""Selective Conformal Risk Control via Learn-then-Test (Algorithm 1) & Appendix B bounds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binom


@dataclass
class LTTResult:
    lambda_sel: float
    accepted_grid: List[float]
    p_values: List[float]
    hit_counts: List[int]
    false_hit_counts: List[int]
    stopped_index: Optional[int]


def exact_binomial_pvalue(k_false: int, n_hits: int, epsilon_risk: float) -> float:
    """Exact lower-tail Binomial p-value (Eq. eq:binom_pvalue).

    Returns 1.0 when n_hits == 0 (fail-closed convention).
    """
    if not (0.0 < epsilon_risk < 1.0):
        raise ValueError(f"epsilon_risk must be in (0, 1), got {epsilon_risk}")
    if n_hits < 0 or k_false < 0 or k_false > n_hits:
        raise ValueError(f"Invalid counts: k_false={k_false}, n_hits={n_hits}")
    if n_hits == 0:
        return 1.0
    return float(binom.cdf(k_false, n_hits, epsilon_risk))


def build_candidate_grid_from_train(
    train_scores: np.ndarray,
    train_hard_pass: np.ndarray,
    grid_size: int = 50,
    min_train_quantile: float = 0.22,
    max_train_quantile: float = 0.99,
) -> np.ndarray:
    """Build strictly increasing candidate grid Lambda on D_train only (Remark rem:grid_init).

    Never touches D_cal or D_test.
    """
    valid_scores = np.asarray(train_scores, dtype=np.float64)[np.asarray(train_hard_pass, dtype=bool)]
    valid_scores = valid_scores[np.isfinite(valid_scores)]
    if valid_scores.size == 0:
        return np.linspace(0.02, 0.98, grid_size, dtype=np.float64)
    qs = np.linspace(min_train_quantile, max_train_quantile, grid_size)
    grid = np.quantile(valid_scores, qs)
    grid = np.unique(np.clip(grid, 1e-6, 1.0))
    if grid.size == 0:
        return np.array([0.05], dtype=np.float64)
    return grid


def fixed_sequence_testing_ltt(
    scores_cal: np.ndarray,
    losses_cal: np.ndarray,
    hard_pass_cal: np.ndarray,
    grid: Sequence[float],
    epsilon_risk: float,
    delta_risk: float,
    gate_mask_cal: Optional[np.ndarray] = None,
) -> LTTResult:
    """Algorithm 1: Fixed Sequence Testing for Selective Semantic Caching.

    Args:
        scores_cal: Non-substitutability scores s_theta(q_i, q_i^*) in [0, 1] on D_cal.
        losses_cal: Binary substitution losses L_i in {0, 1} on D_cal.
        hard_pass_cal: Boolean indicator of hard invariant pass (ACL, ENV, Slots, Version).
        grid: Strictly increasing pre-specified candidate grid Lambda = {lambda_1 < ... < lambda_M}.
        epsilon_risk: Target selective risk bound in (0, 1).
        delta_risk: Failure probability bound in (0, 1).
        gate_mask_cal: Optional boolean mask for g_psi(q_i) == 1. If None, uses all samples.
    """
    scores = np.asarray(scores_cal, dtype=np.float64)
    losses = np.asarray(losses_cal, dtype=np.int64)
    hard_pass = np.asarray(hard_pass_cal, dtype=bool)
    if gate_mask_cal is not None:
        mask = np.asarray(gate_mask_cal, dtype=bool)
        scores = scores[mask]
        losses = losses[mask]
        hard_pass = hard_pass[mask]

    sorted_grid = sorted(float(x) for x in grid)
    lambda_sel = 0.0
    accepted: List[float] = []
    p_values: List[float] = []
    hit_counts: List[int] = []
    false_hit_counts: List[int] = []
    stopped_index: Optional[int] = None

    for j, lam in enumerate(sorted_grid):
        admitted = hard_pass & (scores <= lam)
        n_j = int(np.sum(admitted))
        k_j = int(np.sum(losses[admitted])) if n_j > 0 else 0
        p_j = exact_binomial_pvalue(k_j, n_j, epsilon_risk)

        hit_counts.append(n_j)
        false_hit_counts.append(k_j)
        p_values.append(p_j)

        if p_j <= delta_risk:
            accepted.append(lam)
            lambda_sel = lam
        else:
            stopped_index = j
            break

    return LTTResult(
        lambda_sel=lambda_sel,
        accepted_grid=accepted,
        p_values=p_values,
        hit_counts=hit_counts,
        false_hit_counts=false_hit_counts,
        stopped_index=stopped_index,
    )


def evaluate_selective_risk(
    scores_test: np.ndarray,
    losses_test: np.ndarray,
    hard_pass_test: np.ndarray,
    lambda_hat: float,
    gate_mask_test: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluate empirical selective risk R_sel, gated hit rate, and overall hit rate on D_test."""
    scores = np.asarray(scores_test, dtype=np.float64)
    losses = np.asarray(losses_test, dtype=np.int64)
    hard_pass = np.asarray(hard_pass_test, dtype=bool)
    n_total = len(scores)

    if gate_mask_test is not None:
        gmask = np.asarray(gate_mask_test, dtype=bool)
    else:
        gmask = np.ones(n_total, dtype=bool)

    n_gated = int(np.sum(gmask))
    if lambda_hat <= 0.0 or n_gated == 0:
        return {
            "r_sel": 0.0,
            "gated_hit_rate": 0.0,
            "overall_hit_rate": 0.0,
            "n_hits": 0,
            "n_false_hits": 0,
            "n_gated": n_gated,
            "n_total": n_total,
        }

    admitted = gmask & hard_pass & (scores <= lambda_hat)
    n_hits = int(np.sum(admitted))
    n_false = int(np.sum(losses[admitted])) if n_hits > 0 else 0
    r_sel = float(n_false / n_hits) if n_hits > 0 else 0.0
    return {
        "r_sel": r_sel,
        "gated_hit_rate": float(n_hits / n_gated) if n_gated > 0 else 0.0,
        "overall_hit_rate": float(n_hits / n_total) if n_total > 0 else 0.0,
        "n_hits": n_hits,
        "n_false_hits": n_false,
        "n_gated": n_gated,
        "n_total": n_total,
    }


def mondrian_ltt_calibrate(
    scores_cal: np.ndarray,
    losses_cal: np.ndarray,
    hard_pass_cal: np.ndarray,
    strata_cal: Sequence[str],
    grid: Sequence[float],
    epsilon_risk: float,
    delta_risk: float,
    gate_mask_cal: Optional[np.ndarray] = None,
) -> Dict[str, LTTResult]:
    """Per-stratum Mondrian Selective LTT calibration (Section 4.1)."""
    strata_arr = np.asarray(strata_cal)
    results: Dict[str, LTTResult] = {}
    for stratum in sorted(set(strata_arr.tolist())):
        smask = strata_arr == stratum
        gmask = smask if gate_mask_cal is None else (smask & np.asarray(gate_mask_cal, dtype=bool))
        results[stratum] = fixed_sequence_testing_ltt(
            scores_cal=scores_cal,
            losses_cal=losses_cal,
            hard_pass_cal=hard_pass_cal,
            grid=grid,
            epsilon_risk=epsilon_risk,
            delta_risk=delta_risk,
            gate_mask_cal=gmask,
        )
    return results


# ----------------------------------------------------------------------
# Appendix B: Exact Sample Complexity Formulas
# ----------------------------------------------------------------------


def exact_zero_error_nmin(epsilon_risk: float, delta_risk: float) -> int:
    """Proposition B.1 Eq. (app:eq_exact_nmin)."""
    return int(math.ceil(math.log(1.0 / delta_risk) / math.log(1.0 / (1.0 - epsilon_risk))))


def closed_form_zero_error_nmin(epsilon_risk: float, delta_risk: float) -> int:
    """Sufficient closed-form bound ceil(ln(1/delta) / eps)."""
    return int(math.ceil(math.log(1.0 / delta_risk) / epsilon_risk))


def bernoulli_kl(a: float, b: float) -> float:
    if a <= 0.0:
        return math.log(1.0 / (1.0 - b))
    if a >= 1.0:
        return math.log(1.0 / b)
    return a * math.log(a / b) + (1.0 - a) * math.log((1.0 - a) / (1.0 - b))


def kl_nonzero_nsuff(r_hat: float, epsilon_risk: float, delta_risk: float) -> int:
    """Appendix B.2 Eq. (app:eq_kl_nsuff) for 0 <= r_hat < epsilon_risk."""
    if not (0.0 <= r_hat < epsilon_risk < 1.0):
        raise ValueError("Require 0 <= r_hat < epsilon_risk < 1")
    return int(math.ceil(math.log(1.0 / delta_risk) / bernoulli_kl(r_hat, epsilon_risk)))


def total_gated_budget_Nmin(n_req: int, p_hit: float, eta: float) -> int:
    """Proposition B.2 Eq. (app:eq_total_Nmin)."""
    if n_req < 1 or not (0.0 < p_hit <= 1.0) or not (0.0 < eta < 1.0):
        raise ValueError("Invalid parameters for total_gated_budget_Nmin")
    log_term = math.log(1.0 / eta)
    mu = n_req + log_term + math.sqrt(log_term**2 + 2.0 * n_req * log_term)
    return int(math.ceil(mu / p_hit))

"""Unit tests for Betting Supermartingales (Lemma 5.1, Theorem 5.1) and e-LOND (Theorem 5.2)."""

from __future__ import annotations

import numpy as np

from aura_reliability.write_path.betting_martingale import BettingSupermartingale, invert_betting_lcb, run_betting_stream
from aura_reliability.write_path.elond import ELONDController, decay_beta


def test_betting_supermartingale_strict_positivity_and_predictability():
    """Verify Lemma 5.1: wealth remains strictly positive even under worst-case Z_i = -1 for mixture, ONS & plug-in."""
    for strat in ("mixture", "ons", "plugin"):
        bm = BettingSupermartingale(delta_threshold=0.02, c_max=0.75, strategy=strat)
        for _ in range(50):
            bm.update(1.0)
            w = bm.update(-1.0)
            assert w > 0.0
            assert bm.next_bet() <= bm.max_safe_lambda + 1e-12
            assert bm.next_bet() >= 0.0


def test_supermartingale_expectation_under_null():
    """Verify E_{H_0}[E_tau] <= 1 and Ville's inequality P(exists s: E_s >= 1/alpha) <= alpha."""
    rng = np.random.default_rng(123)
    delta_thr = 0.02
    p0 = 0.50
    p1 = p0 + delta_thr  # Exact boundary null
    n_sims = 400
    e_vals = []
    rejections = 0
    for _ in range(n_sims):
        z = (rng.binomial(1, p1, size=150) - rng.binomial(1, p0, size=150)).astype(np.float64)
        res = run_betting_stream(z, delta_threshold=delta_thr, alpha_stat=0.05, c_max=0.75)
        e_vals.append(res["e_value"])
        if res["rejected"]:
            rejections += 1
    # Under H_0: empirical mean e-value should be near or <= 1, Type-I error <= 0.05 (with small MC margin)
    assert float(np.mean(e_vals)) <= 1.25
    assert rejections / n_sims <= 0.08


def test_decay_sequences_sum_at_most_one():
    """Verify sum_{t=1}^T beta_t <= 1 for both quadratic and slow decay schedules."""
    s_quad = sum(decay_beta(t, "quadratic") for t in range(1, 50_000))
    s_slow = sum(decay_beta(t, "slow") for t in range(1, 50_000))
    assert 0.99 < s_quad <= 1.0 + 1e-12
    assert 0.50 < s_slow <= 1.0 + 1e-12


def test_elond_pointwise_inequality():
    """Verify deterministic pointwise inequality Eq. (eq:elond_pointwise):
        R_t / max(1, R(T)) <= beta_t * alpha_stat * E_t for every t <= T.
    """
    rng = np.random.default_rng(7)
    alpha_stat = 0.05
    ctrl = ELONDController(alpha_stat=alpha_stat, schedule="slow")
    T = 200
    e_vals = rng.exponential(scale=10.0, size=T)
    decisions = []
    for e in e_vals:
        d, _ = ctrl.step(float(e))
        decisions.append(d)
    total_r = max(1, sum(decisions))
    for t_idx in range(T):
        t = t_idx + 1
        lhs = decisions[t_idx] / total_r
        rhs = decay_beta(t, "slow") * alpha_stat * e_vals[t_idx]
        assert lhs <= rhs + 1e-12


def test_lcb_inversion_is_below_sample_mean():
    """LCB_promote must lie strictly below the empirical sample mean on finite samples."""
    rng = np.random.default_rng(99)
    z = (rng.binomial(1, 0.65, size=120) - rng.binomial(1, 0.50, size=120)).astype(np.float64)
    lcb = invert_betting_lcb(z, alpha_lcb=0.05, c_max=0.75)
    assert -1.0 <= lcb < float(np.mean(z))

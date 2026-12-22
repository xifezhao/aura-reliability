"""Unit tests for Selective LTT (Algorithm 1), Binomial p-values, and Appendix B bounds."""

from __future__ import annotations

import math
import numpy as np
import pytest

from aura_reliability.read_path.selective_ltt import (
    closed_form_zero_error_nmin,
    exact_binomial_pvalue,
    exact_zero_error_nmin,
    fixed_sequence_testing_ltt,
    kl_nonzero_nsuff,
    total_gated_budget_Nmin,
)


def test_zero_hits_returns_pvalue_one():
    """Appendix B.4(1): n_j = 0 => p_j = 1."""
    assert exact_binomial_pvalue(0, 0, 0.01) == 1.0
    assert exact_binomial_pvalue(0, 0, 0.05) == 1.0


def test_exact_zero_error_sample_complexity_table4():
    """Verify every cell of Appendix B Table 4 against Proposition B.1 Eq. (app:eq_exact_nmin)."""
    expected = {
        (0.05, 0.05): (59, 60),
        (0.02, 0.05): (149, 150),
        (0.01, 0.05): (299, 300),
        (0.005, 0.05): (598, 600),
        (0.05, 0.01): (90, 93),
        (0.02, 0.01): (228, 231),
        (0.01, 0.01): (459, 461),
        (0.005, 0.01): (919, 922),
    }
    for (eps, delta), (exp_exact, exp_closed) in expected.items():
        assert exact_zero_error_nmin(eps, delta) == exp_exact
        assert closed_form_zero_error_nmin(eps, delta) == exp_closed
        # Necessary & sufficient check: p(0, nmin, eps) <= delta < p(0, nmin-1, eps)
        assert exact_binomial_pvalue(0, exp_exact, eps) <= delta
        assert exact_binomial_pvalue(0, exp_exact - 1, eps) > delta


def test_prop_b2_total_gated_budget():
    """Verify Appendix B.3 example: n_req=299, p_hit=0.35, eta=0.05 -> N_min=985."""
    assert total_gated_budget_Nmin(299, 0.35, 0.05) == 985


def test_kl_nonzero_matches_zero_error_limit():
    assert kl_nonzero_nsuff(0.0, 0.02, 0.05) == exact_zero_error_nmin(0.02, 0.05)


def test_fst_empty_accepted_set_fails_closed():
    """Appendix B.4(2): When p_1 > delta_risk, Algorithm 1 returns lambda_sel = 0.0."""
    scores = np.array([0.1, 0.2, 0.3])
    losses = np.array([0, 0, 0])
    hard_pass = np.array([True, True, True])
    # Only 3 samples -> cannot certify eps=0.01 at delta=0.05 (needs 299)
    res = fixed_sequence_testing_ltt(scores, losses, hard_pass, grid=[0.15, 0.25, 0.35], epsilon_risk=0.01, delta_risk=0.05)
    assert res.lambda_sel == 0.0
    assert res.accepted_grid == []
    assert res.stopped_index == 0


def test_fst_stops_at_first_non_rejection():
    """Algorithm 1 must halt immediately at the first index where p_j > delta_risk."""
    # Construct 100 clean hits at s <= 0.1, then 30 bad hits at s in (0.1, 0.2], then 500 clean hits at s in (0.2, 0.3]
    scores = np.concatenate([np.full(100, 0.05), np.full(30, 0.15), np.full(500, 0.25)])
    losses = np.concatenate([np.zeros(100, dtype=int), np.ones(30, dtype=int), np.zeros(500, dtype=int)])
    hard_pass = np.ones_like(losses, dtype=bool)
    res = fixed_sequence_testing_ltt(scores, losses, hard_pass, grid=[0.10, 0.20, 0.30], epsilon_risk=0.05, delta_risk=0.05)
    # j=0 (lam=0.10): 100 hits, 0 errors -> p_0 = 0.95^100 = 0.0059 <= 0.05 (accept)
    # j=1 (lam=0.20): 130 hits, 30 errors -> p_1 ~ 1.0 > 0.05 (STOP!)
    # Even though j=2 (lam=0.30) would have 30/630 = 4.76%, FST must NOT evaluate/accept j=2
    assert res.lambda_sel == 0.10
    assert res.accepted_grid == [0.10]
    assert res.stopped_index == 1

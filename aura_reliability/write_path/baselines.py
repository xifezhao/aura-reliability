"""Write-path baselines: Peeked z/t-test, Peeked Beta-Binomial, Peeked Offline BH, Oracle BH."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm, t as student_t


def run_peeked_ttest(
    payoffs: Sequence[float],
    delta_threshold: float = 0.02,
    alpha_stat: float = 0.05,
    min_samples: int = 10,
) -> dict:
    """Vectorized continuously peeked one-sided t-test on paired differences Z_s."""
    z = np.asarray(payoffs, dtype=np.float64)
    n = len(z)
    if n < min_samples:
        return {"rejected": False, "stopping_time": n, "min_pvalue": 1.0}

    s_arr = np.arange(min_samples, n + 1, dtype=np.float64)
    csum = np.cumsum(z)[min_samples - 1 :]
    csum2 = np.cumsum(z * z)[min_samples - 1 :]
    means = csum / s_arr
    # Sample variance with ddof=1: (sum(z^2) - n * mean^2) / (n - 1)
    var = np.maximum(0.0, (csum2 - s_arr * means * means) / (s_arr - 1.0))
    stds = np.sqrt(var)

    pvals = np.ones_like(means)
    pos_std = stds > 1e-12
    t_stats = np.zeros_like(means)
    t_stats[pos_std] = (means[pos_std] - delta_threshold) / (stds[pos_std] / np.sqrt(s_arr[pos_std]))
    pvals[pos_std] = 1.0 - student_t.cdf(t_stats[pos_std], df=s_arr[pos_std] - 1.0)
    zero_std_pos = (~pos_std) & (means > delta_threshold)
    pvals[zero_std_pos] = 0.0

    min_p = float(np.min(pvals))
    hits = np.where(pvals <= alpha_stat)[0]
    stopped_at: Optional[int] = int(min_samples + hits[0]) if hits.size > 0 else None
    return {
        "rejected": stopped_at is not None,
        "stopping_time": stopped_at if stopped_at is not None else n,
        "min_pvalue": min_p,
    }


def run_peeked_beta_binomial(
    y1: Sequence[int],
    y0: Sequence[int],
    delta_threshold: float = 0.02,
    alpha_stat: float = 0.05,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    min_samples: int = 10,
) -> dict:
    """Ad-hoc continuously monitored conjugate Beta-Binomial posterior probability test.

    Promotes as soon as P(theta_1 - theta_0 > delta_threshold | D_s) >= 1 - alpha_stat,
    computed via normal approximation to the difference of independent Beta posteriors.
    """
    y1_arr = np.asarray(y1, dtype=np.int64)
    y0_arr = np.asarray(y0, dtype=np.int64)
    n = len(y1_arr)
    stopped_at: Optional[int] = None
    max_post_prob = 0.0

    c1 = np.cumsum(y1_arr)
    c0 = np.cumsum(y0_arr)
    for s in range(min_samples, n + 1):
        a1, b1 = prior_a + c1[s - 1], prior_b + (s - c1[s - 1])
        a0, b0 = prior_a + c0[s - 1], prior_b + (s - c0[s - 1])
        m1 = a1 / (a1 + b1)
        m0 = a0 / (a0 + b0)
        v1 = (a1 * b1) / (((a1 + b1) ** 2) * (a1 + b1 + 1.0))
        v0 = (a0 * b0) / (((a0 + b0) ** 2) * (a0 + b0 + 1.0))
        se = np.sqrt(v1 + v0)
        post_prob = float(1.0 - norm.cdf((delta_threshold - (m1 - m0)) / max(se, 1e-12)))
        if post_prob > max_post_prob:
            max_post_prob = post_prob
        if post_prob >= 1.0 - alpha_stat and stopped_at is None:
            stopped_at = s
            break
    return {
        "rejected": stopped_at is not None,
        "stopping_time": stopped_at if stopped_at is not None else n,
        "max_post_prob": max_post_prob,
    }


def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> np.ndarray:
    """Standard offline Benjamini-Hochberg step-up procedure."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked_p = p[order]
    thresholds = alpha * np.arange(1, m + 1) / m
    passed = np.where(ranked_p <= thresholds)[0]
    rejected = np.zeros(m, dtype=bool)
    if passed.size > 0:
        k_max = int(passed[-1])
        rejected[order[: k_max + 1]] = True
    return rejected


def fixed_horizon_ttest_pvalue(payoffs: Sequence[float], delta_threshold: float = 0.02) -> float:
    """Single fixed-horizon one-sided t-test p-value (for Oracle Offline BH reference)."""
    z = np.asarray(payoffs, dtype=np.float64)
    n = len(z)
    if n < 2:
        return 1.0
    mean = float(np.mean(z))
    std = float(np.std(z, ddof=1))
    if std <= 1e-12:
        return 0.0 if mean > delta_threshold else 1.0
    t_stat = (mean - delta_threshold) / (std / np.sqrt(n))
    return float(1.0 - student_t.cdf(t_stat, df=n - 1))

"""Betting Supermartingales for Bounded Payoff Streams (Sections 5.2 - 5.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np


DEFAULT_MIXTURE_GRID: Tuple[float, ...] = (0.10, 0.22, 0.40)


@dataclass
class BettingSupermartingale:
    """O(1)-memory betting supermartingale tracked in log-wealth space.

    Implements Eq. (eq:wealth_process) and parameter-free betting rules:
        E_s = prod_{i=1}^s (1 + lambda_i * (Z_i - delta_threshold)), Z_i in [-1, 1].
    Supports strategy in {"mixture", "ons", "plugin", "fixed"}:
      - "mixture": 3-point uniform mixture supermartingale E_s = (1/K) sum_k E_s(lambda_k)
        over lambda_k in {0.10, 0.22, 0.40}, achieving O(1) memory and constant ln(K) regret
        against the hindsight-optimal fixed bet across weak, moderate, and strong uplift regimes.
      - "ons": Damped Online Newton Step predictable betting.
      - "plugin": Empirical variance-adaptive plug-in rule.
      - "fixed": Constant betting fraction fixed_lambda.
    """

    delta_threshold: float = 0.02
    c_max: float = 0.75
    fixed_lambda: Optional[float] = None
    strategy: str = "mixture"
    mixture_grid: Tuple[float, ...] = DEFAULT_MIXTURE_GRID

    # O(1) sufficient statistics
    s: int = 0
    sum_z: float = 0.0
    sum_sq_dev: float = 0.0
    log_wealth: float = 0.0
    max_log_wealth: float = 0.0
    # O(1) ONS state
    ons_lam_scaled: float = 0.0
    ons_a: float = 5.0
    # O(K) = O(1) mixture log-wealth vector
    mix_log_wealth: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.mix_log_wealth is None:
            self.mix_log_wealth = np.zeros(len(self.mixture_grid), dtype=np.float64)

    @property
    def max_safe_lambda(self) -> float:
        return self.c_max / (1.0 + self.delta_threshold)

    @property
    def wealth(self) -> float:
        return float(math.exp(min(self.log_wealth, 700.0)))

    @property
    def anytime_pvalue(self) -> float:
        return float(min(1.0, math.exp(-self.max_log_wealth)))

    def next_bet(self) -> float:
        """Compute F_{i-1}-measurable predictable betting fraction lambda_i."""
        if self.fixed_lambda is not None or self.strategy == "fixed":
            lam = float(self.fixed_lambda if self.fixed_lambda is not None else 0.25)
            return float(np.clip(lam, 0.0, self.max_safe_lambda))

        if self.strategy == "mixture":
            # Equivalent predictable wealth-weighted bet E_{s-1}-average of grid bets
            assert self.mix_log_wealth is not None
            m = float(np.max(self.mix_log_wealth))
            w = np.exp(self.mix_log_wealth - m)
            w = w / np.sum(w)
            safe_grid = np.clip(np.asarray(self.mixture_grid, dtype=np.float64), 0.0, self.max_safe_lambda)
            return float(np.dot(w, safe_grid))

        if self.strategy == "ons":
            return float(np.clip(self.ons_lam_scaled / (1.0 + self.delta_threshold), 0.0, self.max_safe_lambda))

        # Empirical variance-adaptive plug-in rule
        i = self.s + 1
        mu_hat = self.sum_z / i
        var_hat = (1.0 + self.sum_sq_dev) / i
        diff = mu_hat - self.delta_threshold
        if diff <= 0.0:
            return 0.0
        raw = diff / (var_hat + diff * diff)
        return float(np.clip(raw, 0.0, self.max_safe_lambda))

    def update(self, z_i: float) -> float:
        """Observe Z_i in [-1, 1], update wealth and O(1) sufficient statistics, return current wealth."""
        if z_i < -1.0 - 1e-12 or z_i > 1.0 + 1e-12:
            raise ValueError(f"Payoff Z_i must lie in [-1, 1], got {z_i}")
        z_i = float(np.clip(z_i, -1.0, 1.0))

        # Predictable bet uses strictly past information F_{i-1}
        lam_i = self.next_bet()
        centered = z_i - self.delta_threshold
        factor = 1.0 + lam_i * centered
        if factor <= 0.0:
            raise RuntimeError(f"Non-positive wealth factor {factor} (lam={lam_i}, z={z_i})")

        if self.strategy == "mixture" and self.fixed_lambda is None:
            assert self.mix_log_wealth is not None
            safe_grid = np.clip(np.asarray(self.mixture_grid, dtype=np.float64), 0.0, self.max_safe_lambda)
            self.mix_log_wealth += np.log(1.0 + safe_grid * centered)
            m = float(np.max(self.mix_log_wealth))
            self.log_wealth = m + math.log(float(np.mean(np.exp(self.mix_log_wealth - m))))
        else:
            self.log_wealth += math.log(factor)

        if self.log_wealth > self.max_log_wealth:
            self.max_log_wealth = self.log_wealth

        # Update damped ONS O(1) state using normalized payoff x_i in [-1, 1]
        x_i = centered / (1.0 + self.delta_threshold)
        denom = max(1e-9, 1.0 + self.ons_lam_scaled * x_i)
        grad = x_i / denom
        self.ons_a += grad * grad
        step = 0.5 * (grad / self.ons_a)
        self.ons_lam_scaled = float(np.clip(self.ons_lam_scaled + step, 0.0, min(0.45, self.c_max)))

        # Update running mean/variance sufficient statistics
        mu_prev = self.sum_z / (self.s + 1)
        self.sum_sq_dev += (z_i - mu_prev) ** 2
        self.sum_z += z_i
        self.s += 1
        return self.wealth


def run_betting_stream(
    payoffs: Sequence[float],
    delta_threshold: float = 0.02,
    alpha_stat: float = 0.05,
    c_max: float = 0.75,
    fixed_lambda: Optional[float] = None,
    strategy: str = "mixture",
) -> dict:
    """Run a betting supermartingale over a payoff sequence and stop upon crossing 1/alpha_stat."""
    bm = BettingSupermartingale(
        delta_threshold=delta_threshold,
        c_max=c_max,
        fixed_lambda=fixed_lambda,
        strategy=strategy,
    )
    log_barrier = math.log(1.0 / alpha_stat)
    stopped_at: Optional[int] = None
    for idx, z in enumerate(payoffs, start=1):
        bm.update(float(z))
        if bm.log_wealth >= log_barrier:
            stopped_at = idx
            break
    return {
        "rejected": stopped_at is not None,
        "stopping_time": stopped_at if stopped_at is not None else len(payoffs),
        "e_value": bm.wealth,
        "log_e_value": bm.log_wealth,
        "anytime_pvalue": bm.anytime_pvalue,
    }


def invert_betting_lcb(
    payoffs: Sequence[float],
    alpha_lcb: float = 0.05,
    c_max: float = 0.75,
    tol: float = 1e-4,
    strategy: str = "mixture",
) -> float:
    """Invert the betting supermartingale to compute LCB_promote (Section 5.5, Eq. eq:lcb_baseline).

    LCB_promote = inf { delta in [-1, 1] : max_{1 <= s <= tau} E_s(delta) < 1 / alpha_lcb }.
    Because E_s(delta) is decreasing in delta (for positive bets), bisection finds the exact boundary.
    """
    z_arr = np.asarray(payoffs, dtype=np.float64)
    if z_arr.size == 0:
        return -1.0
    log_barrier = math.log(1.0 / alpha_lcb)

    def max_log_wealth_at(delta: float) -> float:
        bm = BettingSupermartingale(delta_threshold=delta, c_max=c_max, strategy=strategy)
        for z in z_arr:
            bm.update(float(z))
        return bm.max_log_wealth

    lo, hi = -0.999, 0.999
    if max_log_wealth_at(lo) < log_barrier:
        return -1.0
    if max_log_wealth_at(hi) >= log_barrier:
        return 1.0

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if max_log_wealth_at(mid) >= log_barrier:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(lo)

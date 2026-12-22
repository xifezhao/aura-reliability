"""Online False Discovery Rate (FDR) Control with e-LOND (Section 5.4, Theorem 5.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List


def _compute_slow_decay_norm(n_exact: int = 200_000) -> float:
    """Compute rigorous upper bound on sum_{t=1}^{infty} 1 / (t * ln(t + 2)^2).

    Sum exact terms for t = 1..n_exact and add exact integral upper bound
    int_{n_exact}^{infty} dx / (x * ln(x)^2) = 1 / ln(n_exact) so sum_{t=1}^infty beta_t <= 1.
    """
    s = 0.0
    for t in range(1, n_exact + 1):
        ln_val = math.log(t + 2.0)
        s += 1.0 / (t * ln_val * ln_val)
    tail_upper = 1.0 / math.log(float(n_exact))
    return s + tail_upper


_SLOW_DECAY_NORM = _compute_slow_decay_norm()


def decay_beta(t: int, schedule: str = "quadratic") -> float:
    """Deterministic decay sequence beta_t satisfying sum_{t=1}^{infty} beta_t <= 1."""
    if t < 1:
        raise ValueError(f"Arrival index t must be >= 1, got {t}")
    if schedule == "quadratic":
        return 6.0 / (math.pi * math.pi * t * t)
    if schedule == "slow":
        ln_val = math.log(t + 2.0)
        return (1.0 / (t * ln_val * ln_val)) / _SLOW_DECAY_NORM
    raise ValueError(f"Unknown decay schedule: {schedule}")


@dataclass
class ELONDController:
    """e-LOND online multiple testing controller (Xu & Ramdas, 2024)."""

    alpha_stat: float = 0.05
    schedule: str = "quadratic"
    t: int = 0
    num_discoveries: int = 0
    history_alpha: List[float] = field(default_factory=list)
    history_decisions: List[int] = field(default_factory=list)

    def next_threshold(self) -> float:
        """Assign dynamic significance level alpha_t = beta_t * alpha_stat * (1 + R(t-1)) (Eq. eq:elond_alpha)."""
        next_t = self.t + 1
        beta_t = decay_beta(next_t, self.schedule)
        alpha_t = min(1.0, beta_t * self.alpha_stat * (1 + self.num_discoveries))
        return float(alpha_t)

    def step(self, e_value: float) -> tuple[int, float]:
        """Evaluate stopped e-value E_{tau_t}(c_t) against 1/alpha_t and record irrevocable decision R_t."""
        if e_value < 0.0:
            raise ValueError(f"e_value must be non-negative, got {e_value}")
        alpha_t = self.next_threshold()
        self.t += 1
        decision = 1 if (alpha_t > 0.0 and e_value >= 1.0 / alpha_t) else 0
        self.num_discoveries += decision
        self.history_alpha.append(alpha_t)
        self.history_decisions.append(decision)
        return decision, alpha_t

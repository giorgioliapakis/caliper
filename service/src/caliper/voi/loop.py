"""Growth loops: a test's window misses loop value that arrives after it (D240, D241).

A brand with a referral or word-of-mouth loop gives its loop gain k (each unit brings k
more, later), how sure it is (`sd_log_k`, the error of log k) and the loop's delay
(`kernel`, the daily distribution of time from a unit to the units it brings; or a mean
lag, read as a geometric delay). The window factor c(L) = L / ((1 - k) W(L)) is the
long-run total over what an L-day window sees, W from the loop's renewal equation;
the lab's `caliper_sim.lab.longrun.window_multiplier`, checked there against simulator
interventions within 1.5%. Quantiles of the brand's belief about k give quantiles of c,
which the VOI engine integrates out of each readout's likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

K_MAX = 0.94
N_QUANTILES = 16


def window_multiplier(k: float, kernel: np.ndarray, days: int) -> float:
    if k <= 0:
        return 1.0
    x = np.zeros(days)
    for t in range(days):
        x[t] = 1.0 + k * float(np.dot(kernel[1 : t + 1], x[:t][::-1]))
    return days / ((1.0 - k) * float(x.sum()))


def geometric_kernel(mean_days: float, days: int = 2000) -> np.ndarray:
    """A daily delay with mean `mean_days` (at least one day)."""
    p = 1.0 / max(1.0, float(mean_days))
    t = np.arange(days)
    g = np.where(t >= 1, p * (1 - p) ** np.maximum(t - 1, 0), 0.0)
    return g / g.sum()


@dataclass(frozen=True)
class Loop:
    k: float
    sd_log_k: float
    kernel: tuple[float, ...]

    @classmethod
    def from_mean_lag(cls, k: float, sd_log_k: float, mean_lag_days: float) -> Loop:
        return cls(float(k), float(sd_log_k), tuple(geometric_kernel(mean_lag_days)))

    def quantiles(self, days: int, n: int = N_QUANTILES) -> list[float]:
        """Equal-weight quantiles of the window factor for a `days`-long window."""
        z = [NormalDist().inv_cdf((j + 0.5) / n) for j in range(n)]
        kern = np.asarray(self.kernel, float)
        ks = [min(self.k * float(np.exp(self.sd_log_k * zi)), K_MAX) for zi in z]
        return [window_multiplier(k, kern, days) for k in ks]

    def record(self) -> dict:
        kern = np.asarray(self.kernel, float)
        return {
            "k": self.k,
            "sd_log_k": self.sd_log_k,
            "kernel_mean_days": float(np.dot(np.arange(len(kern)), kern)),
        }

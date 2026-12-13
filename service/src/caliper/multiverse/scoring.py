"""Strictly proper scoring rules for MMM evaluation (D712).

Replaces coverage-at-any-width evaluation with scoring rules that reward both
honesty (calibration) and sharpness (narrow intervals) simultaneously:
- Winkler interval score at level (1 - alpha) in log-ROI space.
- Exact O(S log S) empirical CRPS in log-ROI space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class ChannelScore:
    channel: str
    truth: float
    median: float
    lo: float
    hi: float
    covered: bool
    width_ratio: float
    abs_log_err: float
    signed_log_err: float
    winkler: float
    crps: float


def winkler_interval_score(
    lo: float,
    hi: float,
    truth: float,
    *,
    alpha: float = 0.10,
    log_scale: bool = True,
) -> float:
    """Strictly proper interval score (Winkler 1972 / Gneiting & Raftery 2007).

    Lower is better. In log-ROI space (default), width is `log(hi / lo)` and any
    miss outside `[lo, hi]` is penalized by `(2 / alpha)` times the log distance.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if log_scale:
        l_val = math.log(max(float(lo), _EPS))
        u_val = math.log(max(float(hi), _EPS))
        y_val = math.log(max(float(truth), _EPS))
    else:
        l_val, u_val, y_val = float(lo), float(hi), float(truth)
    if u_val < l_val:
        l_val, u_val = u_val, l_val
    score = u_val - l_val
    if y_val < l_val:
        score += (2.0 / alpha) * (l_val - y_val)
    elif y_val > u_val:
        score += (2.0 / alpha) * (y_val - u_val)
    return float(score)


def crps_samples(
    draws: np.ndarray,
    truth: float,
    *,
    log_scale: bool = True,
) -> float:
    """Exact empirical CRPS from posterior samples in O(S log S).

    CRPS(F_S, y) = mean(|X - y|) - 0.5 * mean(|X - X'|),
    computed via sorted samples:
      sum_{i,j} |x_i - x_j| = 2 * sum_{k=0}^{S-1} (2*k - S + 1) * x_(k).
    """
    x = np.asarray(draws, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    if log_scale:
        x = np.log(np.maximum(x, _EPS))
        y = math.log(max(float(truth), _EPS))
    else:
        y = float(truth)
    x_sorted = np.sort(x)
    n = x_sorted.size
    term1 = float(np.mean(np.abs(x_sorted - y)))
    k = np.arange(n, dtype=float)
    spread = float(np.dot(2.0 * k - n + 1.0, x_sorted)) / (n * n)
    return max(0.0, term1 - spread)


def evaluate_roi_posterior(
    roi_draws: dict[str, np.ndarray],
    truth: dict[str, float],
    *,
    alpha: float = 0.10,
) -> list[ChannelScore]:
    """Score per-channel ROI posterior draws against positive ground-truth ROI."""
    q_lo, q_hi = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    out: list[ChannelScore] = []
    for ch, true_val in truth.items():
        if ch not in roi_draws or not np.isfinite(true_val) or true_val <= 0:
            continue
        arr = np.asarray(roi_draws[ch], dtype=float).ravel()
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if arr.size == 0:
            continue
        lo, med, hi = (float(v) for v in np.percentile(arr, [q_lo, 50.0, q_hi]))
        signed = math.log(max(med, _EPS) / max(float(true_val), _EPS))
        out.append(
            ChannelScore(
                channel=ch,
                truth=float(true_val),
                median=med,
                lo=lo,
                hi=hi,
                covered=bool(lo <= true_val <= hi),
                width_ratio=hi / max(lo, _EPS),
                abs_log_err=abs(signed),
                signed_log_err=signed,
                winkler=winkler_interval_score(lo, hi, float(true_val), alpha=alpha),
                crps=crps_samples(arr, float(true_val)),
            )
        )
    return out

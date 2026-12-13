"""Shared summaries: posterior draws -> Estimates, and convergence diagnostics.

Estimates are the posterior median with a central 90% interval (5th and 95th
percentiles), computed in the Modal image. Diagnostics are computed locally, on
the returned draws, with Caliper's Rust port (`caliper.diagnostics`), so reference
fits and Caliper's own fits share one implementation (D22).

Which parameters count: every returned draw array except an explicit, named
list per engine of fixed or deterministic quantities. Any other parameter with
non-finite or constant draws, or a diagnostic that can't be computed, fails
convergence with a reason. Nothing is silently skipped.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from caliper.contracts import Diagnostics, Estimate
from caliper_adapters.errors import UnsupportedSpecError

__all__ = ["CI_LEVEL", "UnsupportedSpecError", "channel_estimates", "diagnose_draws"]

CI_LEVEL = 0.9


def channel_estimates(
    metric: str, draws: np.ndarray, channels: list[str], ci_level: float = CI_LEVEL
) -> list[Estimate]:
    """One Estimate per channel from draws shaped (chains, draws, channels)."""
    arr = np.asarray(draws, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != len(channels):
        raise ValueError(f"{metric}: expected (chains, draws, {len(channels)}), got {arr.shape}")
    flat = arr.reshape(-1, len(channels))
    lo_q, hi_q = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
    lo, mid, hi = np.nanquantile(flat, [lo_q, 0.5, hi_q], axis=0)
    return [
        Estimate(
            channel=c,
            metric=metric,
            estimate=float(mid[i]),
            ci_low=float(lo[i]),
            ci_high=float(hi[i]),
            ci_level=ci_level,
        )
        for i, c in enumerate(channels)
    ]


def diagnose_draws(
    draws: Mapping[str, np.ndarray],
    excluded: Iterable[str],
    divergences: int | None,
    estimate_params: Iterable[str] = (),
    fixed: Iterable[str] = (),
) -> Diagnostics:
    """Convergence over every parameter in `draws` except the named ones; see
    `caliper.diagnostics.check_draws`, shared with the Caliper engine."""
    from caliper import diagnostics as cdiag

    return cdiag.check_draws(
        draws, excluded, divergences, estimate_params=estimate_params, fixed=fixed
    )

"""Widening the posterior before ranking tests: the hook for calibrated intervals (D355).

The fitted posterior is overconfident: on the lab's worlds its 90% ROI intervals hold
the truth for about half of the channels, least often where they are tightest (D301).
A ranking on it undervalues tests (it is sure already) and, after a readout far from
what it expected, overreacts. So the ranking can run on a wider posterior: each draw's
effect for channel `j` is multiplied by a model-error factor `exp(tau_j z)`, `z`
standard normal, independent of the draw. A channel's ROI spread then grows from the
posterior's own to `sqrt(h^2 + (1.645 tau)^2)` on the log scale, the same form the
interval calibration uses (`caliper.interval_calibration`, branch `coverage`, D300-D305),
so its taus plug in directly.

`Widening` holds a (tau_low, tau_high) per channel: split normal on the log scale, the
lower side for `z < 0`. Two ways to centre it:

- `"median"`: factor `exp(tau_low z)` below, `exp(tau_high z)` above, median one: the
  calibrated interval's centre stays the posterior's, and an asymmetric table (truth
  mostly below tight intervals) lowers the mean, as the calibration says it should;
- `"mean"`: the same factors scaled to average one per channel: only the uncertainty
  grows, today's plan doesn't move.

Sources: `flat(tau)` (one symmetric tau), `from_calibration(...)` (the coverage
branch's table, through its own `widen`, when that module is installed).
`scale` multiplies every tau (1 is the calibration's own).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

MODES = ("median", "mean")
Z90 = 1.6448536269514722


@dataclass(frozen=True)
class Widening:
    tau_low: dict[str, float]
    tau_high: dict[str, float]
    mode: str = "median"
    source: str = "flat"
    notes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"widening mode must be one of {MODES}")
        for t in (*self.tau_low.values(), *self.tau_high.values()):
            if not (math.isfinite(t) and t >= 0):
                raise ValueError("widening taus must be finite and non-negative")

    def scaled(self, scale: float) -> Widening:
        if not (math.isfinite(scale) and scale >= 0):
            raise ValueError("scale must be finite and non-negative")
        return Widening(
            {c: scale * t for c, t in self.tau_low.items()},
            {c: scale * t for c, t in self.tau_high.items()},
            self.mode,
            f"{self.source} x{scale:g}" if scale != 1 else self.source,
            dict(self.notes),
        )

    @property
    def active(self) -> bool:
        return any(t > 0 for t in (*self.tau_low.values(), *self.tau_high.values()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def flat(channels: list[str], tau: float, mode: str = "mean") -> Widening:
    """One symmetric tau for every channel."""
    return Widening({c: float(tau) for c in channels}, {c: float(tau) for c in channels}, mode)


def factors(n_draws: int, channels: list[str], w: Widening, seed: int = 0) -> np.ndarray | None:
    """(N, M) factors per draw and channel (None when the widening is inactive). The same
    seed gives the same standard normals whatever the taus, so variants compare cleanly."""
    if not w.active:
        return None
    lo = np.array([w.tau_low.get(c, 0.0) for c in channels])
    hi = np.array([w.tau_high.get(c, 0.0) for c in channels])
    z = np.random.default_rng([seed, 0x5701]).standard_normal((n_draws, len(channels)))
    f = np.exp(np.where(z < 0, lo[None, :], hi[None, :]) * z)
    if w.mode == "mean":
        f = f / f.mean(axis=0, keepdims=True)
    return f


def raw_intervals(roi: np.ndarray, channels: list[str]) -> dict[str, tuple[float, float]]:
    """Each channel's raw 90% ROI interval from the draws (equal-tailed)."""
    out = {}
    for j, c in enumerate(channels):
        lo, hi = np.quantile(roi[:, j], [0.05, 0.95])
        out[c] = (float(lo), float(hi))
    return out


def from_calibration(
    roi: np.ndarray,
    channels: list[str],
    features: Any,
    module: Any = None,
    mode: str = "median",
) -> Widening | None:
    """The taus the interval calibration gives each channel's raw 90% ROI interval.
    `module` is `caliper.interval_calibration` (imported if None; None returned when it
    isn't installed, i.e. before the coverage branch merges) or any module with the
    same `load_table`/`widen`; `features` its `Features` for the fit."""
    if module is None:
        try:
            from caliper import interval_calibration as module  # type: ignore[no-redef]
        except ImportError:
            return None
    body = module.load_table()
    if body is None or "roi" not in body.get("metrics", {}):
        return None
    table = body["metrics"]["roi"]
    lo_t, hi_t, notes = {}, {}, {}
    for c, (lo, hi) in raw_intervals(roi, channels).items():
        iv = module.widen(lo, hi, features, table, version=body.get("version", ""))
        if iv is None:
            # an interval reaching zero or below: no log scale; the widest tau
            t = float(table["widest_tau"])
            lo_t[c], hi_t[c] = t, t
            notes[c] = "raw interval reaches zero; widest tau"
            continue
        lo_t[c], hi_t[c] = float(iv.tau_low), float(iv.tau_high)
        notes[c] = f"{iv.regime}: {iv.note}"
    return Widening(lo_t, hi_t, mode, f"interval calibration {body.get('version', '')}", notes)


def roi_spread(roi: np.ndarray, f: np.ndarray | None, channels: list[str]) -> dict[str, dict]:
    """Per channel: mean ROI and 90% interval before and after the factors."""
    out = {}
    for j, c in enumerate(channels):
        r = roi[:, j]
        r2 = r if f is None else r * f[:, j]
        out[c] = {
            "roi": float(r.mean()),
            "roi_lo": float(np.quantile(r, 0.05)),
            "roi_hi": float(np.quantile(r, 0.95)),
            "widened_roi": float(r2.mean()),
            "widened_lo": float(np.quantile(r2, 0.05)),
            "widened_hi": float(np.quantile(r2, 0.95)),
        }
    return out

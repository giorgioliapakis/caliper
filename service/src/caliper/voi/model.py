"""The fitted MMM as response curves the VOI engine can push spend through (D351).

`ResponseModel` holds a Caliper-core fit's draws of everything a response curve needs
(per draw, geo and channel: the effect `beta_gm` times outcome scale times revenue per
KPI; per draw and channel: adstock decay and Hill half-saturation; per channel: the
Hill slope), on a weekly axis that starts `window` weeks before the end of the fitted
history (the adstock lead-in) and runs through the weeks a test and the budget decision
would take. Media are scaled as the fit scaled them (population x the fit's media
median, held fixed), so the curves extrapolate exactly as the posterior says. The
same construction as `caliper_sim.lab.scaleup.Predictor`, which reproduces the fit's
own incremental outcome to rounding (D237); `self_check` checks it here.

The plan (what the brand spends on the axis if nothing changes) is the brand's: by
default each geo and channel's mean weekly spend over the last `PLAN_WEEKS` fitted
weeks, held flat; a caller who knows the plan passes it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Draws kept for VOI (thinned evenly): enough for stable reweighting, small enough
#: for the preposterior loop.
MAX_DRAWS = 1000
#: The default plan: each geo and channel's mean weekly spend over this many weeks.
PLAN_WEEKS = 13


def _engine():
    import _caliper_engine

    return _caliper_engine


@dataclass
class Draws:
    """The posterior pieces of a response curve, thinned to at most MAX_DRAWS."""

    channels: list[str]
    geos: list[str]
    alpha: np.ndarray  # (N, M)
    ec: np.ndarray  # (N, M)
    slope: np.ndarray  # (M,)
    beta: np.ndarray  # (N, G, M)
    roi: np.ndarray  # (N, M)
    incremental: np.ndarray  # (N, M), the fit's own contributions (revenue)
    window: int
    scale: np.ndarray  # (G, M): population x media median
    value: np.ndarray  # (G,): outcome scale x revenue per KPI
    media_per_spend: np.ndarray  # (G, M): media units per unit of spend, recent weeks
    hist_spend: np.ndarray  # (G, M, T_fit): weekly spend the fit saw
    hist_media: np.ndarray  # (G, M, T_fit): weekly media the fit saw
    week_start: Any  # date of the first fitted week
    revenue_per_kpi: float
    info: dict = field(default_factory=dict)
    #: (M,) the log sd of each channel's prior on the model's ROI parameter (`roi_m`)
    #: before any evidence, NaN where it isn't known (D624): the confident re-plan only
    #: moves channels whose posterior is clearly narrower than it
    roi_prior_sd: np.ndarray | None = None
    #: (N, M) the posterior of that parameter (`roi_m`), thinned like `roi`; None when
    #: the draws don't carry it (an older draws cache)
    roi_m: np.ndarray | None = None
    #: (M,) whether the channel's `roi_m` is the whole-window ROI (`roi`): true without a
    #: calibration (then `roi` can stand in for a missing `roi_m`)
    roi_m_is_roi: list[bool] | None = None

    @property
    def n_weeks(self) -> int:
        return self.hist_spend.shape[2]


def draws_from_fit(spec, wk, draws: dict[str, np.ndarray], info: dict | None = None) -> Draws:
    """`Draws` from a core fit's draws (`FitOutput.draws` or the stored draws, each
    (chains, draws, ...)) on the weekly dataset it was fitted on."""
    from caliper.engines.caliper_rust import arrays, calibrated_config

    inp = arrays(spec, wk)
    prep = _engine().prepare(json.dumps(calibrated_config(spec, wk)), **inp)
    m = len(spec.channels)
    roi_all = np.asarray(draws["roi"], float)
    n_all = int(np.prod(roi_all.shape[:2]))
    thin = max(1, -(-n_all // MAX_DRAWS))

    def flat(name):
        x = np.asarray(draws[name], float)
        return x.reshape(-1, *x.shape[2:])[::thin]

    alpha = np.stack([flat(f"alpha_m.{j + 1}") for j in range(m)], axis=1)
    ec = np.stack([flat(f"ec_m.{j + 1}") for j in range(m)], axis=1)
    rpk_arr = prep["revenue_per_kpi"]
    rpk = np.asarray(rpk_arr, float)
    if not np.allclose(rpk, rpk[:, :1]):
        raise ValueError("revenue per KPI varies over time; the VOI model assumes not")
    spend = np.transpose(np.asarray(inp["spend"], float), (0, 2, 1))  # (G, M, T)
    media = np.transpose(np.asarray(inp["media"], float), (0, 2, 1))
    recent = slice(max(0, spend.shape[2] - PLAN_WEEKS), spend.shape[2])
    s_rec, m_rec = spend[:, :, recent].sum(axis=2), media[:, :, recent].sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mps = np.where(s_rec > 0, m_rec / s_rec, 1.0)
    return Draws(
        channels=[c.name for c in spec.channels],
        geos=list(wk.geos),
        alpha=alpha,
        ec=ec,
        slope=np.asarray(prep["slope"], float),
        beta=flat("beta_gm"),
        roi=flat("roi"),
        incremental=flat("incremental_outcome"),
        window=int(prep["window"]),
        scale=np.asarray(prep["population"], float)[:, None]
        * np.asarray(prep["media_median"], float)[None, :],
        value=np.asarray(prep["outcome_scale"], float) * rpk[:, 0],
        media_per_spend=mps,
        hist_spend=spend.copy(),
        hist_media=media.copy(),
        week_start=wk.dates[0],
        revenue_per_kpi=float(wk.revenue_per_kpi) if wk.revenue_per_kpi is not None else 1.0,
        info=dict(info or {}),
        roi_prior_sd=starting_prior_sd(spec),
        roi_m=np.stack([flat(f"roi_m.{j + 1}") for j in range(m)], axis=1)
        if all(f"roi_m.{j + 1}" in draws for j in range(m))
        else None,
        roi_m_is_roi=[getattr(c, "calibration", None) is None for c in spec.channels],
    )


def starting_prior_sd(spec) -> np.ndarray:
    """(M,) each channel's prior log sd on the model's ROI parameter (`roi_m`) before
    any experiment (D624), NaN where it isn't known:

    - no calibration: its own `roi_prior` if the brand set one, else the core's default
      LogNormal(0.2, 0.9) (what the engine uses);
    - a calibration with `prior_rule: product`: its `roi_prior` (else the default), the
      prior the tests' likelihood multiplies (D258);
    - a Meridian-recipe calibration (no `prior_rule`): `roi_prior` *is* the tests'
      distribution and the prior it replaced isn't recorded, so NaN (the confident
      re-plan holds such a channel and says why)."""
    from caliper.calibration import DEFAULT_ROI_PRIOR

    out = []
    for ch in spec.channels:
        cal = getattr(ch, "calibration", None)
        if cal is None or cal.prior_rule == "product":
            out.append(float((ch.roi_prior or DEFAULT_ROI_PRIOR).sigma))
        else:
            out.append(float("nan"))
    return np.asarray(out)


def default_plan(d: Draws, n_future: int) -> np.ndarray:
    """(G, M, n_future) weekly spend: each geo and channel's recent mean, held flat."""
    recent = d.hist_spend[:, :, max(0, d.n_weeks - PLAN_WEEKS) :]
    return np.repeat(recent.mean(axis=2, keepdims=True), n_future, axis=2)


@dataclass
class ResponseModel:
    """`Draws` on an axis: `lead` weeks of fitted history (adstock lead-in), then the
    future weeks of `plan`. Axis week `t` is fitted week `n_fit - lead + t`."""

    draws: Draws
    plan: np.ndarray  # (G, M, F) weekly spend from the first week after the fit
    lead: int
    curves: Any  # _caliper_engine.VoiCurves
    spend: np.ndarray  # (G, M, T) weekly spend on the axis
    factors: np.ndarray | None = None  # (N, M) model-error factors applied, if any

    @property
    def channels(self) -> list[str]:
        return self.draws.channels

    @property
    def geos(self) -> list[str]:
        return self.draws.geos

    @property
    def n_draws(self) -> int:
        return self.draws.alpha.shape[0]

    @property
    def n_weeks(self) -> int:
        return self.spend.shape[2]

    def future(self, week: int) -> int:
        """Axis index of future week `week` (0 = the first week after the fit)."""
        return self.lead + week

    @classmethod
    def build(
        cls,
        d: Draws,
        plan: np.ndarray,
        factors: np.ndarray | None = None,
    ) -> ResponseModel:
        lead = min(d.window, d.n_weeks)
        hist = d.hist_spend[:, :, d.n_weeks - lead :]
        hist_media = d.hist_media[:, :, d.n_weeks - lead :]
        spend = np.concatenate([hist, plan], axis=2)
        media = np.concatenate([hist_media, plan * d.media_per_spend[:, :, None]], axis=2)
        x = media / d.scale[:, :, None]
        coef = d.beta * d.value[None, :, None]
        if factors is not None:
            coef = coef * factors[:, None, :]
        curves = _engine().VoiCurves(
            np.ascontiguousarray(coef),
            np.ascontiguousarray(d.ec),
            np.ascontiguousarray(d.alpha),
            np.ascontiguousarray(d.slope),
            np.ascontiguousarray(x),
            d.window,
        )
        return cls(draws=d, plan=plan, lead=lead, curves=curves, spend=spend, factors=factors)


def self_check(d: Draws) -> float:
    """Largest relative error of the curves' revenue over the fitted history against
    the fit's own incremental outcome (should be rounding)."""
    x = d.hist_media / d.scale[:, :, None]
    coef = d.beta * d.value[None, :, None]
    c = _engine().VoiCurves(
        np.ascontiguousarray(coef),
        np.ascontiguousarray(d.ec),
        np.ascontiguousarray(d.alpha),
        np.ascontiguousarray(d.slope),
        np.ascontiguousarray(x),
        d.window,
    )
    err = 0.0
    for j in range(len(d.channels)):
        mine = np.asarray(c.channel_revenue(j, 0, d.n_weeks))
        ref = d.incremental[:, j]
        err = max(err, float(np.max(np.abs(mine - ref) / np.maximum(np.abs(ref), 1e-12))))
    return err


def model_error_factors(
    d: Draws, tau: float | dict[str, float], seed: int = 0
) -> np.ndarray | None:
    """(N, M) multiplicative model-error factors exp(tau_j z_nj), z standard normal,
    scaled so each channel's factors average exactly one over the draws: the hook for a
    calibrated, wider posterior (D355). The mean is kept, not the median, so expected
    revenue, and with it today's plan, doesn't move; only the uncertainty around it
    grows. `tau` is the extra log-scale error per channel (one number for all). None
    when every tau is zero."""
    m = len(d.channels)
    t = (
        np.array([float(tau.get(c, 0.0)) for c in d.channels])
        if isinstance(tau, dict)
        else np.full(m, float(tau))
    )
    if not np.any(t > 0):
        return None
    if np.any(t < 0) or not np.all(np.isfinite(t)):
        raise ValueError("model-error tau must be finite and non-negative")
    z = np.random.default_rng([seed, 0x5701]).standard_normal((d.alpha.shape[0], m))
    f = np.exp(t[None, :] * z)
    return f / f.mean(axis=0, keepdims=True)


def roi_summary(d: Draws, factors: np.ndarray | None = None) -> dict[str, dict[str, float]]:
    """Per channel: posterior mean ROI and its 90% interval (with the model-error
    factors if given, which scale each draw's ROI)."""
    roi = d.roi if factors is None else d.roi * factors
    out = {}
    for j, c in enumerate(d.channels):
        r = roi[:, j]
        lo, hi = np.quantile(r, [0.05, 0.95])
        out[c] = {"roi": float(r.mean()), "roi_lo": float(lo), "roi_hi": float(hi)}
    return out


def finite(x: float) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None

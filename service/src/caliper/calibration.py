"""Experiments become ROI priors for the Caliper engine, as Meridian calibrates (D202).

Meridian 2.1 calibrates an MMM with lift tests through the ROI prior: each channel's
`roi_m` gets a prior centred on what the experiments measured, and
`roi_calibration_period` says which dates that ROI is about. The prior's ROI is
then the outcome lost by setting the channel's spend in those dates to zero
(carryover included) over that spend, not the ROI of the whole window.

`calibrate(spec, data, experiments, kpi)` returns the spec with those priors and
periods set (`ChannelSpec.roi_prior`, `ChannelSpec.calibration`) and a
`CalibrationReport` of which experiment shaped which prior and which experiments
weren't used and why. The calibration lives in the spec, so it is hashed,
recorded in the run's manifest and replayed exactly.

Rules (D202):
- An experiment is used only if it measures the snapshot's KPI (`kpi_name` equal to
  the loaded KPI's name), as for screening (D157). Without the KPI definition none is.
- Units: `roi` is revenue per unit of spend (the core's ROI) and is used as is;
  `incremental_kpi` is divided by the spend in the treated geos over the test days and
  multiplied by `revenue_per_kpi` for a non-revenue KPI (skipped if that's unknown);
  `relative_lift` is skipped (it needs a baseline the experiment table doesn't carry).
- Precision comes from the interval: se = (ci_high - ci_low) / (2 z), z the normal
  quantile of the interval's level. An experiment without an interval is skipped.
- Window: the test's days inside the fitted dates are used. A test with less than
  half its days inside is skipped; one partly outside is clipped, with a note. An
  `incremental_kpi` test partly outside is skipped (`W_EXPERIMENT_INCOMPLETE`): its
  lift is over all its days but the snapshot has the spend of only some of them, so
  their ratio would overstate the ROI (an ROI-unit test is a rate and is clipped).
- A geo test's ROI is taken as the channel's ROI everywhere over its dates
  (Meridian's calibration period is national): ROI is spend-scaled, so this assumes
  the treated geos respond like the rest.
- Several experiments on one channel (D207): the core calibrates one ROI over the
  union of the tests' periods, so tests are combined only when that union's ROI is
  the spend-weighted mean of theirs. That holds exactly when no period is reached by
  two tests' spend: a test's spend moves the outcome from its first period to `max_lag`
  periods after its last, and outside those effect windows zeroing one test's spend
  changes nothing, Hill or not. Tests whose effect windows meet are not additive
  (saturation couples them), so the most precise is kept and the rest are skipped
  (`W_EXPERIMENT_CARRYOVER_OVERLAP`, or the plain overlap reason when their dates
  overlap). The kept tests combine with weights w_i = the channel's spend over each
  test's calibration periods, se = sqrt(sum w_i^2 se_i^2).
- The prior (D258), `prior="product"` (the default): the channel's prior before the
  test (its spec prior, else the core's default LogNormal(0.2, 0.9)) times the test's
  Gaussian likelihood on ROI, N(estimate; ROI, se): a Bayesian update, so a negative
  or noisy test pulls the prior towards zero and widens nothing. The product isn't a
  log-normal, so it isn't squeezed into one: the spec keeps the prior before the test
  as `roi_prior`, marks the calibration `prior_rule: product`, and the core adds the
  test's likelihood term to the log density (`log_normal_with_observation`), exact.
  `prior="meridian"`: Meridian's recipe, which replaces the prior with
  `lognormal_dist_from_mean_std` of the test's distribution truncated to positive ROI
  (D202); kept as an explicit mode for comparison with Meridian.
- Scope (D640). `scope="test"` (the default) is everything above: a test's ROI is about its
  own dates, as Meridian calibrates. `scope="window"` is D250's reading, the one D636 and
  D639 validated: each test's ROI is taken as the channel's ROI over the whole fitted
  window, so its calibration period is every fitted period. A test run after the history
  (the usual case: a brand tests, then refits) is used, not skipped. An ROI-unit test
  needs no dates in the snapshot; an `incremental_kpi` test still needs all its days
  inside (its spend turns the lift into an ROI). Several tests on one channel would all
  claim the same window's ROI, so only the most precise is used and the rest are skipped
  (`W_EXPERIMENT_SAME_WINDOW`). This is an assumption, stated in the report's notes: the
  test's return holds for the whole history. Only geo tests (`geo_holdout`, `go_dark`) are
  taken so; other kinds are skipped (`W_EXPERIMENT_KIND_NOT_WINDOW`), and an ROI test's geos
  aren't checked against the snapshot (they don't enter its ROI). The product's experiment
  interval widening (D639) is reached only by this scope, and only where D639's other
  conditions hold (default ROI prior, a converged fit inside the base table's range).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from statistics import NormalDist
from typing import Literal

import numpy as np

from caliper.contracts import ModelSpec
from caliper.contracts.calibration import CalibratedChannel, CalibrationReport, SkippedExperiment
from caliper.contracts.data import ExperimentRow, KpiDefinition
from caliper.contracts.spec import (
    CalibrationPeriod,
    CalibrationSource,
    LogNormalPrior,
    RoiCalibration,
)
from caliper.engines import MMMDataset

NOT_USED = "W_EXPERIMENT_NOT_USED"
INCOMPLETE = "W_EXPERIMENT_INCOMPLETE"
CARRYOVER = "W_EXPERIMENT_CARRYOVER_OVERLAP"
SAME_WINDOW = "W_EXPERIMENT_SAME_WINDOW"
KIND = "W_EXPERIMENT_KIND_NOT_WINDOW"
#: The experiment kinds `scope="window"` takes as the window's ROI: geo tests on a channel's
#: whole spend, what D636 and D639 measured. Platform lift (an audience's lift) and scale
#: tests (the response to extra spend) are not that ROI (D640).
WINDOW_KINDS = ("geo_holdout", "go_dark")
#: How a test's ROI is dated (module docstring, D640).
SCOPES = ("test", "window")

__all__ = [
    "DEFAULT_ROI_PRIOR",
    "SCOPES",
    "calibrate",
    "calibration_mask",
    "lognormal_from_mean_std",
    "prior_from_experiment",
    "product_moments",
]


def lognormal_from_mean_std(mean: float, std: float) -> tuple[float, float]:
    """Meridian's `prior_distribution.lognormal_dist_from_mean_std`, as (mu, sigma)."""
    v = math.log((std / mean) ** 2 + 1)
    return math.log(mean) - 0.5 * v, math.sqrt(v)


# Z ~ N(0, 1) truncated to (a, inf), a = -roi / se >= 10 (a test 10+ se below
# zero): E[Z] - a = (1/a) sum D_k e^k and Var Z = sum V_k e^k, e = 1/a^2, the exact
# expansion of the Mills ratio's asymptotic series. 24 terms are within 2e-15 of
# 50-digit mpmath at a >= 10; the direct formulas, below 10, within 1e-11 (tested).


def _tail_series(n: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(D, V): Q(a) / phi(a) = (1/a) S(e), S = sum_k (-1)^k (2k-1)!! e^k; with
    T = 1/S - 1, E[Z] - a = a T and Var Z = 1 - (1 + T) T / e (integer coefficients)."""
    odd = [1]
    for k in range(1, n + 2):
        odd.append(odd[-1] * (2 * k - 1))
    series = [(-1) ** k * odd[k] for k in range(n + 2)]
    inv = [1] + [0] * (n + 1)  # 1 / S (S has constant term 1, so integers stay integers)
    for j in range(1, n + 2):
        inv[j] = -sum(series[k] * inv[j - k] for k in range(1, j + 1))
    t = [0, *inv[1:]]
    prod = [sum(inv[i] * t[j - i] for i in range(j + 1)) for j in range(n + 2)]  # (1 + T) T
    return tuple(t[1 : n + 1]), (1 - prod[1], *(-prod[k + 1] for k in range(1, n)))


_TAIL_MEAN, _TAIL_VAR = _tail_series(24)
_TAIL_FROM = 10.0


def _poly(coefs: tuple[int, ...], e: float) -> float:
    out = 0.0
    for c in reversed(coefs):
        out = out * e + float(c)
    return out


def _truncated_moments(m: float, s: float) -> tuple[float, float]:
    """Mean and sd of Normal(m, s) truncated to (0, inf), accurate however far the
    test sits below zero (a test at -40 se is still a prior, not a point mass)."""
    a = -m / s  # the truncation point in standard units
    if a >= _TAIL_FROM:
        e = 1.0 / (a * a)
        return s * _poly(_TAIL_MEAN, e) / a, s * math.sqrt(_poly(_TAIL_VAR, e))
    if a > 0.0:
        # Inverse Mills ratio phi(a) / Q(a) through exp(x^2) erfc(x), x = a / sqrt 2
        # (erfc is accurate in relative terms in its tail; x < 7.1, so no overflow).
        x = a / math.sqrt(2.0)
        lam = math.sqrt(2.0 / math.pi) / (math.exp(x * x) * math.erfc(x))
    else:
        nd = NormalDist()
        lam = nd.pdf(a) / nd.cdf(-a)  # Q(a) >= 1/2: no cancellation
    d = lam - a  # E[Z] - a; Var Z = 1 + a lam - lam^2 = 1 - lam d
    return s * d, s * math.sqrt(1.0 - lam * d)


def prior_from_experiment(roi: float, se: float) -> LogNormalPrior:
    """Meridian's recipe (`prior="meridian"`): the log-normal with the mean and sd of the
    experiment's normal truncated to positive ROI; it replaces the prior."""
    mean, sd = _truncated_moments(roi, se)
    mu, sigma = lognormal_from_mean_std(mean, sd)
    return LogNormalPrior(mu=mu, sigma=sigma)


#: The core's ROI prior for a channel without one (Meridian's default).
DEFAULT_ROI_PRIOR = LogNormalPrior(mu=0.2, sigma=0.9)

_GRID = 4001


def product_moments(base: LogNormalPrior, roi: float, se: float) -> tuple[float, float, float]:
    """(mean, sd, P(ROI < 1)) of the calibrated prior `base` x N(roi; ROI, se) (D258), by
    the trapezoid rule on z = log ROI, refined around the mass (a sharp test is narrow)."""
    mu, sigma = base.mu, base.sigma
    lo, hi = mu - 14.0 * sigma, mu + 14.0 * sigma
    if roi > 0:  # a test far out in the prior's tail: keep its mass on the grid
        lo, hi = min(lo, math.log(roi) - 2.0), max(hi, math.log(roi) + 2.0)
    out = (math.nan, math.nan, math.nan)
    for _ in range(6):
        z = np.linspace(lo, hi, _GRID)
        step = z[1] - z[0]
        x = np.exp(z)
        # density in z: prior in z (normal) x likelihood
        lw = -0.5 * ((z - mu) / sigma) ** 2 - 0.5 * ((roi - x) / se) ** 2
        dens = np.exp(lw - lw.max())
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]))])
        w = dens.copy()
        w[0] *= 0.5
        w[-1] *= 0.5
        w /= w.sum()
        mean = float(np.sum(w * x))
        sd = math.sqrt(max(float(np.sum(w * (x - mean) ** 2)), 0.0))
        out = (mean, sd, float(np.interp(0.0, z, cdf / cdf[-1])))
        mz = float(np.sum(w * z))
        sz = math.sqrt(max(float(np.sum(w * (z - mz) ** 2)), 0.0))
        if sz > 50.0 * step:  # resolved: at least ~50 grid points per sd of log ROI
            break
        half = max(14.0 * sz, 3.0 * step)
        lo, hi = max(lo, mz - half), min(hi, mz + half)
    return out


def _period_len(dates: list[date]) -> int:
    return (dates[1] - dates[0]).days if len(dates) > 1 else 1


def calibration_mask(spec: ModelSpec, dates: list[date]) -> list[bool] | None:
    """The core's `roi_calibration_period` ((T, M) row-major, channels in spec order) for
    the periods starting at `dates`, or None when no channel is calibrated. A period
    counts when at least half of its days are in one of the channel's calibration
    periods; a channel without a calibration counts every period (Meridian's rule for
    channels a calibration spec doesn't name)."""
    if not any(c.calibration for c in spec.channels):
        return None
    width = _period_len(dates)
    t, m = len(dates), len(spec.channels)
    mask = np.ones((t, m), dtype=bool)
    for j, ch in enumerate(spec.channels):
        if ch.calibration is None:
            continue
        for i, d in enumerate(dates):
            days = [d + timedelta(days=k) for k in range(width)]
            inside = sum(any(p.start <= x <= p.end for p in ch.calibration.periods) for x in days)
            mask[i, j] = 2 * inside >= width
        if not mask[:, j].any():
            raise ValueError(
                f"channel {ch.name}: no fitted period has at least half its days in the "
                "calibration dates"
            )
    return mask.reshape(-1).tolist()


def _test_periods(dates: list[date], start: date, end: date) -> tuple[list[int], int, int]:
    """The periods `calibration_mask` counts for a test over `start..end` (at least half
    their days inside), and the first and last periods with any day inside."""
    width = _period_len(dates)
    counted, touched = [], []
    for i, d in enumerate(dates):
        inside = sum(start <= d + timedelta(days=k) <= end for k in range(width))
        if inside:
            touched.append(i)
        if 2 * inside >= width:
            counted.append(i)
    if not touched:
        return [], -1, -1
    return counted, touched[0], touched[-1]


def _spend(ds: MMMDataset, k: int, start: date, end: date, geos: list[int] | None) -> float:
    idx = [t for t, d in enumerate(ds.dates) if start <= d <= end]
    if not idx:
        return 0.0
    g = slice(None) if geos is None else geos
    return float(ds.spend[g][:, idx, k].sum())


def calibrate(
    spec: ModelSpec,
    data: MMMDataset,
    experiments: Sequence[ExperimentRow | dict],
    kpi: KpiDefinition | dict | None,
    prior: Literal["product", "meridian"] = "product",
    scope: Literal["test", "window"] = "test",
) -> tuple[ModelSpec, CalibrationReport]:
    """`spec` with ROI priors and calibration periods from `experiments` (daily data is
    best: spend is summed over the tests' exact days). Channels no experiment
    calibrates keep their prior. `prior`: how a test becomes the prior (module
    docstring, D258). `scope`: which dates a test's ROI is about, its own (`test`) or the
    whole fitted window (`window`, D640)."""
    if prior not in ("product", "meridian"):
        raise ValueError(f"prior must be 'product' or 'meridian', not {prior!r}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be 'test' or 'window', not {scope!r}")
    window = scope == "window"
    if isinstance(kpi, dict):
        kpi = KpiDefinition.model_validate(kpi)
    report = CalibrationReport(kpi=None if kpi is None else kpi.name, scope=scope)
    if not data.dates:
        return spec, report
    first = data.dates[0]
    last = data.dates[-1] + timedelta(days=_period_len(data.dates) - 1)
    names = [c.name for c in spec.channels]
    rpk = None
    if kpi is not None and not kpi.is_revenue:
        rpk = kpi.revenue_per_kpi or data.revenue_per_kpi
    usable: dict[str, list[CalibrationSource]] = {}
    precision: dict[str, float] = {}
    spends: dict[str, float] = {}
    reach: dict[str, tuple[int, int]] = {}  # first and last period each test touches

    for raw in experiments:
        e = raw if isinstance(raw, ExperimentRow) else ExperimentRow.model_validate(raw)

        def skip(reason: str, code: str = NOT_USED, e: ExperimentRow = e) -> None:
            report.skipped.append(
                SkippedExperiment(experiment_id=e.experiment_id, reason=reason, code=code)
            )

        if kpi is None:
            skip(
                "the snapshot's KPI definition is unknown, so the experiment's KPI can't be checked"
            )
            continue
        if e.kpi_name != kpi.name:
            skip(f"it measures {e.kpi_name!r}; the model's KPI is {kpi.name!r}")
            continue
        if e.channel_id not in names:
            skip(f"channel {e.channel_id} is not in the model")
            continue
        if e.channel_id not in data.channels:
            skip(f"channel {e.channel_id} is not in the snapshot")
            continue
        if window and e.kind not in WINDOW_KINDS:
            skip(
                f"a {e.kind} experiment isn't a geo test on the channel's whole spend, so it "
                "isn't taken as the window's ROI; calibrate it with scope test",
                KIND,
            )
            continue
        if e.unit == "relative_lift":
            skip("a relative lift needs a baseline the experiments table doesn't carry")
            continue
        if e.ci_low is None or e.ci_high is None or not e.ci_high > e.ci_low:
            skip("no interval: an experiment's precision is needed to weight it")
            continue
        n_days = (e.end_date - e.start_date).days + 1
        start, end = max(e.start_date, first), min(e.end_date, last)
        inside = (end - start).days + 1
        if window and e.unit == "roi":
            pass  # a rate taken as the window's ROI: the test's dates needn't be in the data
        elif inside <= 0 or 2 * inside < n_days:
            skip(
                "less than half of the test is inside the fitted dates"
                + (
                    "; an incremental KPI needs the test's spend in the snapshot (give its "
                    "readout's ROI instead to apply it to the window)"
                    if window
                    else ""
                ),
                INCOMPLETE if window else NOT_USED,
            )
            continue
        elif inside < n_days and e.unit == "incremental_kpi":
            skip(
                f"{n_days - inside} of its {n_days} days are outside the fitted dates: its "
                "lift is over all of them but only the spend inside is known, so the ROI "
                "would be overstated",
                INCOMPLETE,
            )
            continue
        if inside < n_days and not window:
            report.notes.append(
                f"experiment {e.experiment_id}: {n_days - inside} of its {n_days} days are "
                "outside the fitted dates; its ROI is applied to the days inside"
            )
        k = data.channels.index(e.channel_id)
        geos = None
        if e.geo_ids and not (window and e.unit == "roi"):
            ids = [g.strip() for g in e.geo_ids.split(";") if g.strip()]
            unknown = [g for g in ids if g not in data.geos]
            if unknown:
                skip(f"unknown geos {unknown}")
                continue
            geos = [data.geos.index(g) for g in ids]
        z = NormalDist().inv_cdf(0.5 + (e.ci_level or 0.9) / 2)
        se = (e.ci_high - e.ci_low) / (2 * z)
        roi = e.estimate
        if e.unit == "incremental_kpi":
            treated = _spend(data, k, e.start_date, e.end_date, geos)
            if treated <= 0:
                skip("no spend in the treated geos during the test")
                continue
            scale = 1.0
            if not kpi.is_revenue:
                if rpk is None:
                    skip("an incremental KPI needs revenue_per_kpi to become an ROI")
                    continue
                scale = float(rpk)
            roi, se = roi * scale / treated, se * scale / treated
        if not (math.isfinite(roi) and math.isfinite(se) and se > 0):
            skip("the ROI or its standard error is not finite")
            continue
        if window:
            start, end = first, last
        periods, lo, hi = _test_periods(data.dates, start, end)
        national = float(data.spend[:, periods, k].sum()) if periods else 0.0
        if national <= 0:
            skip("the channel has no spend in the model over the test's dates")
            continue
        src = CalibrationSource(
            experiment_id=e.experiment_id,
            period=CalibrationPeriod(start=start, end=end),
            roi=float(roi),
            roi_se=float(se),
            weight=1.0,  # set when the channel's experiments are combined
        )
        spends[e.experiment_id] = national
        reach[e.experiment_id] = (lo, hi)
        usable.setdefault(e.channel_id, []).append(src)
        precision[e.experiment_id] = 1.0 / (se * se)

    channels = []
    for ch in spec.channels:
        srcs = usable.get(ch.name)
        if not srcs:
            channels.append(ch)
            continue
        lag = ch.adstock.max_lag

        def meets(a: CalibrationSource, b: CalibrationSource, lag: int = lag) -> bool:
            (a0, a1), (b0, b1) = reach[a.experiment_id], reach[b.experiment_id]
            return a0 <= b1 + lag and b0 <= a1 + lag

        kept: list[CalibrationSource] = []
        for s in sorted(srcs, key=lambda s: -precision[s.experiment_id]):
            clash = next((o for o in kept if meets(s, o)), None)
            if clash is None:
                kept.append(s)
                continue
            if window:
                why = (
                    f"with scope window it and experiment {clash.experiment_id} would both be "
                    "the channel's ROI over the whole fitted window"
                )
                code = SAME_WINDOW
            elif s.period.start <= clash.period.end and clash.period.start <= s.period.end:
                why, code = f"its dates overlap experiment {clash.experiment_id}", NOT_USED
            else:
                why = (
                    f"its carryover ({lag} periods) meets experiment {clash.experiment_id}'s, "
                    "so their effects aren't additive and can't share one calibration"
                )
                code = CARRYOVER
            report.skipped.append(
                SkippedExperiment(
                    experiment_id=s.experiment_id,
                    reason=f"{why} on the same channel, which is more precise",
                    code=code,
                )
            )
        kept.sort(key=lambda s: s.period.start)
        total = sum(spends[s.experiment_id] for s in kept)
        kept = [s.model_copy(update={"weight": spends[s.experiment_id] / total}) for s in kept]
        roi = sum(s.weight * s.roi for s in kept)
        se = math.sqrt(sum((s.weight * s.roi_se) ** 2 for s in kept))
        cal = RoiCalibration(
            periods=[s.period for s in kept],
            roi=roi,
            roi_se=se,
            experiments=kept,
            prior_rule="product" if prior == "product" else None,
        )
        if prior == "meridian":
            new_prior = prior_from_experiment(roi, se)
            mean = math.exp(new_prior.mu + new_prior.sigma**2 / 2)
            sd = mean * math.sqrt(math.expm1(new_prior.sigma**2))
        else:
            new_prior = ch.roi_prior or DEFAULT_ROI_PRIOR
            mean, sd, _ = product_moments(new_prior, roi, se)
        report.channels.append(
            CalibratedChannel(
                channel=ch.name, prior=new_prior, calibration=cal, roi_mean=mean, roi_sd=sd
            )
        )
        channels.append(ch.model_copy(update={"roi_prior": new_prior, "calibration": cal}))
    if report.channels:
        report.notes.append(
            "each calibrated prior is the channel's prior times the experiments' likelihood (D258)"
            if prior == "product"
            else "each calibrated prior replaces the channel's prior with the experiments' "
            "distribution, as Meridian does (D202)"
        )
    if report.channels and window:
        report.notes.append(
            "scope window (D640): each test's ROI is taken as the channel's ROI over the whole "
            "fitted window, whenever the test ran; this assumes the channel returned what the "
            "test measured throughout the history"
        )
    if report.channels and spec.channels and not window:
        lags = {c.adstock.max_lag for c in spec.channels}
        if max(lags) > 0:
            report.notes.append(
                "a calibrated ROI prior counts the carryover after a test ends (Meridian's "
                "definition); a test read out over its own dates only misses that carryover, "
                "so its ROI is a little low"
            )
    out = ModelSpec.model_validate({**spec.model_dump(), "channels": channels})
    return out, report

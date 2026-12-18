"""The Caliper engine: Meridian 2.1's geo model in Rust (engine/core), sampled with nuts-rs.

`CaliperRustEngine.fit(spec, data)` maps a `ModelSpec` and an `MMMDataset` onto
the Rust model (`_caliper_engine.fit_mmm`) and summarises the posterior as
`Estimate`s with 90% intervals. Diagnostics come from engine/diag through
`caliper.diagnostics.diagnose`.

The runner `caliper` (in `caliper.runs.RUNNERS`) fits a recorded manifest on its
frozen data snapshot, so `caliper replay` reruns it. A fit is a pure function
of (spec, data, seed): the same seed gives bit-identical draws on any thread
count, so replay hashes match exactly.

Mapping from the spec (anything else is rejected, not silently ignored):

- every channel needs geometric adstock and Hill saturation, and one shared
  `max_lag` (Meridian has a single max lag);
- `roi_prior` (log-normal) per channel; channels without one get Meridian's
  default LogNormal(0.2, 0.9); a calibration with `prior_rule: product` adds the
  tests' Gaussian likelihood on that channel's ROI to the prior (D258);
- `seasonality`: "knots" is Meridian's default (one knot per period for geo
  models, or `knots` equally spaced knots); "none" is a single knot (a constant
  baseline); "fourier" is not supported;
- with one knot per period, a control or channel that is the same in every geo
  is refused (`E_GEO_INVARIANT`), as Meridian refuses it (D161);
- channels whose spend moves in (near) perfect lockstep are refused
  (`E_COLLINEAR_CHANNELS`), as Meridian's EDA refuses them (D273, D310);
- a channel with no spend (or no media) in the weeks fitted is refused
  (`E_CHANNEL_NO_SPEND`, D627): there is nothing to estimate it from; so is a
  calibrated channel with no spend in its ROI calibration periods (D628);
- `kpi_is_revenue=False` needs `revenue_per_kpi` (ROI is reported in revenue);
- media is the dataset's exposure for channels with an `exposure_column`, else
  spend (spend is always what ROI is measured against);
- held out: the last `holdout.last_n_periods` (known values set aside; they
  stay in the KPI scaling, as in Meridian);
- sampling: the model is Meridian's, sampled in coordinates where each channel's
  and control's geo deviations and the baseline knots are rotated into
  orthonormal contrasts (a volume-preserving linear map; draws are reported in
  Meridian's parameters, D205);
- `likelihood`: normal (Meridian's), or poisson / negative_binomial for a count
  KPI, with the same mean (D204); counts must be whole and non-negative;
- unobserved: cells where `kpi_observed` is False leave the likelihood and
  the KPI scaling, and their values are ignored, while media and controls
  still flow through them (D127; stock Meridian can't express this).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from caliper.contracts import (
    Diagnostics,
    EngineInfo,
    Estimate,
    ModelSpec,
    RunManifest,
    RunResult,
    RunStatus,
)
from caliper.engines import FitOutput, MMMDataset, model_population, register, register_fit_engine
from caliper.engines.checks import (
    conform,
    require_geo_variation,
    require_grain,
    require_separable_channels,
)
from caliper.engines.errors import (
    BadOptionError,
    IncompatibleRunError,
    NoSpendChannelError,
    UnsupportedSpecError,
)
from caliper.runs import register as register_runner

__all__ = ["CaliperRustEngine", "UnsupportedSpecError", "engine_info"]

NAME = "caliper"
CI_LEVEL = 0.9
MAX_THREADS = 8
#: Draws that are deterministic transforms of the sampled parameters: not checked.
EXCLUDED_PARAMS = ("beta_gm", "cp_latest_mult")
#: See `CaliperRustEngine.input_mapping_version`.
INPUT_MAPPING_VERSION = 2
#: Derived draws behind the reported estimates: not in R-hat/ESS, but must be finite.
ESTIMATE_PARAMS = ("roi", "mroi", "incremental_outcome")


def _engine():
    import _caliper_engine  # built with `make engine`

    return _caliper_engine


def model_config(spec: ModelSpec) -> dict:
    """The Rust `ModelConfig` (JSON-able) for a spec."""
    from caliper.calibration import DEFAULT_ROI_PRIOR

    lags = set()
    roi = []
    for ch in spec.channels:
        if ch.adstock.family != "geometric":
            raise UnsupportedSpecError(f"{ch.name}: adstock {ch.adstock.family} (only geometric)")
        if ch.saturation.family != "hill":
            raise UnsupportedSpecError(f"{ch.name}: saturation {ch.saturation.family} (only hill)")
        lags.add(ch.adstock.max_lag)
        p = ch.roi_prior or DEFAULT_ROI_PRIOR
        cal = ch.calibration
        if cal is not None and cal.prior_rule == "product":
            # The prior times the tests' likelihood on ROI, exactly (D258).
            roi.append(
                {
                    "dist": "log_normal_with_observation",
                    "mu": p.mu,
                    "sigma": p.sigma,
                    "obs": cal.roi,
                    "obs_se": cal.roi_se,
                }
            )
        else:
            roi.append({"dist": "log_normal", "mu": p.mu, "sigma": p.sigma})
    if len(lags) != 1:
        raise UnsupportedSpecError(f"channels need one shared max_lag, got {sorted(lags)}")
    # Sampled in the geo-contrast and knot-contrast coordinates (D205), with each geo's
    # level carrying its mean media contribution (the media-level shift, D623): the same
    # model and posterior, without the intercept-media ridge that made fits diverge.
    cfg: dict = {
        "max_lag": lags.pop(),
        "priors": {"roi_m": roi},
        "geo_contrasts": True,
        "knot_contrasts": True,
        "media_level_shift": True,
        "media_level_shift_per_geo": True,
    }
    if spec.seasonality == "none":
        cfg["knots"] = 1
    elif spec.seasonality == "fourier":
        raise UnsupportedSpecError("fourier seasonality (Meridian uses knots)")
    elif spec.knots is not None:
        cfg["knots"] = spec.knots
    if spec.likelihood not in (None, "normal"):
        cfg["likelihood"] = spec.likelihood
    return cfg


#: Region-specific seasonality (D626, adopted by D627): yearly Fourier pairs per geo, each
#: pair's geo spread under HalfNormal(scale) on the model's KPI scale, on fits whose
#: training periods span at least GEO_SEASON_MIN_WEEKS (a yearly cycle seen half again, so
#: it isn't any one-off). Two harmonics, as tuned (D626) and confirmed on a second holdout
#: (D627); 0 turns it off.
GEO_SEASON_HARMONICS = 2
GEO_SEASON_XI_SCALE = 1.0
GEO_SEASON_MIN_WEEKS = 78
#: Prior scale for the shrunk per-region linear trend (D712).
GEO_TREND_XI_SCALE = 1.0
_DAYS_PER_YEAR = 365.25


#: Set by `region_seasonality_as` around refits of part of a fit's history.
_GEO_SEASON_PINNED: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "caliper_geo_season_pinned", default=None
)


def region_seasonality_on(spec: ModelSpec, dates) -> bool:
    """Whether a fit of `spec` on `dates` models region-specific seasonality (D626): for
    knot seasonality with GEO_SEASON_HARMONICS set, on when its training periods (the
    spec's holdout excluded) span at least GEO_SEASON_MIN_WEEKS weeks, unless
    `region_seasonality_as` fixed it."""
    if spec.seasonality != "knots" or GEO_SEASON_HARMONICS < 1:
        return False
    pinned = _GEO_SEASON_PINNED.get()
    if pinned is not None:
        return pinned
    trained = list(dates)[: max(len(dates) - spec.holdout.last_n_periods, 0)]
    if len(trained) < 2:
        return False
    return (trained[-1] - trained[0]).days / 7 + 1 >= GEO_SEASON_MIN_WEEKS


@contextlib.contextmanager
def region_seasonality_as(spec: ModelSpec, dates):
    """Within it, fits decide region-specific seasonality as a fit of `spec` on `dates`
    does: for the checks that refit part of a fit's history (backtests, LFO), so a shorter
    window refits the same model rather than one without the term."""
    token = _GEO_SEASON_PINNED.set(region_seasonality_on(spec, dates))
    try:
        yield
    finally:
        _GEO_SEASON_PINNED.reset(token)


def _season_term(i: str, *, has_season: bool = True, has_trend: bool = False) -> str:
    """A 1-based basis column's name: sin1, cos1, sin2, ..., trend."""
    k = int(i) - 1
    if k < 0:
        return i
    season_cols = 2 * GEO_SEASON_HARMONICS if has_season else 0
    if has_trend and k == season_cols:
        return "trend"
    return f"{'sin' if k % 2 == 0 else 'cos'}{k // 2 + 1}"


def geo_seasonality(spec: ModelSpec, dates) -> dict | None:
    """The engine's `geo_seasonality` block for a fit on `dates` (D626, D712), or None.

    Meridian's time effect (the knots) is shared by every geo, so a region whose seasons
    or growth rate differ from the others' leaves its own swing in the residuals, where any
    channel whose spend moves with it takes it as media effect. This gives each geo its own
    centred deviation along:
    - yearly Fourier terms (when `region_seasonality_on` is True, D626), and/or
    - a centred linear time trend in [-1, 1] (when `spec.geo_trend` is True, D712),
    each shrunk toward zero by `HalfNormal(scale)` so identical regions collapse to the
    national baseline."""
    if len(dates) < 2:
        return None
    use_season = region_seasonality_on(spec, dates)
    use_trend = bool(getattr(spec, "geo_trend", False))
    if not use_season and not use_trend:
        return None
    day = np.array([d.toordinal() for d in dates], dtype=float)
    cols: list[np.ndarray] = []
    xi: list[dict[str, object]] = []
    if use_season:
        for k in range(1, GEO_SEASON_HARMONICS + 1):
            ph = 2 * np.pi * k * day / _DAYS_PER_YEAR
            cols += [np.sin(ph), np.cos(ph)]
            xi += [
                {"dist": "half_normal", "scale": float(GEO_SEASON_XI_SCALE)},
                {"dist": "half_normal", "scale": float(GEO_SEASON_XI_SCALE)},
            ]
    if use_trend:
        span = float(day[-1] - day[0])
        t_norm = 2.0 * (day - 0.5 * (day[0] + day[-1])) / span if span > 0 else np.zeros_like(day)
        cols.append(t_norm)
        xi.append({"dist": "half_normal", "scale": float(GEO_TREND_XI_SCALE)})
    basis = np.stack(cols, axis=1)
    return {
        "basis": [float(v) for v in basis.ravel()],
        "n_terms": int(basis.shape[1]),
        "xi": xi,
    }


#: Default HalfNormal shrinkage scale for partially-pooled channel changepoints.
CHANGEPOINT_ZETA_SCALE = 0.5


def channel_changepoints(spec: ModelSpec, dates: list) -> dict | None:
    """Map `spec.changepoints` dates onto period indices for the Rust engine, or None."""
    raw = getattr(spec, "changepoints", None)
    if not raw:
        return None
    t_n = len(dates)
    per_channel: list[list[int]] = []
    any_cp = False
    for ch in spec.channels:
        cp_dates = sorted(set(raw.get(ch.name) or []))
        indices: list[int] = []
        for d in cp_dates:
            idx = next((i for i, dt in enumerate(dates) if dt >= d), None)
            if idx is not None and 0 < idx < t_n:
                indices.append(idx)
        indices = sorted(set(indices))
        if indices:
            any_cp = True
        per_channel.append(indices)
    if not any_cp:
        return None
    return {
        "per_channel": per_channel,
        "zeta": {"dist": "half_normal", "scale": float(CHANGEPOINT_ZETA_SCALE)},
    }


def calibrated_config(spec: ModelSpec, data: MMMDataset) -> dict:
    """`model_config` plus what depends on the dataset's periods: the ROI calibration
    periods (D202), region-specific seasonality (D626), and channel changepoints."""
    from caliper.calibration import calibration_mask

    cfg = model_config(spec)
    gs = geo_seasonality(spec, list(data.dates))
    if gs is not None:
        cfg["geo_seasonality"] = gs
    cp = channel_changepoints(spec, list(data.dates))
    if cp is not None:
        cfg["changepoints"] = cp
    try:
        mask = calibration_mask(spec, list(data.dates))
    except ValueError as exc:
        raise UnsupportedSpecError(str(exc)) from exc
    if mask is not None:
        cfg["roi_calibration_period"] = mask
    return cfg


#: The product's NUTS target acceptance when the spec leaves it unset (D623).
DEFAULT_TARGET_ACCEPT = 0.9


def sampler_config(spec: ModelSpec, seed: int | None = None) -> dict:
    s = spec.sampler
    cfg: dict = {
        "chains": s.chains,
        "warmup": s.warmup,
        "draws": s.draws,
        "seed": s.seed if seed is None else seed,
        "threads": max(1, min(s.chains, MAX_THREADS)),
        # A low-rank mass matrix learns the ROI-eta and knot correlations the diagonal
        # cannot, updated every 50 warmup draws, and a target acceptance of 0.9 (the
        # engine's own default is Meridian's 0.85): D623.
        "adapt": "low_rank",
        "mass_matrix_update_freq": 50,
        "target_accept": DEFAULT_TARGET_ACCEPT if s.target_accept is None else s.target_accept,
    }
    if s.init_radius is not None:
        cfg["init_radius"] = float(s.init_radius)
    return cfg


def arrays(spec: ModelSpec, data: MMMDataset) -> dict[str, np.ndarray | None]:
    """The arrays `fit_mmm` takes, from the dataset (channels in spec order)."""
    order = [data.channels.index(c.name) for c in spec.channels] if spec.channels else []
    missing = [c.name for c in spec.channels if c.name not in data.channels]
    if missing:
        raise UnsupportedSpecError(f"channels not in the dataset: {missing}")
    spend = np.ascontiguousarray(data.spend[:, :, order], dtype=np.float64)
    # Per channel, as the spec says and as the Meridian adapter does: impressions where the
    # channel names an `exposure_column`, spend otherwise (D160; D126 used the dataset's
    # exposure for every channel whenever it had any).
    media = spend.copy()
    for j, (ch, i) in enumerate(zip(spec.channels, order, strict=True)):
        if ch.exposure_column is not None:
            if data.exposure is None:
                raise UnsupportedSpecError(
                    f"channel {ch.name!r} wants exposure but the dataset has none"
                )
            media[:, :, j] = data.exposure[:, :, i]
    controls = None
    if spec.controls:
        idx = [data.control_names.index(c) for c in spec.controls]
        controls = np.ascontiguousarray(data.controls[:, :, idx], dtype=np.float64)
    rpk = None
    if not spec.kpi_is_revenue:
        if data.revenue_per_kpi is None:
            raise UnsupportedSpecError("a non-revenue KPI needs revenue_per_kpi")
        rpk = np.full(data.kpi.shape, float(data.revenue_per_kpi))
    g, t = data.kpi.shape
    hold = np.zeros((g, t))
    n = spec.holdout.last_n_periods
    if n:
        hold[:, t - n :] = 1.0
    known = None
    if data.kpi_observed is not None and not np.asarray(data.kpi_observed, dtype=bool).all():
        known = np.asarray(data.kpi_observed, dtype=bool)
    kpi = np.asarray(data.kpi, dtype=np.float64)
    if known is None and not np.isfinite(kpi).all():
        raise UnsupportedSpecError("KPI has non-finite values but no kpi_observed mask")
    return {
        "kpi": kpi,
        "population": model_population(spec.geo_scale, data, spec.holdout.last_n_periods),
        "media": np.ascontiguousarray(media, dtype=np.float64),
        "spend": spend,
        "controls": controls,
        "revenue_per_kpi": rpk,
        "holdout": hold if hold.any() else None,
        "kpi_observed": None if known is None else known.astype(np.float64),
    }


def require_spend(spec: ModelSpec, data: MMMDataset) -> None:
    """Refuse a spec channel with no spend, or no exposure where it models its exposure,
    in the fit's periods (D627).

    The model has nothing to learn such a channel's effect from, and its ROI has no spend
    to divide by; the core would stop on it ("media channel 0 is all zeros"). It happens
    to a channel that launched in the days after the last whole week (daily data is summed
    into whole weeks from its first day, so those days aren't fitted) or that was dark for
    the whole window. The spec names the channel, so the fix is the spec's: leave it out,
    and fit it once it has spent. Missing, infinite or negative values aren't "no spend":
    they are left to the checks that name them."""
    if len(data.dates) == 0:
        return
    reasons = []
    for c in spec.channels:
        if c.name not in data.channels:
            continue  # refused by `validate` with its own reason
        i = data.channels.index(c.name)
        spend = np.asarray(data.spend[:, :, i], dtype=float)
        media = None  # the model's media is spend unless the channel names its exposure
        if c.exposure_column is not None and data.exposure is not None:
            media = np.asarray(data.exposure[:, :, i], dtype=float)
        if any(not np.isfinite(x).all() or (x < 0).any() for x in (spend, media) if x is not None):
            continue
        if spend.sum() <= 0:
            reasons.append(f"{c.name!r} has no spend")
        elif media is not None and media.sum() <= 0:
            reasons.append(f"{c.name!r} has spend but no exposure (its {c.exposure_column})")
    if not reasons:
        require_calibration_spend(spec, data)
        return
    one = len(reasons) == 1
    raise NoSpendChannelError(
        f"{'; '.join(reasons)} in the {len(data.dates)} periods of the fit's window (those "
        f"starting {data.dates[0]} to {data.dates[-1]}), so the model can't estimate "
        f"{'its' if one else 'their'} effect",
        hint="Leave the channel out of the spec's channels and fit again; fit it once it has "
        "spent (or, for exposure, once its impressions are in the data). Daily data is summed "
        "into whole weeks from its first day, so the days after the last whole week aren't "
        "fitted.",
    )


def require_calibration_spend(spec: ModelSpec, data: MMMDataset) -> None:
    """Refuse a calibrated channel with spend in the fit but none in its ROI calibration
    periods (the periods `calibration.calibration_mask` hands the core).

    A calibrated channel's ROI prior is on the spend in those periods (Meridian's
    `roi_calibration_period`), so with none there it has nothing to divide by; the core
    stopped on it with "media channel 1 has no spend in its ROI calibration period", an
    index rather than a name. It happens when a test's dates and the spend data disagree
    (a test logged against the wrong dates, or spend missing for the test's weeks). A
    calibration whose dates cover no fitted period is left to `calibrated_config`, which
    names it; bad spend values are left to the checks that name them."""
    from caliper.calibration import calibration_mask

    try:
        mask = calibration_mask(spec, list(data.dates))
    except ValueError:
        return  # refused by `calibrated_config` with its own reason
    if mask is None:
        return
    m = np.asarray(mask, dtype=bool).reshape(len(data.dates), len(spec.channels))
    reasons = []
    for j, c in enumerate(spec.channels):
        if c.calibration is None or c.name not in data.channels:
            continue
        spend = np.asarray(data.spend[:, :, data.channels.index(c.name)], dtype=float)
        if not np.isfinite(spend).all() or (spend < 0).any() or spend.sum() <= 0:
            continue  # bad values, or no spend at all: `require_spend`'s and the checks'
        if spend[:, m[:, j]].sum() <= 0:
            when = ", ".join(f"{p.start} to {p.end}" for p in c.calibration.periods)
            n = int(m[:, j].sum())
            reasons.append(
                f"{c.name!r} has spend, but none in its ROI calibration period ({when}: "
                f"{n} fitted period{'s' if n != 1 else ''})"
            )
    if not reasons:
        return
    raise NoSpendChannelError(
        f"{'; '.join(reasons)}, so its experiments' ROI has no spend to be measured against",
        hint="A calibrated channel's ROI prior is the return on its spend during the test, so "
        "the test's dates must cover weeks where the channel spent in the data. Check the "
        "experiment's dates against the channel's spend (a test logged against the wrong "
        "dates, or the test weeks' spend missing from the media table), or fit without that "
        "calibration.",
    )


def _interval(draws: np.ndarray) -> tuple[float, float, float]:
    lo, hi = np.quantile(draws, [(1 - CI_LEVEL) / 2, (1 + CI_LEVEL) / 2])
    return float(np.mean(draws)), float(lo), float(hi)


def estimates(spec: ModelSpec, fit: dict) -> list[Estimate]:
    """Posterior mean and 90% equal-tailed interval per channel and metric."""
    names = list(fit["param_names"])
    alpha = [names.index(f"alpha_m.{i + 1}") for i in range(len(spec.channels))]
    per_metric = {
        "roi": fit["roi"],
        "mroi": fit["mroi"],
        "contribution": fit["incremental_outcome"],
        "adstock_decay": fit["params"][:, :, alpha],
    }
    out = []
    for metric, arr in per_metric.items():
        for i, ch in enumerate(spec.channels):
            mean, lo, hi = _interval(np.asarray(arr)[:, :, i].reshape(-1))
            out.append(
                Estimate(
                    channel=ch.name,
                    metric=metric,
                    estimate=mean,
                    ci_low=lo,
                    ci_high=hi,
                    ci_level=CI_LEVEL,
                )
            )
    return out


def fit_draws(fit: dict) -> dict[str, np.ndarray]:
    """Every draw a fit returns, keyed by name: derived quantities, then each parameter."""
    draws = {
        "roi": fit["roi"],
        "mroi": fit["mroi"],
        "incremental_outcome": fit["incremental_outcome"],
        "beta_gm": fit["beta_gm"],
    }
    if "cp_latest_mult" in fit:
        draws["cp_latest_mult"] = fit["cp_latest_mult"]
    for i, n in enumerate(fit["param_names"]):
        draws[n] = fit["params"][:, :, i]
    return draws


def param_labels(
    names: list[str],
    geos: list[str],
    channels: list[str],
    controls: list[str],
    baseline_geo: int,
) -> dict[str, str]:
    """Readable labels for the core's parameter names (1-based, dot separated), so a
    diagnostic names "tau_g[US-AK]" rather than "tau_g_excl_baseline.2" (D192).

    `tau_g_excl_baseline` skips the baseline geo (the first with the largest population,
    as Meridian and the core choose it); `beta_gm_dev` and `gamma_gc_dev` are geo-major."""

    def pick(seq: list[str], i: str) -> str:
        k = int(i) - 1
        return seq[k] if 0 <= k < len(seq) else i

    out: dict[str, str] = {}
    for name in names:
        base, *idx = name.split(".")
        if base == "tau_g_excl_baseline" and len(idx) == 1:
            j = int(idx[0]) - 1
            g = j if j < baseline_geo else j + 1
            label = f"tau_g[{geos[g] if g < len(geos) else idx[0]}]"
        elif base in ("alpha_m", "ec_m", "eta_m", "roi_m") and len(idx) == 1:
            label = f"{base}[{pick(channels, idx[0])}]"
        elif base in ("gamma_c", "xi_c") and len(idx) == 1:
            label = f"{base}[{pick(controls, idx[0])}]"
        elif base == "sigma" and len(idx) == 1:
            label = f"sigma[{pick(geos, idx[0])}]"
        elif base == "beta_gm_dev" and len(idx) == 2:
            label = f"beta_gm_dev[{pick(geos, idx[0])}, {pick(channels, idx[1])}]"
        elif base == "gamma_gc_dev" and len(idx) == 2:
            label = f"gamma_gc_dev[{pick(geos, idx[0])}, {pick(controls, idx[1])}]"
        elif base == "season_dev" and len(idx) == 2:
            label = f"season_dev[{pick(geos, idx[0])}, {_season_term(idx[1])}]"
        elif base == "season_xi" and len(idx) == 1:
            label = f"season_xi[{_season_term(idx[0])}]"
        elif base == "cp_zeta" and len(idx) == 1:
            label = f"cp_zeta[{pick(channels, idx[0])}]"
        elif base == "cp_dev" and len(idx) == 2:
            label = f"cp_dev[{pick(channels, idx[0])}, interval_{idx[1]}]"
        elif idx:
            label = f"{base}[{', '.join(idx)}]"
        else:
            label = name
        out[name] = label
    return out


def diagnostics(fit: dict, labels: dict[str, str] | None = None) -> Diagnostics:
    """Convergence over every sampled parameter, with reasons, exactly as for the reference
    engines (`caliper.diagnostics.check_draws`, D108), naming the slowest parameters by
    `labels` (D192). The Hill slope is fixed in the model config and not returned, so
    nothing here is fixed (D162)."""
    from caliper.diagnostics import check_draws

    return check_draws(
        fit_draws(fit),
        excluded=EXCLUDED_PARAMS,
        divergences=int(np.asarray(fit["diverging"], dtype=bool).sum()),
        estimate_params=ESTIMATE_PARAMS,
        labels=labels,
    )


@dataclass
class CaliperRustEngine:
    """The default `caliper fit` engine: in process, no Modal, no paid compute (D160).

    It has the interface `caliper_adapters.runs` drives every fit engine through
    (`validate`, `fit`, `is_cached`, `remote`, `variant`), so its runs, manifests,
    stored results, replay and diagnostics are recorded exactly as for the
    reference engines."""

    name: str = NAME
    implementation: str = "rust"
    #: Runs locally: never behind the paid compute gate.
    remote: bool = False
    variant: str = "cpu"
    #: Replay reruns the fit (seconds, bit-identical per seed) instead of reading the
    #: stored result, so `caliper replay` really checks it.
    replay_reruns: bool = True
    #: How a spec and dataset become the core's inputs. Recorded in each fit's params
    #: (`input_mapping`) so a replay after a mapping change is refused instead of
    #: reported as a mismatch. 1: D126 (the dataset's exposure for every channel);
    #: 2: D160 (exposure only where the channel names an `exposure_column`).
    input_mapping_version: int = INPUT_MAPPING_VERSION
    excluded_params: tuple[str, ...] = EXCLUDED_PARAMS
    estimate_params: tuple[str, ...] = ESTIMATE_PARAMS

    def version(self) -> str:
        return _engine().core_version

    def fixed_for(self, spec: ModelSpec) -> tuple[str, ...]:
        return ()

    def is_cached(self, spec: ModelSpec, data: MMMDataset) -> bool:
        return False

    def validate(self, spec: ModelSpec, data: MMMDataset) -> None:
        """Refuse what the model can't fit, before fitting: the calendar, the spec mapping,
        missing channels or controls, and inputs with no geo variation under one knot per
        period, and channels that move in lockstep (D310). Unobserved KPI cells are fine: they are left out (D127)."""
        problems = []
        if len(data.geos) < 2:
            problems.append("the Caliper engine fits geo models; the dataset has one geo")
        problems += [
            f"channel {c.name!r} is not in the dataset {data.channels}"
            for c in spec.channels
            if c.name not in data.channels
        ]
        problems += [
            f"control {c!r} is not in the dataset {data.control_names}"
            for c in spec.controls
            if c not in data.control_names
        ]
        if spec.likelihood in ("poisson", "negative_binomial"):
            kpi = np.asarray(data.kpi, dtype=float)
            known = np.isfinite(kpi)
            if data.kpi_observed is not None:
                known &= np.asarray(data.kpi_observed, dtype=bool)
            bad = known & ((kpi < 0) | (np.round(kpi) != kpi))
            if bad.any():
                problems.append(
                    f"a {spec.likelihood} likelihood needs whole, non-negative KPI values; "
                    f"{int(bad.sum())} observed cells aren't"
                )
        if spec.holdout.last_n_periods >= len(data.dates):
            problems.append(
                f"holdout of {spec.holdout.last_n_periods} periods leaves no training data"
            )
        try:
            model_config(spec)
        except UnsupportedSpecError as exc:
            problems.append(str(exc))
        if problems:
            raise UnsupportedSpecError("; ".join(problems))
        require_grain(spec, data)
        require_spend(spec, data)
        require_geo_variation(spec, data)
        require_separable_channels(spec, data)
        arrays(spec, data)
        calibrated_config(spec, data)

    def fit(
        self,
        spec: ModelSpec,
        data: MMMDataset,
        seed: int | None = None,
        *,
        log_lik: bool = False,
        use_cache: bool | None = None,  # noqa: ARG002 - nothing to cache: fits take seconds
    ) -> FitOutput:
        """Fit `spec` to `data`. With `log_lik=True`, `draws["log_lik"]` holds each
        draw's pointwise log-likelihood (chain, draw, geo, time) on the KPI's
        scale, NaN where the KPI is unobserved, and `extra["log_lik_observed"]`
        marks the cells the fit conditioned on (for `caliper.ensemble`)."""
        eng = _engine()
        require_spend(spec, data)
        cfg = {"model": calibrated_config(spec, data), "sampler": sampler_config(spec, seed)}
        if log_lik:
            cfg["log_lik"] = True
        inputs = arrays(spec, data)
        t0 = time.perf_counter()
        fit = eng.fit_mmm(json.dumps(cfg), **inputs)
        wall = time.perf_counter() - t0
        draws = fit_draws(fit)
        labels = param_labels(
            list(fit["param_names"]),
            list(data.geos),
            [c.name for c in spec.channels],
            list(spec.controls),
            int(np.argmax(inputs["population"])),
        )
        extra_ll = {}
        if log_lik:
            draws["log_lik"] = fit["log_lik"]
            extra_ll = {
                "log_lik_observed": np.asarray(fit["log_lik_observed"], dtype=bool),
                "kpi_known": np.asarray(fit["kpi_known"], dtype=bool),
            }
        return FitOutput(
            estimates=estimates(spec, fit),
            diagnostics=diagnostics(fit, labels),
            draws=draws,
            engine_version=self.version(),
            wall_seconds=wall,
            extra={
                "config": cfg,
                "n_gradients": [int(n) for n in fit["n_gradients"]],
                "sampler_seconds": float(fit["wall_seconds"]),
                "divergences": int(np.asarray(fit["diverging"]).sum()),
                "mean_tree_depth": float(np.mean(fit["depth"])),
                "channels": [c.name for c in spec.channels],
                "geos": list(data.geos),
                "param_names": list(fit["param_names"]),
                "spec": spec.model_dump(mode="json"),
                **extra_ll,
            },
        )


ENGINE = register(CaliperRustEngine())


def _make(variant: str | None = None) -> CaliperRustEngine:
    if variant not in (None, "cpu"):
        raise BadOptionError(
            f"the Caliper engine runs on this machine's CPU; there is no {variant!r} variant",
            hint="Drop --gpu: it applies to `--engine meridian` on Modal only.",
        )
    return CaliperRustEngine()


register_fit_engine(NAME, _make)


def engine_info() -> EngineInfo:
    return EngineInfo(name=NAME, version=ENGINE.version(), implementation="rust")


def _run(manifest: RunManifest, data: MMMDataset) -> RunResult:
    from caliper.manifest import result_hash

    if manifest.spec is None:
        raise ValueError("a caliper fit needs a spec")
    out = ENGINE.fit(manifest.spec, data, seed=manifest.seeds.get("engine"))
    done = manifest.model_copy(
        update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    return RunResult(
        manifest=done,
        diagnostics=out.diagnostics,
        estimates=out.estimates,
        result_hash=result_hash(out.estimates),
    )


def require_mapping(manifest: RunManifest) -> None:
    """Refuse to rerun a fit recorded under another input mapping (runs from before the
    version was recorded are version 1)."""
    recorded = manifest.params.get("input_mapping", 1)
    if recorded != INPUT_MAPPING_VERSION:
        raise IncompatibleRunError(
            f"run {manifest.run_id} was fitted with input mapping {recorded}; this checkout "
            f"maps specs to the Caliper engine with version {INPUT_MAPPING_VERSION}, so "
            "rerunning it wouldn't reproduce that fit",
            hint="Fit the spec again to get a run this checkout can replay; the old run's "
            "stored estimates are unchanged (`caliper runs show`).",
        )


def load_fit_data(session, manifest: RunManifest) -> MMMDataset:
    """The engine input for a recorded fit: its snapshot, conformed as the run recorded
    (`params.aggregation`), and checked against the recorded dataset hash if there is one."""
    from caliper.datasets import load_snapshot

    require_mapping(manifest)

    if manifest.data_snapshot_id is None:
        raise ValueError("a caliper fit needs a data snapshot")
    if manifest.spec is None:
        raise ValueError("a caliper fit needs a spec")
    data, aggregation = conform(manifest.spec, load_snapshot(session, manifest.data_snapshot_id))
    if aggregation != manifest.params.get("aggregation"):
        raise ValueError(
            f"run {manifest.run_id}: the recorded aggregation doesn't match what this checkout does"
        )
    want = manifest.params.get("dataset_hash")
    if want:
        from caliper.engines import dataset_hash

        got = dataset_hash(data)
        if got != want:
            raise ValueError(f"dataset changed since the run: hash {got[:12]} != {want[:12]}")
    return data


@register_runner(NAME)
def caliper_runner(manifest: RunManifest) -> RunResult:
    """`caliper replay`: refit the manifest's spec on its frozen data snapshot, at the grain
    the run recorded. Bit-identical per seed, so the result hash must match."""
    from caliper.db import session_scope

    with session_scope() as s:
        data = load_fit_data(s, manifest)
    return _run(manifest, data)

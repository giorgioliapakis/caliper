"""Checks every fit passes before it reaches an engine, and the one explicit transform.

Shared by the Caliper engine and the reference adapters, so a request is refused
the same way, with the same code, whichever engine it asks for.

- The calendar must match the spec's time grain: consecutive days for
  `time_grain="day"`, consecutive weeks (7-day steps) for `"week"`, no gaps.
- `conform()` is the only transform: daily data under a weekly spec is summed
  into complete 7-day weeks, explicitly, and the run records that it did.
- With one knot per period (Meridian's default for geo models), a control or
  channel that is the same in every geo is collinear with the time baseline.
  Meridian 2.1 refuses such a model (`ModelContext._validate_geo_invariants`);
  Caliper refuses it the same way, with the same rule, before any remote call (D161).
- Channels whose spend moves in (near) perfect lockstep can't be told apart by any
  model; they are refused with a remedy (combine them), as Meridian's EDA refuses
  them (D273, D310).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset, model_population
from caliper.engines.errors import (
    CollinearChannelsError,
    FitInputError,
    GeoInvariantError,
    TimeGrainError,
    UnsupportedSpecError,
)

STEP_DAYS = {"day": 1, "week": 7}
ADJECTIVE = {"day": "daily", "week": "weekly"}
#: Meridian's tolerance on the scaled data's spread across geos
#: (`ModelContext._check_if_no_geo_variation`, epsilon=1e-4).
GEO_VARIATION_EPS = 1e-4
#: The knot spacing the hint suggests, in periods (about one knot a month for weekly data).
SUGGESTED_KNOT_SPACING = 4


def cadence(dates: list[date]) -> str | None:
    """'day' or 'week' for a contiguous calendar; None for 0-1 dates. Raises on gaps or mixed steps."""
    if len(dates) < 2:
        return None
    first = (dates[1] - dates[0]).days
    for a, b in zip(dates, dates[1:], strict=False):
        if first not in STEP_DAYS.values() or (b - a).days != first:
            raise TimeGrainError(
                f"the calendar isn't contiguous daily or weekly: {a.isoformat()} is followed by "
                f"{b.isoformat()} ({(b - a).days} days)",
                hint="Load the data with one row per day and no gaps in dataset.yaml's complete "
                "range (`caliper data load` does this from the contract's tables); a missing KPI "
                "day is sent with observed: false, not left out.",
            )
    return "day" if first == 1 else "week"


def require_grain(spec: ModelSpec, data: MMMDataset) -> None:
    """The dataset's periods are the spec's periods."""
    got = cadence(data.dates)
    if got is not None and got != spec.time_grain:
        raise TimeGrainError(
            f"the spec's time grain is {spec.time_grain!r} but the dataset's calendar is "
            f"{ADJECTIVE[got]}",
            hint="Daily data under a weekly spec is aggregated by `caliper fit`; other mismatches "
            "need the spec's time_grain changed to match the data.",
        )


def _weekly(data: MMMDataset, n_weeks: int) -> MMMDataset:
    G = len(data.geos)
    n = n_weeks * 7

    def flows(a: np.ndarray) -> np.ndarray:  # summed: KPI, spend, exposure
        a = np.asarray(a, dtype=float)[:, :n]
        return a.reshape(G, n_weeks, 7, *a.shape[2:]).sum(axis=2)

    controls = None
    if data.controls is not None:  # levels (price, sentiment...): averaged over the week
        c = np.asarray(data.controls, dtype=float)[:, :n]
        controls = c.reshape(G, n_weeks, 7, c.shape[2]).mean(axis=2)
    observed = None
    if data.kpi_observed is not None:  # a week is observed only if all 7 days are
        o = np.asarray(data.kpi_observed, dtype=bool)[:, :n]
        observed = o.reshape(G, n_weeks, 7).all(axis=2)
    return MMMDataset(
        dates=[data.dates[7 * w] for w in range(n_weeks)],
        geos=list(data.geos),
        channels=list(data.channels),
        kpi=flows(data.kpi),
        spend=flows(data.spend),
        population=np.asarray(data.population, dtype=float),
        exposure=None if data.exposure is None else flows(data.exposure),
        controls=controls,
        control_names=list(data.control_names),
        revenue_per_kpi=data.revenue_per_kpi,
        snapshot_id=data.snapshot_id,
        kpi_observed=observed,
        geo_coverage=dict(data.geo_coverage),
    )


def conform(spec: ModelSpec, data: MMMDataset) -> tuple[MMMDataset, dict[str, Any] | None]:
    """(dataset at the spec's grain, aggregation record or None). Raises TimeGrainError otherwise.

    Daily -> weekly: weeks start on the first date; only complete weeks are kept
    (trailing days are dropped and counted); KPI, spend and exposure are summed,
    controls averaged, and a week's KPI is observed only if all seven days are.
    """
    got = cadence(data.dates)
    if got is None or got == spec.time_grain:
        return data, None
    if not (got == "day" and spec.time_grain == "week"):
        raise TimeGrainError(
            f"the spec's time grain is {spec.time_grain!r} but the dataset is {ADJECTIVE[got]}; "
            "weekly data can't be split into days",
            hint="Set time_grain to 'week' in the spec, or fit daily data.",
        )
    n_weeks = len(data.dates) // 7
    if n_weeks < 2:
        raise TimeGrainError(
            f"{len(data.dates)} days make {n_weeks} complete week(s); a weekly fit needs more",
            hint="Load more history before fitting a weekly model.",
        )
    out = _weekly(data, n_weeks)
    record = {
        "from": "day",
        "to": "week",
        "week_start": data.dates[0].isoformat(),
        "weeks": n_weeks,
        "days_used": n_weeks * 7,
        "days_dropped": len(data.dates) - n_weeks * 7,
        "last_day_used": (data.dates[0] + timedelta(days=n_weeks * 7 - 1)).isoformat(),
        "flows": "sum (kpi, spend, exposure)",
        "controls": "mean",
        "kpi_observed": "all 7 days",
    }
    return out, record


# --- identifiability: inputs with no geo variation (D161) ---------------------------


def n_knots(spec: ModelSpec, n_periods: int) -> int:
    """How many knots the time baseline gets (Meridian's `get_knot_info` for a geo model)."""
    if spec.seasonality == "none":
        return 1
    if spec.knots is None:
        return n_periods
    if spec.knots > n_periods:
        raise UnsupportedSpecError(
            f"knots is {spec.knots} but the data has only {n_periods} periods",
            hint=f"Set knots to at most {n_periods}, e.g. about one per "
            f"{SUGGESTED_KNOT_SPACING} periods ({max(1, n_periods // SUGGESTED_KNOT_SPACING)}).",
        )
    return spec.knots


def _no_geo_variation(scaled: np.ndarray) -> np.ndarray:
    """Per column of a (G, T, K) array: True when its spread across geos is below
    Meridian's epsilon in every period."""
    with np.errstate(invalid="ignore"):
        spread = np.std(scaled, axis=0)  # (T, K)
    return np.all(spread < GEO_VARIATION_EPS, axis=0)


def geo_invariant_inputs(spec: ModelSpec, data: MMMDataset) -> dict[str, list[str]]:
    """Controls and channels that are the same in every geo, by Meridian 2.1's rule.

    The data is scaled as Meridian scales it before the check: controls are centred and
    divided by their sd over every geo and period; media (impressions for a channel with
    an `exposure_column`, else spend) is per person (divided by the geo's population, or
    the `geo_scale` the engine uses)
    and divided by the channel's median positive value. A control
    with no spread at all counts as the same in every geo.
    """
    out: dict[str, list[str]] = {"controls": [], "channels": []}
    if len(data.geos) < 2:
        return out
    if spec.controls:
        idx = [data.control_names.index(c) for c in spec.controls if c in data.control_names]
        if idx and data.controls is not None:
            c = np.asarray(data.controls, dtype=float)[:, :, idx]
            sd = c.reshape(-1, c.shape[2]).std(axis=0)
            safe = np.where(sd > 0, sd, 1.0)
            scaled = (c - c.reshape(-1, c.shape[2]).mean(axis=0)) / safe
            flat = _no_geo_variation(scaled) | (sd == 0)
            names = [data.control_names[i] for i in idx]
            out["controls"] = [n for n, bad in zip(names, flat, strict=True) if bad]
    chans = [ch for ch in spec.channels if ch.name in data.channels]
    if chans:
        j = [data.channels.index(ch.name) for ch in chans]
        # what each channel is modelled on: impressions where it names an exposure column
        media = np.asarray(data.spend, dtype=float)[:, :, j].copy()
        for k, (ch, i) in enumerate(zip(chans, j, strict=True)):
            if ch.exposure_column is not None and data.exposure is not None:
                media[:, :, k] = np.asarray(data.exposure, dtype=float)[:, :, i]
        # the scale the engine divides by: population, or mean KPI under geo_scale "kpi"
        scale = model_population(spec.geo_scale, data, spec.holdout.last_n_periods)
        pop = np.asarray(scale, dtype=float)[:, None, None]
        per_person = media / np.where(pop > 0, pop, 1.0)
        medians = []
        for k in range(per_person.shape[2]):
            pos = per_person[:, :, k][per_person[:, :, k] > 0]
            medians.append(float(np.median(pos)) if pos.size else 1.0)
        scaled = per_person / np.asarray(medians)[None, None, :]
        flat = _no_geo_variation(scaled)
        out["channels"] = [ch.name for ch, bad in zip(chans, flat, strict=True) if bad]
    return out


def require_geo_variation(spec: ModelSpec, data: MMMDataset) -> None:
    """Refuse, before any fit, a spec whose one-knot-per-period baseline can't be told apart
    from a control or channel that is the same in every geo."""
    T = len(data.dates)
    if len(data.geos) < 2 or n_knots(spec, T) < T:
        return
    bad = geo_invariant_inputs(spec, data)
    if not (bad["controls"] or bad["channels"]):
        return
    parts = []
    if bad["controls"]:
        parts.append("controls " + ", ".join(bad["controls"]))
    if bad["channels"]:
        parts.append("channels " + ", ".join(bad["channels"]))
    suggest = max(2, T // SUGGESTED_KNOT_SPACING)
    drop = f' or leave {", ".join(bad["controls"])} out of "controls"' if bad["controls"] else ""
    raise GeoInvariantError(
        f"{' and '.join(parts)} are the same in every geo. With one knot per period (the "
        f"default: {T} knots for {T} periods), the time baseline absorbs anything that only "
        "varies over time, so the model can't tell them apart from it (Meridian refuses this "
        "model as unidentifiable).",
        hint=f'Set "knots" in the spec to fewer than {T}, e.g. "knots": {suggest} (about one per '
        f"{SUGGESTED_KNOT_SPACING} periods){drop}. Nothing was fitted or spent.",
    )


# --- identifiability: channels that move in lockstep (D310) -------------------------

#: |correlation| of two channels' spend at or above which no model can split credit
#: between them: they are refused before any fit. Meridian 2.1's EDA refuses such data
#: too (D273: the adversarial world, r = 0.99997, VIF above 1000). 0.999 is a VIF of
#: about 500 for the pair; data noise alone keeps separable channels well below it.
LOCKSTEP_REFUSE = 0.999
#: At or above this the data can barely separate them: readiness warns (amber).
LOCKSTEP_WARN = 0.95
#: A channel whose spend is almost exactly a mix of several others (VIF on the
#: region-by-week panel, with an intercept) is refused too, even when no single pair
#: crosses LOCKSTEP_REFUSE.
VIF_REFUSE = 1000.0


@dataclass(frozen=True)
class Lockstep:
    """How tightly two channels' spend moves together: correlation of weekly national
    totals, the lowest correlation within any one region (week by week), and the
    correlation over every region-week (spend per person, less each region's mean).
    `refuse` when the region-by-week panel, or every region and the national totals,
    are at or above LOCKSTEP_REFUSE."""

    a: str
    b: str
    national: float
    geo_min: float | None
    panel: float
    basis: str = "spend"

    @property
    def worst(self) -> float:
        return max(
            self.panel, min(self.national, self.geo_min if self.geo_min is not None else 0.0)
        )

    @property
    def refuse(self) -> bool:
        every_geo = self.geo_min is not None and self.geo_min >= LOCKSTEP_REFUSE
        return self.panel >= LOCKSTEP_REFUSE or (every_geo and self.national >= LOCKSTEP_REFUSE)


#: Fewer complete weeks than this and the lockstep check can't say anything.
LOCKSTEP_MIN_WEEKS = 3


class LockstepUnavailableError(ValueError):
    """The lockstep check can't run on this data (too few weeks, missing or non-finite
    values); readiness shows it as unavailable, and the fit's own input checks decide."""


def _media(data: MMMDataset, names: list[str], spec: ModelSpec | None) -> tuple[np.ndarray, str]:
    """(G, T, C) of what each channel is fitted on, as the engine builds it: exposure where
    the spec's channel names an `exposure_column`, spend otherwise; and what that is."""
    idx = [data.channels.index(n) for n in names]
    x = np.array(np.asarray(data.spend, dtype=float)[:, :, idx], copy=True)
    basis = "spend"
    if spec is not None and data.exposure is not None:
        by = {c.name: c for c in spec.channels}
        for j, n in enumerate(names):
            ch = by.get(n)
            if ch is not None and ch.exposure_column is not None:
                x[:, :, j] = np.asarray(data.exposure, dtype=float)[:, :, idx[j]]
                basis = "media"
    return x, basis


def lockstep_inputs(
    data: MMMDataset, names: list[str], spec: ModelSpec | None = None
) -> tuple[np.ndarray, str]:
    """(G, W, C) weekly media for `names` (complete 7-day weeks for daily data) and its
    basis ("spend", or "media" when some channel is fitted on exposure). Raises
    LockstepUnavailableError when there are too few weeks or a value is missing."""
    x, basis = _media(data, names, spec)
    try:
        grain = cadence(data.dates)
    except TimeGrainError:
        grain = None
    if grain == "day":
        G, T, C = x.shape
        W = T // 7
        x = x[:, : W * 7].reshape(G, W, 7, C).sum(axis=2)
    if x.shape[1] < LOCKSTEP_MIN_WEEKS:
        raise LockstepUnavailableError(
            f"only {x.shape[1]} complete week(s) of data; the lockstep check needs "
            f"{LOCKSTEP_MIN_WEEKS} or more"
        )
    if not np.isfinite(x).all():
        raise LockstepUnavailableError("spend or exposure has missing or non-finite values")
    if not np.isfinite(np.asarray(data.population, dtype=float)).all():
        raise LockstepUnavailableError("population has missing or non-finite values")
    return x, basis


def _within_geo(x: np.ndarray, population: np.ndarray) -> np.ndarray:
    """(G, W, C) spend per person, less each region's own mean: the region-by-week
    variation a geo model learns from, without the regions' sizes (which would make
    every pair of channels look correlated)."""
    pop = np.asarray(population, dtype=float)[:, None, None]
    pc = x / np.where(pop > 0, pop, 1.0)
    return pc - pc.mean(axis=1, keepdims=True)


def _corr(u: np.ndarray, v: np.ndarray) -> float | None:
    if u.size < 3 or u.std() <= 0 or v.std() <= 0:
        return None
    return float(abs(np.corrcoef(u, v)[0, 1]))


def channel_lockstep(
    data: MMMDataset, channels: list[str] | None = None, spec: ModelSpec | None = None
) -> list[Lockstep]:
    """Every pair of channels whose weekly media (what the engine fits: exposure or spend,
    `lockstep_inputs`) correlates at LOCKSTEP_WARN or more anywhere (national, any region,
    or region by week), worst first. Channels with no variation are skipped (the
    variation check covers them). Raises LockstepUnavailableError."""
    names = [n for n in (channels if channels is not None else data.channels) if n in data.channels]
    idx = list(range(len(names)))
    x, basis = lockstep_inputs(data, names, spec)
    G, W, _ = x.shape
    nat = x.sum(axis=0)
    panel = _within_geo(x, data.population).reshape(G * W, -1)
    out = []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            r_nat, r_pan = _corr(nat[:, i], nat[:, j]), _corr(panel[:, i], panel[:, j])
            if r_nat is None or r_pan is None:
                continue
            geo = [_corr(x[g, :, i], x[g, :, j]) for g in range(G)] if G > 1 else []
            geo = [r for r in geo if r is not None]
            geo_min = min(geo) if geo else None
            item = Lockstep(names[i], names[j], r_nat, geo_min, r_pan, basis)
            if max(r_nat, r_pan, max(geo) if geo else 0.0) >= LOCKSTEP_WARN:
                out.append(item)
    return sorted(out, key=lambda p: -p.worst)


def panel_vif(
    data: MMMDataset, channels: list[str] | None = None, spec: ModelSpec | None = None
) -> dict[str, float]:
    """Each channel's VIF on the others over the region-by-week panel (media per person,
    less each region's mean; inf when it is an exact mix of them). Raises
    LockstepUnavailableError."""
    names = [n for n in (channels if channels is not None else data.channels) if n in data.channels]
    idx = list(range(len(names)))
    x, _ = lockstep_inputs(data, names, spec)
    panel = _within_geo(x, data.population).reshape(-1, len(idx))
    out = {}
    for k, name in enumerate(names):
        y = panel[:, k]
        ss = float((y**2).sum())
        if ss <= 0 or len(idx) < 2:
            continue
        others = np.delete(panel, k, axis=1)
        beta, *_ = np.linalg.lstsq(others, y, rcond=None)
        r2 = 1 - float(((y - others @ beta) ** 2).sum()) / ss
        out[name] = float("inf") if r2 >= 1 - 1e-12 else 1 / (1 - r2)
    return out


def _r(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}" if x < 0.9995 else f"{x:.4f}"


def lockstep_text(p: Lockstep) -> str:
    where = f"{_r(p.national)} week by week nationally, {_r(p.panel)} over every region and week"
    if p.geo_min is not None:
        where += f", at least {_r(p.geo_min)} within each region"
    return f"{p.a} and {p.b} move in lockstep ({p.basis} correlation {where})"


def require_separable_channels(spec: ModelSpec, data: MMMDataset) -> None:
    """Refuse, before any fit, channels whose spend moves in (near) perfect lockstep, or
    a channel that is almost exactly a mix of others. No model can split credit between
    them: the fit would only fail to converge (D273, D310)."""
    names = [c.name for c in spec.channels if c.name in data.channels]
    if len(names) < 2:
        return
    try:
        pairs = [p for p in channel_lockstep(data, names, spec) if p.refuse]
        mixes = {c: v for c, v in panel_vif(data, names, spec).items() if v >= VIF_REFUSE}
    except LockstepUnavailableError as exc:
        if "week" in str(exc):
            return  # too short to say; the grain and history checks decide
        raise FitInputError(
            f"Can't check the channels for lockstep: {exc}.",
            hint="Fill or drop the missing values (zero spend is a value) and refit.",
        ) from exc
    if not pairs and not mixes:
        return
    if pairs:
        what = "; ".join(lockstep_text(p) for p in pairs)
        combine = " + ".join(sorted({pairs[0].a, pairs[0].b}))
    else:
        worst = max(mixes, key=mixes.__getitem__)
        what = (
            f"{worst}'s spend is almost exactly a mix of other channels' spend "
            f"(variance inflation factor {mixes[worst]:.0f}; above {VIF_REFUSE:.0f} the data "
            "can't separate them)"
        )
        combine = worst + " and the channels it mixes"
    raise CollinearChannelsError(
        f"{what}. No model can tell how much each one earned: any split of credit fits "
        "the data equally well, so a fit would not converge and its numbers would mean "
        "nothing (Meridian refuses this data too).",
        hint=f"Combine them into one channel (add their spend: {combine}) and fit that; or, "
        "to measure them apart, change one on its own first (alternate them across "
        "regions for 6 to 8 weeks) or run a geo test on one. Nothing was fitted or spent.",
    )

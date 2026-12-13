"""`caliper design`: a geo test designed on a loaded snapshot, recorded as a run (D400-D403).

The design is meridian-geox's TBR design (`caliper.geo.design`) on the days before the
test. On top of it Caliper adds what a person needs to approve a launch: the revenue
the test puts at risk (read by the holdout cap, D101), its power against the effect
the latest fit expects, flags (underpowered, over the cap), and the launch change
list. A design run records `DesignInputs.as_params()` (D101) and is a pure function
of its manifest, so `caliper replay` recomputes it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from statistics import NormalDist
from typing import Any

import numpy as np

from caliper.contracts.experiment import DesignFlag, RiskBasis, TestDesign
from caliper.contracts.geo import (
    GeoCell,
    GeoDesignRequest,
    GeoExperimentType,
    GeoTestType,
)
from caliper.contracts.proposal import DesignInputs, TreatmentType
from caliper.engines import MMMDataset
from caliper.experiments import changes
from caliper.experiments.frame import KPI, snapshot_frame, window

#: Revenue lost per unit of spend removed, assumed when no fit gives one (D403).
ASSUMED_ROI_BOUND = 3.0
#: How far a region's recent weekly spend may differ from the spend a recorded curve
#: reading was taken at before that reading stops pricing a scale-up (D409).
BASELINE_TOLERANCE = 0.10


def recent_weekly_spend(ds, opt: DesignOptions) -> dict[str, float]:  # noqa: ANN001
    """Each region's weekly spend on the channel over the last test-length window before
    the test: the spend a scale-up multiplies, so the response curve is read there (D409)."""
    before = [i for i, d in enumerate(ds.dates) if d < opt.start_date][-opt.duration :]
    if opt.channel not in ds.channels or not before:
        return {}
    ch = ds.channels.index(opt.channel)
    period_days = (ds.dates[1] - ds.dates[0]).days if len(ds.dates) > 1 else 1
    per_week = 7 / (len(before) * max(period_days, 1))
    return {g: float(ds.spend[i, before, ch].sum()) * per_week for i, g in enumerate(ds.geos)}


DEFAULT_SCALE = {"geo_scale_down": 0.5, "geo_scale_up": 1.5}
#: The readout needs at least this many pre-test days per test day (meridian-geox, D95).
PRETEST_MULTIPLE = 3


class DesignError(ValueError):
    """A test that can't be designed, read out or moved on, with a code and a hint."""

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


@dataclass(frozen=True)
class DesignOptions:
    """What to design. Defaults are meridian-geox's, plus a two-week post-period."""

    channel: str
    start_date: date
    end_date: date
    treatment_type: TreatmentType = "geo_holdout"
    scale: float | None = None
    max_share: float = 0.3
    post_period_days: int = 14
    alpha: float = 0.1
    power: float = 0.8
    test_type: str = "two_sided"
    n_candidates: int = 100_000
    min_r2: float = 0.8
    excluded_geos: tuple[str, ...] = ()
    included_control_geos: tuple[str, ...] = ()
    seed: int = 42
    roi_bound: float | None = None
    experiment_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.end_date < self.start_date:
            raise ValueError("end_date is before start_date")
        if self.treatment_type not in ("geo_holdout", "geo_scale_down", "geo_scale_up"):
            raise ValueError(f"unknown treatment_type {self.treatment_type!r}")
        m = self.multiplier
        if self.treatment_type == "geo_scale_down" and not 0 <= m < 1:
            raise ValueError("a scale-down needs --scale between 0 and 1 (e.g. 0.5)")
        if self.treatment_type == "geo_scale_up" and not m > 1:
            raise ValueError("a scale-up needs --scale above 1 (e.g. 1.5)")
        if not 0 < self.max_share < 0.5:
            raise ValueError("max_share must be between 0 and 0.5")
        if self.post_period_days < 0:
            raise ValueError("post_period_days must be >= 0")

    @property
    def multiplier(self) -> float:
        if self.treatment_type == "geo_holdout":
            return 0.0
        return self.scale if self.scale is not None else DEFAULT_SCALE[self.treatment_type]

    @property
    def duration(self) -> int:
        return (self.end_date - self.start_date).days + 1

    def as_params(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("start_date", "end_date"):
            d[k] = d[k].isoformat()
        d["excluded_geos"] = sorted(self.excluded_geos)
        d["included_control_geos"] = sorted(self.included_control_geos)
        return d

    @classmethod
    def from_params(cls, p: dict[str, Any]) -> DesignOptions:
        p = dict(p)
        for k in ("start_date", "end_date"):
            p[k] = date.fromisoformat(p[k])
        p["excluded_geos"] = tuple(p.get("excluded_geos") or ())
        p["included_control_geos"] = tuple(p.get("included_control_geos") or ())
        return cls(**p)


def experiment_id_for(opt: DesignOptions, workspace_id: str = "") -> str:
    """Stable per test: the workspace, the channel, the dates and the treatment."""
    key = json.dumps(
        [
            workspace_id,
            opt.channel,
            opt.start_date.isoformat(),
            opt.end_date.isoformat(),
            opt.treatment_type,
        ]
    )
    return (
        f"exp_{opt.channel}_{opt.start_date:%Y%m%d}_{hashlib.sha256(key.encode()).hexdigest()[:6]}"
    )


def _cell(opt: DesignOptions) -> GeoCell:
    m = opt.multiplier
    if opt.treatment_type == "geo_scale_up":
        return GeoCell(
            experiment_type=GeoExperimentType.HEAVY_UP, channel_ids=[opt.channel], budget_pct=m - 1
        )
    return GeoCell(
        experiment_type=GeoExperimentType.GO_DARK, channel_ids=[opt.channel], budget_pct=m - 1
    )


def _z(alpha: float, test_type: str) -> float:
    nd = NormalDist()
    return nd.inv_cdf(1 - alpha) if test_type == "one_sided" else nd.inv_cdf(1 - alpha / 2)


def compute_design(
    ds: MMMDataset,
    opt: DesignOptions,
    *,
    kpi: dict[str, Any] | None,
    roi: dict[str, Any] | None,
    holdout_cap_pct: float | None = None,
) -> TestDesign:
    """The design (pure: same snapshot, options, KPI and ROI, same answer).

    `kpi` is the snapshot's KPI definition (dataset.yaml); `roi` the latest fit's ROI for
    the channel, `{run_id, estimate, ci_low, ci_high}`, or None."""
    from caliper.geo import design as geo_design

    if opt.channel not in ds.channels:
        raise DesignError(
            "E_DESIGN_CHANNEL",
            f"Channel {opt.channel} is not in the snapshot.",
            hint=f"Choose one of {', '.join(ds.channels)}.",
        )
    if opt.duration < 7:
        raise DesignError("E_DESIGN_DATES", "A geo test needs at least 7 days.")
    frame, gaps = snapshot_frame(ds)
    pre = window(frame, end=opt.start_date - timedelta(days=1))
    pre_days = pre["date"].nunique()
    need = PRETEST_MULTIPLE * opt.duration
    if pre_days < need:
        raise DesignError(
            "E_DESIGN_HISTORY",
            f"The snapshot has {pre_days} days before the test; a {opt.duration}-day test "
            f"needs at least {need} (3 x its length) to design and read out.",
            hint="Load more history, start the test later, or make it shorter.",
        )
    ch = ds.channels.index(opt.channel)
    spend = np.asarray(ds.spend[:, :, ch], dtype=float)
    if opt.treatment_type != "geo_scale_up" and float(pre[opt.channel].sum()) <= 0:
        raise DesignError(
            "E_DESIGN_NO_SPEND",
            f"{opt.channel} has no spend before the test, so there is nothing to hold out.",
        )
    request = GeoDesignRequest(
        kpi=KPI,
        cells=[_cell(opt)],
        experiment_duration_days=opt.duration,
        alpha=opt.alpha,
        power=opt.power,
        test_type=GeoTestType(opt.test_type),
        n_candidates=opt.n_candidates,
        design_output_count=10,
        min_r2=opt.min_r2,
        max_conversions_percent=opt.max_share,
        excluded_geos=sorted(opt.excluded_geos),
        included_control_geos=sorted(opt.included_control_geos),
        excluded_dates=[d for d in gaps if d < opt.start_date],
        seed=opt.seed,
    )
    try:
        found = geo_design(pre, request)
    except ValueError as exc:
        raise DesignError("E_DESIGN_DATA", str(exc)) from None
    if not found.designs:
        raise DesignError(
            "E_NO_DESIGN",
            "No design passed the pre-test checks (R², A/A test, spend-response slope). "
            + " ".join(found.warnings),
            hint="Try a longer test, a larger --max-share, or --min-r2 lower (e.g. 0.6).",
        )
    best = found.designs[0]
    cell = best.cells[0]
    treated = sorted(cell.treatment_geos)
    inputs = DesignInputs(
        channel=opt.channel,
        treatment_geos=treated,
        start_date=opt.start_date,
        end_date=opt.end_date,
        treatment_type=opt.treatment_type,
    )
    exp_id = opt.experiment_id or experiment_id_for(opt)

    # revenue at risk (D403): the last test-length window before the test
    before = [i for i, d in enumerate(ds.dates) if d < opt.start_date][-opt.duration :]
    gi = [ds.geos.index(g) for g in treated]
    window_spend = float(spend[np.ix_(gi, before)].sum())
    is_revenue = bool((kpi or {}).get("is_revenue", True))
    rpk = 1.0 if is_revenue else ((kpi or {}).get("revenue_per_kpi") or ds.revenue_per_kpi)
    kpi_vals = np.asarray(ds.kpi, dtype=float)[:, before]
    if ds.kpi_observed is not None:
        kpi_vals = np.where(np.asarray(ds.kpi_observed)[:, before], kpi_vals, np.nan)
    seen = np.isfinite(kpi_vals)
    # unobserved cells are filled at the observed average, never read as zero (D111)
    kpi_total = float(np.nansum(kpi_vals) * kpi_vals.size / seen.sum()) if seen.any() else 0.0
    revenue = kpi_total * (rpk or 1.0)
    m = opt.multiplier
    scale_up = opt.treatment_type == "geo_scale_up"
    changed = window_spend * ((m - 1) if scale_up else (1 - m))
    warnings: list[str] = []
    flags: list[DesignFlag] = []
    curve_note = None
    if roi is not None and scale_up:
        # what the *extra* spend brings back, from the response curve: past saturation
        # that is far below the average ROI, so the average can't stand in for it
        inc = roi.get("increase_return") or {}
        by_geo = inc.get("by_geo") or {}
        weights = {g: float(spend[ds.geos.index(g), before].sum()) for g in treated}
        base = inc.get("base_weekly") or {}
        period_days = (ds.dates[1] - ds.dates[0]).days if len(ds.dates) > 1 else 1
        per_week = 7 / (max(len(before), 1) * max(period_days, 1))
        # the curve is read at this design's recent spend; a recorded reading taken at
        # another spend (a replay on changed data) is wrong past saturation, so it isn't used
        drifted = [
            g
            for g in treated
            if g in base
            and abs(weights[g] * per_week - base[g]) > BASELINE_TOLERANCE * max(base[g], 1e-9)
        ]
        if (
            inc.get("multiplier") == m
            and by_geo
            and all(g in by_geo and g in base for g in treated)
            and not drifted
        ):
            total = sum(weights.values())
            bound = (
                sum(w * by_geo[g] for g, w in weights.items()) / total
                if total > 0
                else min(by_geo[g] for g in treated)
            )
            source = f"{roi['run_id']} (response curve)"
        else:
            bound, source = 0.0, "conservative"
            curve_note = inc.get("why") or (
                f"spend in {', '.join(drifted)} isn't the spend the response curve was read "
                "at, so it can't price the increase"
                if drifted
                else "the fit's response curve doesn't cover these regions"
            )
    elif roi is not None:
        # removing spend loses at most the average ROI's upper bound on a saturating curve
        bound = float(roi["ci_high"])
        source = str(roi["run_id"])
    else:
        bound, source = (0.0 if scale_up else ASSUMED_ROI_BOUND), "assumed"
    if opt.roi_bound is not None:
        # a given bound may only make the risk larger: the holdout cap trusts this figure,
        # so a caller can't talk it down below the fit's bound or the assumed one
        given = float(opt.roi_bound)
        if (given < bound) if scale_up else (given > bound):
            bound, source = given, "given"
        else:
            warnings.append(
                f"--roi-bound {given:g} would put less revenue at risk than the "
                + ("latest fit's bound" if roi is not None else "assumed bound")
                + f" ({bound:g}), so the risk uses {bound:g}. A given bound can only "
                "raise the risk."
            )
    if source == "conservative":
        flags.append(
            DesignFlag(
                code="risk_conservative",
                message=f"The extra {opt.channel} spend's return can't be read from the fit "
                f"({curve_note}), so revenue at risk counts all of it as lost. The "
                "average ROI isn't used: past saturation the extra spend returns far less.",
            )
        )
    if source == "assumed":
        flags.append(
            DesignFlag(
                code="risk_assumed",
                message=f"No fit gives {opt.channel}'s ROI, so revenue at risk assumes "
                f"{bound:g} revenue per unit of spend"
                + (" comes back" if scale_up else " is lost")
                + ". Fit a model for a measured figure.",
            )
        )
    lost = changed * max(0.0, 1 - bound) if scale_up else changed * max(bound, 0.0)
    if revenue <= 0:
        raise DesignError(
            "E_DESIGN_NO_KPI",
            f"The {opt.duration} days before the test have no {(kpi or {}).get('name', 'KPI')}, "
            "so the revenue the test puts at risk can't be computed.",
        )
    risk_pct = 100.0 * lost / revenue
    unvalued = not is_revenue and not rpk
    if unvalued:
        # spend is money, the KPI isn't: the ratio means nothing, so nothing may launch on it
        flags.append(
            DesignFlag(
                code="risk_unvalued",
                message=f"The KPI ({(kpi or {}).get('name', 'KPI')}) isn't revenue and has no "
                "revenue_per_kpi, so the revenue the test puts at risk can't be known. A "
                "launch is refused until the KPI's value per unit is set in the data "
                "manifest (kpi.revenue_per_kpi).",
            )
        )
    if not unvalued and holdout_cap_pct is not None and risk_pct > holdout_cap_pct:
        flags.append(
            DesignFlag(
                code="over_cap",
                message=f"The test puts {risk_pct:.1f}% of revenue at risk, above the "
                f"workspace's {holdout_cap_pct:g}% cap: a launch would be refused. Try a "
                "smaller --max-share, a shorter test, or a scale-down.",
            )
        )

    # power against the effect the latest fit expects
    expected = power = None
    if roi is not None and rpk:
        expected = float(roi["estimate"]) * changed / rpk
        sigma = cell.mde_abs / (_z(opt.alpha, opt.test_type) + NormalDist().inv_cdf(opt.power))
        if sigma > 0:
            d, z = abs(expected) / sigma, _z(opt.alpha, opt.test_type)
            nd = NormalDist()
            # two-sided: either tail rejects; one-sided tests the expected direction only
            power = nd.cdf(d - z) + (nd.cdf(-d - z) if opt.test_type == "two_sided" else 0.0)
        if power is not None and power < opt.power:
            flags.append(
                DesignFlag(
                    code="underpowered",
                    message=f"The latest fit expects the test to move the KPI by about "
                    f"{abs(expected):,.0f}, below the {cell.mde_abs:,.0f} it can detect "
                    f"(power {power:.0%}). Make it longer, use more regions, or test a "
                    "bigger channel.",
                )
            )
    else:
        flags.append(
            DesignFlag(
                code="power_unknown",
                message="No fit gives the channel's ROI, so the test's power against the "
                "expected effect is unknown; the MDE is the smallest effect it would detect.",
            )
        )
    change_list = changes.launch(exp_id, inputs, m, best.control_geos)
    return TestDesign(
        experiment_id=exp_id,
        inputs=inputs,
        spend_multiplier=m,
        post_period_days=opt.post_period_days,
        kpi=(kpi or {}).get("name", "kpi"),
        design=best,
        designs_found=len(found.designs),
        mde_pct=cell.mde,
        mde_abs=cell.mde_abs,
        expected_effect=expected,
        power=power,
        revenue_at_risk_pct=risk_pct,
        risk=RiskBasis(
            spend_changed=changed,
            roi_bound=bound,
            roi_source=source,
            revenue_over_test=revenue,
            revenue_per_kpi=None if is_revenue else rpk,
        ),
        flags=flags,
        change_list=change_list,
        snapshot_id=ds.snapshot_id or "",
        warnings=[*warnings, *found.warnings],
    )

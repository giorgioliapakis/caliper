"""Geo-experiment extensions for full Haus-style workflows:

1. Post-test cooldown / carryover windows (`readout_with_cooldown`): captures
   delayed conversions (such as 7-day trial-to-paid lags) after the active test
   ends and credits them to the test spend.
2. Multi-cell saturation experiments (`design_multicell`, `summarize_multicell_curve`):
   runs holdout + BAU + scale-up cells simultaneously to map multiple points on
   a channel's diminishing-returns curve in one test window.
3. Halo / spillover readouts (`readout_halo`): evaluates secondary KPIs (such as
   organic signups or branded search) using the exact same treatment/control geo
   assignment to detect positive halo or cannibalization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any, Literal

import pandas as pd

from caliper.contracts.geo import (
    GeoCell,
    GeoDesignRequest,
    GeoDesignSet,
    GeoExperimentType,
    GeoMethod,
    GeoMethodReadout,
    GeoReadout,
    GeoReadoutRequest,
)
from caliper.geo.engines import GeoEngine
from caliper.geo.service import design as _design
from caliper.geo.service import readout as _readout

SpilloverVerdict = Literal["positive_halo", "cannibalization", "no_significant_spillover"]


def _get_effect(method_readout: GeoMethodReadout, metric: str):
    for eff in method_readout.effects:
        if eff.metric == metric:
            return eff
    return None


def _pick_method(
    methods: list[GeoMethodReadout], preferred: GeoMethod | None = None
) -> GeoMethodReadout | None:
    if not methods:
        return None
    if preferred is not None:
        for m in methods:
            if m.method == preferred:
                return m
    for fallback in (GeoMethod.SYNTHDID, GeoMethod.TBR_HAC, GeoMethod.TBR):
        for m in methods:
            if m.method == fallback:
                return m
    return methods[0]


@dataclass(frozen=True)
class CooldownCellBreakdown:
    cell: str
    method: str
    in_test_lift: float
    total_lift: float
    cooldown_lift: float
    carryover_share: float | None
    in_test_iroas: float | None
    total_iroas: float | None
    total_lift_ci_low: float | None
    total_lift_ci_high: float | None


@dataclass(frozen=True)
class CooldownReadoutResult:
    cooldown_days: int
    in_test: GeoReadout
    total: GeoReadout
    breakdowns: list[CooldownCellBreakdown]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cooldown_days": self.cooldown_days,
            "in_test": self.in_test.model_dump(mode="json"),
            "total": self.total.model_dump(mode="json"),
            "breakdowns": [asdict(b) for b in self.breakdowns],
        }


def readout_with_cooldown(
    frame: pd.DataFrame,
    request: GeoReadoutRequest,
    *,
    cooldown_days: int = 0,
    engine: GeoEngine | str = "caliper",
) -> CooldownReadoutResult:
    """Read out a geo experiment over both the active test window and test + cooldown window.

    Delayed conversions landing in `[analysis_end + 1, analysis_end + cooldown_days]`
    are captured in `total` and separated out in `breakdowns`. Carryover-adjusted
    iROAS scales the in-test iROAS by `total_lift / in_test_lift` so delayed lift is
    credited to the spend change that occurred during the active test.
    """
    if cooldown_days < 0:
        raise ValueError(f"cooldown_days must be >= 0, got {cooldown_days}")

    in_test = _readout(frame, request, engine=engine)
    if cooldown_days == 0:
        total = in_test
    else:
        pretest_end = request.pretest_end or (request.analysis_start - timedelta(days=1))
        ext_req = request.model_copy(
            update={
                "analysis_end": request.analysis_end + timedelta(days=cooldown_days),
                "pretest_end": pretest_end,
            }
        )
        total = _readout(frame, ext_req, engine=engine)

    breakdowns: list[CooldownCellBreakdown] = []
    tot_by_cell = {c.cell: c for c in total.cells}
    for cell_in in in_test.cells:
        cell_tot = tot_by_cell.get(cell_in.cell)
        if cell_tot is None:
            continue
        tot_methods = {m.method: m for m in cell_tot.methods}
        for m_in in cell_in.methods:
            m_tot = tot_methods.get(m_in.method)
            if m_tot is None:
                continue
            eff_in = _get_effect(m_in, "lift")
            eff_tot = _get_effect(m_tot, "lift")
            if eff_in is None or eff_tot is None:
                continue
            in_lift = float(eff_in.estimate)
            tot_lift = float(eff_tot.estimate)
            cd_lift = tot_lift - in_lift
            carryover_share = (cd_lift / tot_lift) if abs(tot_lift) > 1e-9 else None

            iroas_in_eff = _get_effect(m_in, "iroas")
            iroas_in = float(iroas_in_eff.estimate) if iroas_in_eff is not None else None
            if iroas_in is not None and abs(in_lift) > 1e-9:
                iroas_tot = iroas_in * (tot_lift / in_lift)
            else:
                iroas_tot_eff = _get_effect(m_tot, "iroas")
                iroas_tot = float(iroas_tot_eff.estimate) if iroas_tot_eff is not None else None

            breakdowns.append(
                CooldownCellBreakdown(
                    cell=cell_in.cell,
                    method=m_in.method.value,
                    in_test_lift=round(in_lift, 4),
                    total_lift=round(tot_lift, 4),
                    cooldown_lift=round(cd_lift, 4),
                    carryover_share=round(carryover_share, 4) if carryover_share is not None else None,
                    in_test_iroas=round(iroas_in, 4) if iroas_in is not None else None,
                    total_iroas=round(iroas_tot, 4) if iroas_tot is not None else None,
                    total_lift_ci_low=eff_tot.ci_low,
                    total_lift_ci_high=eff_tot.ci_high,
                )
            )

    return CooldownReadoutResult(
        cooldown_days=cooldown_days,
        in_test=in_test,
        total=total,
        breakdowns=breakdowns,
    )


@dataclass(frozen=True)
class HaloKpiSummary:
    kpi: str
    cell: str
    method: str
    lift: float
    ci_low: float | None
    ci_high: float | None
    percent_lift: float | None
    verdict: SpilloverVerdict
    summary: str


@dataclass(frozen=True)
class HaloReadoutResult:
    primary_kpi: str
    cooldown_days: int
    summaries: list[HaloKpiSummary]
    readouts: dict[str, GeoReadout]

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_kpi": self.primary_kpi,
            "cooldown_days": self.cooldown_days,
            "summaries": [asdict(s) for s in self.summaries],
            "readouts": {k: v.model_dump(mode="json") for k, v in self.readouts.items()},
        }


def readout_halo(
    frame: pd.DataFrame,
    request: GeoReadoutRequest,
    secondary_kpis: list[str],
    *,
    cooldown_days: int = 0,
    preferred_method: GeoMethod | None = None,
    engine: GeoEngine | str = "caliper",
) -> HaloReadoutResult:
    """Evaluate spillover/halo effects on secondary KPIs using the exact same geo assignment.

    For each column in `secondary_kpis` (e.g. `organic_signups`, `branded_search_clicks`),
    runs the geo readout with the identical treatment/control geos and dates, then
    classifies each cell as `positive_halo`, `cannibalization`, or `no_significant_spillover`.
    """
    if cooldown_days < 0:
        raise ValueError(f"cooldown_days must be >= 0, got {cooldown_days}")
    missing = [k for k in secondary_kpis if k not in frame.columns]
    if missing:
        raise ValueError(f"secondary KPI columns not found in frame: {missing}")

    pretest_end = request.pretest_end or (request.analysis_start - timedelta(days=1))
    analysis_end = request.analysis_end + timedelta(days=cooldown_days)

    summaries: list[HaloKpiSummary] = []
    readouts: dict[str, GeoReadout] = {}

    for sec_kpi in secondary_kpis:
        sec_design_req = request.design.request.model_copy(update={"kpi": sec_kpi})
        sec_design = request.design.model_copy(update={"request": sec_design_req, "data_hash": ""})
        sec_req = request.model_copy(
            update={
                "design": sec_design,
                "analysis_end": analysis_end,
                "pretest_end": pretest_end,
            }
        )
        res = _readout(frame, sec_req, engine=engine)
        readouts[sec_kpi] = res

        for cell in res.cells:
            m = _pick_method(cell.methods, preferred_method)
            if m is None:
                continue
            lift_eff = _get_effect(m, "lift")
            pct_eff = _get_effect(m, "percent_lift")
            if lift_eff is None:
                continue
            lo, hi = lift_eff.ci_low, lift_eff.ci_high
            if lo is not None and lo > 0:
                verdict: SpilloverVerdict = "positive_halo"
                msg = (
                    f"Positive halo on {sec_kpi} in {cell.cell}: "
                    f"+{lift_eff.estimate:,.1f} (CI [{lo:,.1f}, {hi:,.1f}])."
                    if hi is not None
                    else f"Positive halo on {sec_kpi} in {cell.cell}: +{lift_eff.estimate:,.1f}."
                )
            elif hi is not None and hi < 0:
                verdict = "cannibalization"
                msg = (
                    f"Negative spillover/cannibalization on {sec_kpi} in {cell.cell}: "
                    f"{lift_eff.estimate:,.1f} (CI [{lo:,.1f}, {hi:,.1f}])."
                    if lo is not None
                    else f"Negative spillover on {sec_kpi} in {cell.cell}: {lift_eff.estimate:,.1f}."
                )
            else:
                verdict = "no_significant_spillover"
                msg = (
                    f"No significant spillover detected on {sec_kpi} in {cell.cell} "
                    f"(estimate {lift_eff.estimate:,.1f}; interval crosses zero)."
                )
            summaries.append(
                HaloKpiSummary(
                    kpi=sec_kpi,
                    cell=cell.cell,
                    method=m.method.value,
                    lift=round(float(lift_eff.estimate), 4),
                    ci_low=lo,
                    ci_high=hi,
                    percent_lift=round(float(pct_eff.estimate), 4) if pct_eff is not None else None,
                    verdict=verdict,
                    summary=msg,
                )
            )

    return HaloReadoutResult(
        primary_kpi=request.design.request.kpi,
        cooldown_days=cooldown_days,
        summaries=summaries,
        readouts=readouts,
    )


def design_multicell(
    frame: pd.DataFrame,
    *,
    channel_id: str,
    kpi: str = "conversions",
    cells: list[tuple[str, float]] | None = None,
    experiment_duration_days: int = 28,
    max_conversions_percent: float = 0.4,
    alpha: float = 0.1,
    power: float = 0.8,
    n_candidates: int = 20_000,
    seed: int = 42,
    engine: GeoEngine | str = "caliper",
) -> GeoDesignSet:
    """Design a multi-cell geo experiment (default: Holdout -100% + Scale-Up +50% vs BAU).

    Maps multiple points on a channel's response curve in a single experiment window.
    `cells` is a list of `(experiment_type, budget_pct)` pairs, e.g.
    `[("go_dark", -1.0), ("heavy_up", 0.5)]`.
    """
    spec_cells = cells or [("go_dark", -1.0), ("heavy_up", 0.5)]
    if len(spec_cells) < 2:
        raise ValueError("design_multicell requires at least 2 cells (e.g. go_dark + heavy_up)")

    geo_cells = [
        GeoCell(
            experiment_type=GeoExperimentType(exp_type),
            channel_ids=[channel_id],
            budget_pct=float(pct),
        )
        for exp_type, pct in spec_cells
    ]
    req = GeoDesignRequest(
        kpi=kpi,
        cells=geo_cells,
        experiment_duration_days=experiment_duration_days,
        max_conversions_percent=max_conversions_percent,
        alpha=alpha,
        power=power,
        n_candidates=n_candidates,
        seed=seed,
    )
    return _design(frame, req, engine=engine)


@dataclass(frozen=True)
class MultiCellPoint:
    cell: str
    experiment_type: str
    method: str
    lift: float
    percent_lift: float | None
    iroas: float | None
    iroas_ci_low: float | None
    iroas_ci_high: float | None


@dataclass(frozen=True)
class MultiCellCurveSummary:
    points: list[MultiCellPoint]
    saturation_ratio: float | None
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": [asdict(p) for p in self.points],
            "saturation_ratio": self.saturation_ratio,
            "interpretation": self.interpretation,
        }


def summarize_multicell_curve(
    readout: GeoReadout,
    *,
    preferred_method: GeoMethod | None = None,
) -> MultiCellCurveSummary:
    """Summarize diminishing returns across cells of a multi-cell geo readout.

    When both a `go_dark` (holdout) cell and a `heavy_up` (scale-up) cell report
    positive iROAS, `saturation_ratio = iroas_heavy_up / iroas_go_dark` measures how
    much marginal return drops when scaling above current spend.
    """
    points: list[MultiCellPoint] = []
    go_dark_iroas: float | None = None
    heavy_up_iroas: float | None = None

    for cell in readout.cells:
        m = _pick_method(cell.methods, preferred_method)
        if m is None:
            continue
        lift_eff = _get_effect(m, "lift")
        if lift_eff is None:
            continue
        pct_eff = _get_effect(m, "percent_lift")
        iroas_eff = _get_effect(m, "iroas")
        iroas_val = float(iroas_eff.estimate) if iroas_eff is not None else None

        points.append(
            MultiCellPoint(
                cell=cell.cell,
                experiment_type=cell.experiment_type.value,
                method=m.method.value,
                lift=round(float(lift_eff.estimate), 4),
                percent_lift=round(float(pct_eff.estimate), 4) if pct_eff is not None else None,
                iroas=round(iroas_val, 4) if iroas_val is not None else None,
                iroas_ci_low=iroas_eff.ci_low if iroas_eff is not None else None,
                iroas_ci_high=iroas_eff.ci_high if iroas_eff is not None else None,
            )
        )
        if cell.experiment_type == GeoExperimentType.GO_DARK and iroas_val is not None:
            go_dark_iroas = iroas_val
        elif cell.experiment_type == GeoExperimentType.HEAVY_UP and iroas_val is not None:
            heavy_up_iroas = iroas_val

    sat_ratio: float | None = None
    if go_dark_iroas is not None and heavy_up_iroas is not None and go_dark_iroas > 1e-6:
        sat_ratio = round(heavy_up_iroas / go_dark_iroas, 4)
        if sat_ratio < 0.5:
            interp = (
                f"Strong diminishing returns: scale-up iROAS ({heavy_up_iroas:.2f}) is "
                f"{sat_ratio:.2f}x of holdout iROAS ({go_dark_iroas:.2f}). Channel is near saturation."
            )
        elif sat_ratio < 0.85:
            interp = (
                f"Moderate diminishing returns: scale-up iROAS ({heavy_up_iroas:.2f}) is "
                f"{sat_ratio:.2f}x of holdout iROAS ({go_dark_iroas:.2f})."
            )
        else:
            interp = (
                f"Headroom to scale: scale-up iROAS ({heavy_up_iroas:.2f}) is "
                f"{sat_ratio:.2f}x of holdout iROAS ({go_dark_iroas:.2f}), showing minimal saturation."
            )
    else:
        interp = (
            f"Summarized {len(points)} cell(s). Include both a go_dark and heavy_up cell "
            "with spend data to estimate the diminishing-returns saturation ratio."
        )

    return MultiCellCurveSummary(
        points=points,
        saturation_ratio=sat_ratio,
        interpretation=interp,
    )


@dataclass(frozen=True)
class PulsedGeoWave:
    wave: int
    start_date: str
    end_date: str
    cooldown_end_date: str
    treatment_geos: list[str]
    control_geos: list[str]
    mde: float
    r2: float
    budget_pct: float


@dataclass(frozen=True)
class PulsedGeoSchedule:
    channel_id: str
    experiment_type: str
    pulse_days: int
    cooldown_days: int
    waves: list[PulsedGeoWave]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_id": self.channel_id,
            "experiment_type": self.experiment_type,
            "pulse_days": self.pulse_days,
            "cooldown_days": self.cooldown_days,
            "waves": [asdict(w) for w in self.waves],
            "warnings": self.warnings,
        }


def design_pulsed_geo(
    frame: pd.DataFrame,
    *,
    channel_id: str,
    start_date: Any,
    kpi: str = "conversions",
    experiment_type: str = "heavy_up",
    budget_pct: float = 0.35,
    n_waves: int = 3,
    pulse_days: int = 21,
    cooldown_days: int = 14,
    max_conversions_percent: float = 0.2,
    n_candidates: int = 10_000,
    seed: int = 42,
    engine: GeoEngine | str = "caliper",
) -> PulsedGeoSchedule:
    """Design a rotating pulsed geo-experiment schedule across disjoint geo waves.

    Enforces minimum pulse duration (>= 14 days for ad-platform learning stability)
    and mandatory cooldown gaps (>= 14 days to avoid carryover contamination), and
    excludes previously pulsed geos from subsequent waves so no region is toggled
    back and forth.
    """
    from datetime import date as _date

    if pulse_days < 14:
        raise ValueError(
            f"pulse_days={pulse_days} is too short for ad-platform learning phase (minimum 14 days)"
        )
    if cooldown_days < 14:
        raise ValueError(
            f"cooldown_days={cooldown_days} is too short to prevent carryover contamination (minimum 14 days)"
        )
    if n_waves < 2:
        raise ValueError("n_waves must be >= 2 for a rotating pulsed schedule")

    cur_start = _date.fromisoformat(str(start_date)) if not isinstance(start_date, _date) else start_date
    warnings: list[str] = []
    if abs(budget_pct) < 0.20:
        warnings.append(
            f"Pulse size {budget_pct:+.0%} is small; under high organic/PLG noise, pulses "
            "smaller than +/-20% typically have low power unless pooled over many waves."
        )

    used_treated: set[str] = set()
    waves: list[PulsedGeoWave] = []
    exp_enum = GeoExperimentType(experiment_type)

    for w in range(1, n_waves + 1):
        req = GeoDesignRequest(
            kpi=kpi,
            cells=[
                GeoCell(
                    experiment_type=exp_enum,
                    channel_ids=[channel_id],
                    budget_pct=float(budget_pct),
                )
            ],
            experiment_duration_days=pulse_days,
            max_conversions_percent=max_conversions_percent,
            excluded_geos=sorted(used_treated),
            n_candidates=n_candidates,
            n_ranked_candidates=40,
            design_output_count=1,
            seed=seed + w,
        )
        ds = _design(frame, req, engine=engine)
        if not ds.designs:
            warnings.append(f"Could not find a valid disjoint design for wave {w}; stopped early.")
            break
        d0 = ds.designs[0]
        c0 = d0.cells[0]
        wave_end = cur_start + timedelta(days=pulse_days - 1)
        cd_end = wave_end + timedelta(days=cooldown_days)
        waves.append(
            PulsedGeoWave(
                wave=w,
                start_date=cur_start.isoformat(),
                end_date=wave_end.isoformat(),
                cooldown_end_date=cd_end.isoformat(),
                treatment_geos=list(c0.treatment_geos),
                control_geos=list(d0.control_geos),
                mde=round(float(c0.mde), 4),
                r2=round(float(c0.r2), 4),
                budget_pct=float(budget_pct),
            )
        )
        used_treated.update(c0.treatment_geos)
        cur_start = cd_end + timedelta(days=1)

    return PulsedGeoSchedule(
        channel_id=channel_id,
        experiment_type=experiment_type,
        pulse_days=pulse_days,
        cooldown_days=cooldown_days,
        waves=waves,
        warnings=warnings,
    )

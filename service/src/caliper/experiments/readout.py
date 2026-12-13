"""`caliper readout`: a finished test measured on a loaded snapshot (D404).

Every method already built runs on the design's regions: the ratio readout, TBR,
classic TBR and trimmed match (`caliper.geo.readout`). The answer is the first of
ratio, TBR, classic TBR, trimmed match that has an interval, the order the lab
chose on dev worlds (D277); the others are shown beside it with the methods'
agreement. The interval is the method's own (placebo-calibrated for ratio, D276);
D98's under-coverage note for TBR stays on it.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from caliper.contracts.experiment import TestDesign, TestReadout
from caliper.contracts.geo import GeoMethod, GeoReadoutRequest
from caliper.engines import MMMDataset
from caliper.experiments.design import DesignError
from caliper.experiments.frame import snapshot_frame, window

METHODS = [GeoMethod.RATIO, GeoMethod.TBR, GeoMethod.CLASSIC_TBR, GeoMethod.TRIMMED_MATCH]


def analysis_window(
    ds: MMMDataset,
    td: TestDesign,
    include_post: bool = True,
    treatment_end: date | None = None,
) -> tuple[date, date]:
    """The days the readout reads: the test, plus the post-period when the data has it.
    `treatment_end` is the last day treated when the test was stopped early."""
    start, end = td.inputs.start_date, treatment_end or td.inputs.end_date
    if end < start:
        raise DesignError(
            "E_READOUT_NO_TREATMENT",
            f"The test was stopped before its first day ({start}), so nothing was treated.",
        )
    last = ds.dates[-1] if ds.dates else None
    if last is None or last < end:
        raise DesignError(
            "E_READOUT_TOO_EARLY",
            f"The data runs to {last}; the test runs to {end}.",
            hint="Load data that covers the test (and its post-period) first: "
            "`caliper data load`, then read out again.",
        )
    if include_post and td.post_period_days:
        end = min(last, end + timedelta(days=td.post_period_days))
    return start, end


def _effect(method_readout: Any, metric: str):
    return next((e for e in method_readout.effects if e.metric == metric), None)


def compute_readout(
    ds: MMMDataset,
    td: TestDesign,
    analysis_start: date,
    analysis_end: date,
    *,
    kpi: dict[str, Any] | None,
    treatment_end: date | None = None,
) -> TestReadout:
    """Pure: the same snapshot, design and window give the same readout. A test stopped
    early is read, and calibrates, as treated to `treatment_end`."""
    from caliper.geo import readout as geo_readout

    frame, gaps = snapshot_frame(ds)
    data = window(frame, end=analysis_end)
    req = GeoReadoutRequest(
        design=td.design,
        analysis_start=analysis_start,
        analysis_end=analysis_end,
        excluded_dates=[d for d in gaps if d <= analysis_end],
        methods=METHODS,
    )
    try:
        out = geo_readout(data, req)
    except ValueError as exc:
        raise DesignError("E_READOUT_DATA", str(exc)) from None
    cell = out.cells[0]
    one_sided = td.design.request.test_type.value == "one_sided"
    by = {m.method: m for m in cell.methods}
    primary = None
    for name in METHODS:
        m = by.get(name)
        if m is None or not m.covers_all_treatment_geos:
            continue
        e = _effect(m, "lift")
        if e is not None and e.ci_low is not None and (one_sided or e.ci_high is not None):
            primary = m
            break
    is_revenue = bool((kpi or {}).get("is_revenue", True))
    rpk = 1.0 if is_revenue else ((kpi or {}).get("revenue_per_kpi") or ds.revenue_per_kpi)
    warnings = list(out.warnings)
    treated_to = treatment_end or td.inputs.end_date
    if treated_to < td.inputs.end_date:
        warnings.append(
            f"The test was stopped early: it was treated {td.inputs.start_date} to "
            f"{treated_to}, not to {td.inputs.end_date}, so it has less power than designed."
        )
    if analysis_end < treated_to + timedelta(days=td.post_period_days):
        warnings.append(
            f"The data ends on {analysis_end}, before the post-period does "
            f"({treated_to + timedelta(days=td.post_period_days)}): carryover after "
            "that isn't counted. Read out again when the data covers it."
        )
    lift = iroas = roi = None
    lift_ci = iroas_ci = roi_ci = None
    level = 1 - td.design.request.alpha
    row = None
    if primary is None:
        conclusion = (
            "No method could give this test an interval, so it can't be read out yet. "
            + " ".join(warnings)
        )
    else:
        le, ie = _effect(primary, "lift"), _effect(primary, "iroas")
        level = le.ci_level
        lift, lift_ci = le.estimate, (le.ci_low, le.ci_high)
        if ie is not None:
            iroas, iroas_ci = ie.estimate, (ie.ci_low, ie.ci_high)
            if rpk:
                roi = iroas * rpk
                roi_ci = tuple(None if v is None else v * rpk for v in iroas_ci)  # type: ignore[assignment]
        # the geo methods negate go-dark effects (holdout, scale-down), so the lift is
        # what the spend the test changed was worth: positive means the ads worked
        n = len(td.inputs.treatment_geos)
        if td.inputs.treatment_type == "geo_holdout":
            what = f"{td.inputs.channel}'s ads in the {n} test regions brought"
            how = "measured by switching them off"
        elif td.spend_multiplier < 1:
            what = f"The {td.inputs.channel} spend cut in the {n} test regions was bringing"
            how = "measured by cutting it"
        else:
            what = f"The extra {td.inputs.channel} spend in the {n} test regions brought"
            how = "measured by adding it"
        span = f"{analysis_start} to {analysis_end}"
        lo, hi = lift_ci
        interval = f"{lo:,.0f} to {hi:,.0f}" if hi is not None else f"at least {lo:,.0f}"
        sure = "a real effect" if lo > 0 or (hi is not None and hi < 0) else "not a sure effect"
        conclusion = (
            f"{what} {lift:,.0f} {td.kpi} over {span}, {how} ({level:.0%} interval "
            f"{interval}, {sure}), by the {primary.method.value} readout."
        )
        if roi is not None and roi_ci is not None:
            rlo, rhi = roi_ci
            conclusion += (
                f" That is {roi:.2f} revenue per unit of spend ("
                + (f"{rlo:.2f} to {rhi:.2f}" if rhi is not None and rlo is not None else "open")
                + ")."
            )
        if cell.agreement is not None:
            conclusion += " " + cell.agreement.summary
        holdout = td.inputs.treatment_type == "geo_holdout"
        if not holdout:
            # calibration's ROI is what removing all the channel's spend over these dates
            # loses; a scale test measures a partial change, which saturation makes differ
            warnings.append(
                "A scale test's ROI is the return on the spend it changed, not on all of the "
                "channel's spend, so it doesn't calibrate the model (only holdouts do, for now)."
            )
        if (
            holdout
            and roi is not None
            and roi_ci is not None
            and None not in roi_ci
            and roi_ci[1] > roi_ci[0]
        ):
            row = {
                "experiment_id": td.experiment_id,
                "channel_id": td.inputs.channel,
                "kind": "geo_holdout",
                "start_date": td.inputs.start_date.isoformat(),
                "end_date": treated_to.isoformat(),
                "geo_ids": ";".join(td.inputs.treatment_geos),
                "kpi_name": td.kpi,
                "estimate": roi,
                "ci_low": roi_ci[0],
                "ci_high": roi_ci[1],
                "ci_level": level,
                "unit": "roi",
                "notes": f"Caliper geo readout ({primary.method.value})",
            }
    return TestReadout(
        experiment_id=td.experiment_id,
        channel=td.inputs.channel,
        analysis_start=analysis_start,
        analysis_end=analysis_end,
        primary_method=None if primary is None else primary.method,
        lift=lift,
        lift_ci=lift_ci,
        iroas=iroas,
        iroas_ci=iroas_ci,
        roi=roi,
        roi_ci=roi_ci,
        ci_level=level,
        conclusion=conclusion,
        experiment_row=row,
        readout=out,
        snapshot_id=ds.snapshot_id or "",
        warnings=warnings,
    )

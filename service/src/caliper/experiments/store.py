"""Recording designs and readouts as runs, and the experiment registry (D400, D405).

A design is a `design` run, a readout a `readout` run; both are pure functions of
their manifest (snapshot, options, the fit ROI and KPI definition they read), so
`caliper replay` recomputes them and compares hashes. The experiment itself lives in
`app.experiments` with its regions in `app.experiment_geos`, its results in
`app.experiment_results` and its monitoring in `app.test_monitoring_daily`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from caliper import audit
from caliper.contracts import Actor, Diagnostics, EngineInfo, Estimate, RunKind, RunResult, RunStatus
from caliper.contracts.experiment import (
    DesignSummary,
    ExperimentStatus,
    ExperimentSummary,
    ExperimentView,
    Finding,
    MethodLift,
    MonitorDay,
    ReadoutSummary,
    TestDesign,
    TestReadout,
)
from caliper.db.models import (
    Calibration,
    Experiment,
    ExperimentGeo,
    ExperimentResult,
    Run,
    RunOutput,
)
from caliper.experiments.design import DesignError, DesignOptions, compute_design
from caliper.experiments.readout import analysis_window, compute_readout
from caliper.manifest import build_manifest
from caliper.runs import register
from caliper.runs.store import save_result

DESIGN_ENGINE = EngineInfo(name="geo_design", version="1", implementation="rust")
READOUT_ENGINE = EngineInfo(name="geo_readout", version="1", implementation="rust")


def output_hash(output: Any) -> str:
    return hashlib.sha256(json.dumps(output, sort_keys=True, default=str).encode()).hexdigest()


def _design_hash(td: TestDesign) -> str:
    return output_hash(td.model_dump(mode="json"))


def _readout_hash(tr: TestReadout) -> str:
    return output_hash(tr.model_dump(mode="json"))


# --- what a run reads ------------------------------------------------------------------


def latest_roi(session: Session, workspace_id: str, channel: str) -> dict[str, Any] | None:
    """The channel's ROI in the workspace's latest fit, or None."""
    from caliper.queries import latest_fit

    fit = latest_fit(session, workspace_id)
    if fit is None:
        return None
    o = session.scalar(
        select(RunOutput).where(
            RunOutput.run_id == fit.id, RunOutput.metric == "roi", RunOutput.channel == channel
        )
    )
    if o is None:
        return None
    return {"run_id": fit.id, "estimate": o.estimate, "ci_low": o.ci_low, "ci_high": o.ci_high}


#: Weeks after a scale-up the extra spend's carryover is still counted.
TAIL_WEEKS = 8


def increase_return(
    session: Session, roi: dict[str, Any], opt: DesignOptions, base_weekly: dict[str, float]
) -> dict[str, Any]:
    """What a scale-up's extra spend brings back, from the fit's response curves (the
    VOI engine's, D351): per region, the revenue the increase adds during the test and
    after it (carryover), per unit of extra spend, at the 5th percentile of the draws.
    On a saturating curve this is far below the channel's average ROI. `{"why": ...}`
    when the fit has no curves to read, or isn't weekly; the design then counts the extra
    spend as lost. The curve is read at `base_weekly`, each region's recent weekly spend in
    the design's snapshot (the spend the increase multiplies), not the fit's average (D409);
    regions missing from it keep the fit's average."""
    import math
    from datetime import timedelta

    import numpy as np

    try:
        from caliper.voi.model import ResponseModel, default_plan, draws_from_fit
        from caliper.voi.service import load_fit

        loaded = load_fit(session, roi["run_id"], write_cache=False)
        d = draws_from_fit(loaded.spec, loaded.weekly, loaded.draws, {"run_id": roi["run_id"]})
    except Exception as exc:  # noqa: BLE001 (any fit without curves falls back)
        return {"why": f"the fit's response curves can't be read ({exc})"[:300]}
    dates = list(getattr(loaded.weekly, "dates", []))
    if len(dates) < 2 or (dates[1] - dates[0]).days != 7:
        # the curve is read in weeks; a fit on another grain would be misread
        return {"why": "the fit isn't weekly, so its response curve can't price the increase"}
    if opt.channel not in d.channels:
        return {"why": f"the fit has no {opt.channel} curve"}
    j = d.channels.index(opt.channel)
    first_future = d.week_start + timedelta(weeks=d.n_weeks)
    w0 = max(0, (opt.start_date - first_future).days // 7)
    weeks = max(1, math.ceil(opt.duration / 7))
    plan = default_plan(d, w0 + weeks + TAIL_WEEKS)
    for g, geo in enumerate(d.geos):
        if geo in base_weekly:
            plan[g, j, :] = base_weekly[geo]
    model = ResponseModel.build(d, plan)
    a, b = model.future(w0), model.future(w0 + weeks)
    g_n, t_n = len(d.geos), model.n_weeks
    zeros = np.zeros((g_n, t_n))
    m = float(opt.multiplier)
    out: dict[str, float] = {}
    base: dict[str, float] = {}
    for g, geo in enumerate(d.geos):
        base[geo] = float(model.spend[g, j, a])
        extra = float(model.spend[g, j, a:b].sum()) * (m - 1)
        if extra <= 0:
            continue
        mult = np.ones((g_n, t_n))
        mult[g, a:b] = m
        _, tot = model.curves.signal([(j, mult)], zeros)
        out[geo] = float(np.quantile(np.asarray(tot) / extra, 0.05))
    return {"run_id": roi["run_id"], "by_geo": out, "base_weekly": base, "multiplier": m}


def kpi_of(session: Session, snapshot_id: str, workspace_id: str) -> dict[str, Any] | None:
    from caliper.screen.service import kpi_for

    return kpi_for(session, snapshot_id, workspace_id)


def _snapshot(session: Session, snapshot_id: str):  # noqa: ANN202
    from caliper.datasets import load_snapshot

    return load_snapshot(session, snapshot_id)


# --- design ---------------------------------------------------------------------------


def design_params(
    opt: DesignOptions, kpi: dict | None, roi: dict | None, cap: float | None
) -> dict[str, Any]:
    return {
        "options": opt.as_params(),
        "kpi": kpi,
        "roi": roi,
        "holdout_cap_pct": cap,
    }


def compute_from_params(session: Session, snapshot_id: str, params: dict) -> TestDesign:
    return compute_design(
        _snapshot(session, snapshot_id),
        DesignOptions.from_params(params["options"]),
        kpi=params.get("kpi"),
        roi=params.get("roi"),
        holdout_cap_pct=params.get("holdout_cap_pct"),
    )


def preview_design(
    session: Session, workspace_id: str, snapshot_id: str, opt: DesignOptions
) -> tuple[TestDesign, dict]:
    """A design without recording anything (dry runs and the read-only MCP tool)."""
    from dataclasses import replace

    from caliper.experiments.design import experiment_id_for
    from caliper.workspaces import AccessError, safety_policy

    if opt.experiment_id is None:  # ids are global: the workspace is part of it
        opt = replace(opt, experiment_id=experiment_id_for(opt, workspace_id))

    try:
        cap = safety_policy(session, workspace_id).max_holdout_revenue_pct
    except AccessError:  # no policy yet: no cap to flag against (launching is blocked anyway)
        cap = None
    roi = latest_roi(session, workspace_id, opt.channel)
    if roi is not None and opt.treatment_type == "geo_scale_up":
        # the extra spend's return, not the average ROI (recorded: replay reads it)
        from caliper.experiments.design import recent_weekly_spend

        base = recent_weekly_spend(_snapshot(session, snapshot_id), opt)
        roi = {**roi, "increase_return": increase_return(session, roi, opt, base)}
    params = design_params(opt, kpi_of(session, snapshot_id, workspace_id), roi, cap)
    return compute_from_params(session, snapshot_id, params), params


def record_design(
    session: Session,
    workspace_id: str,
    actor: Actor,
    snapshot_id: str,
    opt: DesignOptions,
    reason: str | None = None,
) -> tuple[str, TestDesign]:
    """Design, record the run (with `DesignInputs.as_params()`, D101) and register the
    experiment. Re-designing an experiment that hasn't launched replaces its design."""
    from caliper.db.models import Workspace

    # the same lock a launch's apply takes, so a redesign can't race an approved launch
    session.get(Workspace, workspace_id, with_for_update=True)
    td, params = preview_design(session, workspace_id, snapshot_id, opt)
    existing = session.get(Experiment, td.experiment_id, with_for_update=True)
    if existing is not None and (
        existing.workspace_id != workspace_id or existing.status != ExperimentStatus.DESIGNED
    ):
        raise DesignError(
            "E_EXPERIMENT_EXISTS",
            f"Experiment {td.experiment_id} is {existing.status}; it can't be redesigned.",
            hint="Design a test with other dates, or pass --experiment-id.",
        )
    manifest = build_manifest(
        RunKind.DESIGN,
        DESIGN_ENGINE,
        actor,
        params={
            **params,
            "experiment_id": td.experiment_id,
            # what was designed, hashed: the holdout cap trusts only a matching test (D101)
            **td.inputs.as_params(),
        },
        seeds={"design": opt.seed},
        data_snapshot_id=snapshot_id,
        reason=reason or f"geo test design for {opt.channel}",
    )
    # the holdout cap reads this output; an unvalued KPI records none, so nothing launches
    unvalued = any(f.code == "risk_unvalued" for f in td.flags)
    estimates = [
        Estimate(
            channel=opt.channel,
            metric="mde_pct",
            estimate=td.mde_pct,
            ci_low=td.mde_pct,
            ci_high=td.mde_pct,
        ),
    ]
    if not unvalued:
        estimates.append(
            Estimate(
                channel=opt.channel,
                metric="revenue_at_risk_pct",
                estimate=td.revenue_at_risk_pct,
                ci_low=td.revenue_at_risk_pct,
                ci_high=td.revenue_at_risk_pct,
            )
        )
    if td.power is not None:
        estimates.append(
            Estimate(
                channel=opt.channel,
                metric="power",
                estimate=td.power,
                ci_low=td.power,
                ci_high=td.power,
            )
        )
    done = manifest.model_copy(
        update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    save_result(
        session,
        RunResult(
            manifest=done,
            diagnostics=Diagnostics(converged=True),
            estimates=estimates,
            result_hash=_design_hash(td),
        ),
        workspace_id=workspace_id,
    )
    _register(session, workspace_id, td, manifest.run_id)
    audit.record(
        session,
        actor,
        "experiment.design",
        target=td.experiment_id,
        reason=manifest.reason,
        run_ids=[manifest.run_id],
        payload={"inputs": td.inputs.model_dump(mode="json"), "flags": [f.code for f in td.flags]},
        workspace_id=workspace_id,
    )
    session.flush()
    return manifest.run_id, td


def _register(session: Session, workspace_id: str, td: TestDesign, run_id: str) -> None:
    row = session.get(Experiment, td.experiment_id)
    body = {"test_design": td.model_dump(mode="json")}
    if row is None:
        row = Experiment(
            id=td.experiment_id,
            workspace_id=workspace_id,
            name=f"{td.inputs.channel} {td.inputs.treatment_type.replace('_', ' ')} "
            f"from {td.inputs.start_date}",
            type=td.inputs.treatment_type,
            channel=td.inputs.channel,
            status=ExperimentStatus.DESIGNED.value,
            created_at=datetime.now(UTC),
        )
        session.add(row)
    row.design = body
    row.design_run_id = run_id
    row.pre_start = td.design.data_start
    row.start_date = td.inputs.start_date
    row.end_date = td.inputs.end_date
    row.cooldown_end = td.inputs.end_date + timedelta(days=td.post_period_days)
    session.flush()
    session.execute(delete(ExperimentGeo).where(ExperimentGeo.experiment_id == row.id))
    for arm, geos in (
        ("treatment", td.inputs.treatment_geos),
        ("control", td.design.control_geos),
        ("excluded", td.design.excluded_geos),
    ):
        for g in geos:
            session.add(ExperimentGeo(experiment_id=row.id, geo_id=g, arm=arm))


def test_design_of(row: Experiment) -> TestDesign:
    return TestDesign.model_validate((row.design or {})["test_design"])


def get_experiment(session: Session, workspace_id: str, experiment_id: str) -> Experiment:
    row = session.get(Experiment, experiment_id)
    if row is None or row.workspace_id != workspace_id:
        raise DesignError(
            "E_EXPERIMENT_NOT_FOUND",
            f"No experiment {experiment_id} in workspace {workspace_id}.",
            hint="`caliper experiments list -w <workspace>` lists them.",
        )
    return row


def update_design(row: Experiment, **changes: Any) -> None:
    """Merge keys into the experiment's JSON (a new dict, so the change is saved)."""
    row.design = {**(row.design or {}), **changes}


# --- readout --------------------------------------------------------------------------


def _design_kpi(session: Session, row: Experiment) -> dict | None:
    run = session.get(Run, row.design_run_id) if row.design_run_id else None
    return ((run.manifest or {}).get("params") or {}).get("kpi") if run else None


def _kpi_key(kpi: dict | None) -> tuple:
    k = kpi or {}
    return (k.get("name"), bool(k.get("is_revenue", True)))


def _kpi_label(kpi: dict | None) -> str:
    name, money = _kpi_key(kpi)
    return f"{name or 'an unnamed KPI'} ({'revenue' if money else 'a count'})"


# ended or stopped (the reversal issued), or already read out and read again
READABLE = {
    ExperimentStatus.ENDED.value,
    ExperimentStatus.STOPPED.value,
    ExperimentStatus.READ_OUT.value,
    ExperimentStatus.CALIBRATED.value,
}


def readout_from_params(session: Session, snapshot_id: str, params: dict) -> TestReadout:
    from datetime import date

    return compute_readout(
        _snapshot(session, snapshot_id),
        TestDesign.model_validate(params["test_design"]),
        date.fromisoformat(params["analysis_start"]),
        date.fromisoformat(params["analysis_end"]),
        kpi=params.get("kpi"),
        treatment_end=(
            date.fromisoformat(params["treatment_end"]) if params.get("treatment_end") else None
        ),
    )


def preview_readout(
    session: Session,
    workspace_id: str,
    experiment_id: str,
    snapshot_id: str,
    include_post: bool = True,
) -> tuple[TestReadout, dict]:
    from datetime import date

    row = get_experiment(session, workspace_id, experiment_id)
    if row.status not in READABLE:
        raise DesignError(
            "E_EXPERIMENT_STATE",
            f"Experiment {experiment_id} is {row.status}: a test is read out once it has "
            "ended (or been stopped) and its reversal is issued.",
            hint=f"`caliper experiments end {experiment_id}` on or after its last day.",
        )
    td = test_design_of(row)
    ended_on = (row.design or {}).get("ended_on")
    # the last day treated: the day before the reversal took effect (a stop moves it)
    treatment_end = (
        min(td.inputs.end_date, date.fromisoformat(ended_on) - timedelta(days=1))
        if ended_on
        else td.inputs.end_date
    )
    kpi = kpi_of(session, snapshot_id, workspace_id)
    designed = _design_kpi(session, row)
    if designed is not None and _kpi_key(kpi) != _kpi_key(designed):
        raise DesignError(
            "E_READOUT_KPI_MISMATCH",
            f"Experiment {experiment_id} was designed on {_kpi_label(designed)}; snapshot "
            f"{snapshot_id} measures {_kpi_label(kpi)}.",
            hint="Read the test out on data with the KPI it was designed on.",
        )
    ds = _snapshot(session, snapshot_id)
    start, end = analysis_window(ds, td, include_post, treatment_end)
    params = {
        "experiment_id": experiment_id,
        "design_run_id": row.design_run_id,
        "test_design": td.model_dump(mode="json"),
        "analysis_start": start.isoformat(),
        "analysis_end": end.isoformat(),
        "treatment_end": treatment_end.isoformat(),
        "kpi": kpi,
    }
    tr = compute_readout(ds, td, start, end, kpi=params["kpi"], treatment_end=treatment_end)
    return tr, params


def record_readout(
    session: Session,
    workspace_id: str,
    actor: Actor,
    experiment_id: str,
    snapshot_id: str,
    include_post: bool = True,
) -> tuple[str, TestReadout]:
    tr, params = preview_readout(session, workspace_id, experiment_id, snapshot_id, include_post)
    row = get_experiment(session, workspace_id, experiment_id)
    manifest = build_manifest(
        RunKind.READOUT,
        READOUT_ENGINE,
        actor,
        params=params,
        data_snapshot_id=snapshot_id,
        parent_run_id=row.design_run_id,
        reason=f"readout of {experiment_id}",
    )
    estimates: list[Estimate] = []
    level = tr.ci_level

    def add(metric: str, est: float | None, ci: tuple | None) -> None:
        # an open (one-sided) bound isn't a number to store; the readout JSON keeps it
        if est is None or ci is None or None in ci:
            return
        lo, hi = ci
        estimates.append(
            Estimate(
                channel=tr.channel,
                metric=metric,
                estimate=est,
                ci_low=lo,
                ci_high=hi,
                ci_level=level,
            )
        )

    add("lift", tr.lift, tr.lift_ci)
    add("iroas", tr.iroas, tr.iroas_ci)
    add("roi", tr.roi, tr.roi_ci)
    done = manifest.model_copy(
        update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    save_result(
        session,
        RunResult(
            manifest=done,
            diagnostics=Diagnostics(converged=True),
            estimates=estimates,
            result_hash=_readout_hash(tr),
        ),
        workspace_id=workspace_id,
    )
    session.execute(delete(ExperimentResult).where(ExperimentResult.experiment_id == experiment_id))
    for m in tr.readout.cells[0].methods:
        for e in m.effects:
            if e.ci_low is None or e.ci_high is None:
                continue
            session.add(
                ExperimentResult(
                    experiment_id=experiment_id,
                    run_id=manifest.run_id,
                    method=m.method.value,
                    metric=e.metric,
                    estimate=e.estimate,
                    ci_low=e.ci_low,
                    ci_high=e.ci_high,
                    ci_level=e.ci_level,
                )
            )
    if row.status in (ExperimentStatus.ENDED, ExperimentStatus.STOPPED):
        row.status = ExperimentStatus.READ_OUT.value
    if (row.design or {}).get("calibrated_by"):
        # the model was calibrated on the previous readout, not this one: until a fit
        # uses this one, the test isn't calibrated and the old calibration is retired
        row.status = ExperimentStatus.READ_OUT.value
        update_design(row, calibrated_by=None, calibrated_readout_run_id=None)
        for c in session.scalars(
            select(Calibration).where(
                Calibration.source_experiment_id == experiment_id, Calibration.active.is_(True)
            )
        ):
            c.active = False
    update_design(row, readout_run_id=manifest.run_id, readout=tr.model_dump(mode="json"))
    audit.record(
        session,
        actor,
        "experiment.readout",
        target=experiment_id,
        reason=tr.conclusion[:500],
        run_ids=[manifest.run_id],
        workspace_id=workspace_id,
    )
    session.flush()
    return manifest.run_id, tr


def readout_rows(session: Session, workspace_id: str, run_ids: list[str]) -> list[dict]:
    """The calibration rows (`experiments` table rows, unit roi) of readout runs in this
    workspace; a run that isn't one is an error, never silently dropped."""
    rows = []
    for rid in run_ids:
        run = session.get(Run, rid)
        if (
            run is None
            or run.workspace_id != workspace_id
            or run.kind != "readout"
            or run.status != "succeeded"
        ):
            raise DesignError(
                "E_READOUT_NOT_FOUND",
                f"No succeeded readout run {rid} in workspace {workspace_id}.",
                hint="`caliper readout <experiment>` records one.",
            )
        params = (run.manifest or {}).get("params") or {}
        if "experiment_rows" in params:  # imported platform lift studies (D415)
            rows.extend(params["experiment_rows"])
            continue
        exp = session.get(Experiment, params.get("experiment_id") or "")
        stored = (exp.design or {}).get("readout") if exp is not None else None
        if exp is not None and (exp.design or {}).get("readout_run_id") == rid and stored:
            row = stored.get("experiment_row")
        else:  # an older readout of the experiment: recompute it from its manifest
            row = readout_from_params(session, run.data_snapshot_id, params).experiment_row
        if row is None:
            design = (params.get("test_design") or {}).get("inputs") or {}
            if design.get("treatment_type", "geo_holdout") != "geo_holdout":
                raise DesignError(
                    "E_READOUT_NOT_CALIBRATING",
                    f"Readout {rid} is of a scale test: its ROI is the return on the spend it "
                    "changed, not on all of the channel's spend, so it doesn't calibrate the "
                    "model. Only holdout readouts do, for now.",
                )
            raise DesignError(
                "E_READOUT_NO_INTERVAL",
                f"Readout {rid} has no interval, so it can't calibrate the model.",
            )
        rows.append(row)
    return rows


# --- replay ----------------------------------------------------------------------------


def _replay(kind: str):
    def run(manifest):  # noqa: ANN001, ANN202
        from caliper.db import session_scope

        with session_scope() as s:
            if kind == "design":
                out = _design_hash(
                    compute_from_params(s, manifest.data_snapshot_id, manifest.params)
                )
            else:
                out = _readout_hash(
                    readout_from_params(s, manifest.data_snapshot_id, manifest.params)
                )
        done = manifest.model_copy(
            update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
        )
        return RunResult(
            manifest=done, diagnostics=Diagnostics(converged=True), estimates=[], result_hash=out
        )

    return run


register(DESIGN_ENGINE.name)(_replay("design"))
register(READOUT_ENGINE.name)(_replay("readout"))


# --- what people and agents read ------------------------------------------------------


def design_summary(td: TestDesign) -> dict[str, Any]:
    """The design without the engine's full candidate detail (DesignSummary)."""
    cell = td.design.cells[0]
    return DesignSummary(
        experiment_id=td.experiment_id,
        channel=td.inputs.channel,
        treatment_type=td.inputs.treatment_type,
        spend_multiplier=td.spend_multiplier,
        start_date=td.inputs.start_date,
        end_date=td.inputs.end_date,
        post_period_days=td.post_period_days,
        treatment_geos=td.inputs.treatment_geos,
        control_geos=td.design.control_geos,
        excluded_geos=td.design.excluded_geos,
        kpi=td.kpi,
        mde_pct=td.mde_pct,
        mde_abs=td.mde_abs,
        expected_effect=td.expected_effect,
        power=td.power,
        revenue_at_risk_pct=td.revenue_at_risk_pct,
        risk=td.risk,
        flags=td.flags,
        designs_found=td.designs_found,
        pretest_r2=cell.r2,
        aa_p_value=cell.p_value_aa,
        change_list=td.change_list,
        design_inputs_hash=td.inputs.inputs_hash(),
        snapshot_id=td.snapshot_id,
        warnings=td.warnings,
    ).model_dump(mode="json")


def readout_summary(tr: TestReadout) -> dict[str, Any]:
    methods = []
    for m in tr.readout.cells[0].methods:
        e = next((x for x in m.effects if x.metric == "lift"), None)
        methods.append(
            MethodLift(
                method=m.method,
                lift=None if e is None else e.estimate,
                ci=None if e is None else (e.ci_low, e.ci_high),
                covers_all_treatment_geos=m.covers_all_treatment_geos,
            )
        )
    return ReadoutSummary(
        **tr.model_dump(
            include={
                "experiment_id",
                "channel",
                "analysis_start",
                "analysis_end",
                "primary_method",
                "lift",
                "lift_ci",
                "iroas",
                "iroas_ci",
                "roi",
                "roi_ci",
                "ci_level",
                "conclusion",
                "warnings",
            }
        ),
        methods=methods,
        calibration_row=tr.experiment_row,
    ).model_dump(mode="json")


def launch_proposal(td: TestDesign, run_id: str) -> dict[str, Any]:
    """The LaunchTest proposal an agent submits for this design (`caliper proposals create`)."""
    i = td.inputs
    what = (
        "hold out"
        if i.treatment_type == "geo_holdout"
        else f"scale spend to {td.spend_multiplier:g}x for"
    )
    return {
        "payload": {
            "type": "launch_test",
            "experiment_id": td.experiment_id,
            "channel": i.channel,
            "treatment_geos": i.treatment_geos,
            "start_date": i.start_date.isoformat(),
            "end_date": i.end_date.isoformat(),
            "treatment_type": i.treatment_type,
            "design_run_id": run_id,
        },
        "evidence_run_ids": [run_id],
        "reason": f"Geo test: {what} {i.channel} in {len(i.treatment_geos)} regions from "
        f"{i.start_date} to {i.end_date}. It would detect a {td.mde_pct:.1%} change in their "
        f"{td.kpi} and puts {td.revenue_at_risk_pct:.1f}% of revenue at risk.",
    }


def _summary(row: Experiment) -> ExperimentSummary:
    d = row.design or {}
    return ExperimentSummary(
        experiment_id=row.id,
        name=row.name,
        type=row.type,
        channel=row.channel,
        status=ExperimentStatus(row.status),
        start_date=row.start_date,
        end_date=row.end_date,
        readout_due=d.get("readout_due") or row.cooldown_end,
        design_run_id=row.design_run_id,
        readout_run_id=d.get("readout_run_id"),
        approved_by=row.approved_by,
        created_at=row.created_at,
    )


def experiment_summary(row: Experiment) -> dict[str, Any]:
    return _summary(row).model_dump(mode="json")


def list_experiments(session: Session, workspace_id: str) -> list[dict[str, Any]]:
    rows = session.scalars(
        select(Experiment)
        .where(Experiment.workspace_id == workspace_id)
        .order_by(Experiment.created_at.desc(), Experiment.id)
    )
    return [experiment_summary(r) for r in rows]


def experiment_status(session: Session, workspace_id: str, experiment_id: str) -> dict[str, Any]:
    """Everything about one test (ExperimentView): its design, where it is, the guard's
    audit and monitoring, the alerts it raised, and its readout."""
    from caliper.db.models import TestMonitoringDaily

    row = get_experiment(session, workspace_id, experiment_id)
    d = row.design or {}
    days = session.scalars(
        select(TestMonitoringDaily)
        .where(TestMonitoringDaily.experiment_id == row.id)
        .order_by(TestMonitoringDaily.day, TestMonitoringDaily.platform)
    ).all()
    monitoring = [
        MonitorDay(
            experiment_id=row.id,
            day=m.day,
            platform=m.platform,
            status=m.status,
            holdout_spend=m.holdout_spend or 0.0,
            holdout_impressions=m.holdout_impressions or 0.0,
            treatment_delivery_ratio=m.treatment_delivery_ratio,
            findings=(m.details or {}).get("findings", []),
        )
        for m in days
    ]
    alerts: dict[str, Finding] = {}
    for m in monitoring:
        for f in m.findings:
            alerts[f.finding_id] = f  # the latest sighting of each
    readout = d.get("readout")
    view = ExperimentView(
        **_summary(row).model_dump(),
        design=DesignSummary.model_validate(design_summary(test_design_of(row))),
        audit=d.get("audit"),
        monitoring=monitoring,
        alerts=sorted(alerts.values(), key=lambda f: (f.first_seen, f.finding_id)),
        fixes_issued=d.get("fixes_issued", []),
        reversal=d.get("reversal"),
        readout=None
        if readout is None
        else ReadoutSummary.model_validate(readout_summary(TestReadout.model_validate(readout))),
        # only when the fit used the readout shown
        calibrated_by=d.get("calibrated_by")
        if d.get("calibrated_readout_run_id") in (None, d.get("readout_run_id"))
        else None,
    )
    return view.model_dump(mode="json")

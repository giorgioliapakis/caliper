"""Deterministic analyses recorded as runs, so they're traceable and replayable.

Readiness and measurement plans are numbers and recommendations shown to
people, so they get manifests like fits do: frozen data snapshot, inputs,
scoring version, actor, and a hash of the output that `caliper replay` checks.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from caliper.contracts import (
    Actor,
    Diagnostics,
    EngineInfo,
    RunKind,
    RunManifest,
    RunResult,
    RunStatus,
)
from caliper.manifest import build_manifest
from caliper.runs import register
from caliper.runs.store import save_result


def output_hash(output: Any) -> str:
    return hashlib.sha256(json.dumps(output, sort_keys=True, default=str).encode()).hexdigest()


def _readiness_output(manifest: RunManifest, session: Session | None = None) -> dict:
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope
    from caliper.readiness import assess

    # declared pauses (D195) are recorded in the run's params, so replay reads the same
    active = (manifest.params or {}).get("channel_active") or {}
    if session is not None:
        out = assess(load_snapshot(session, manifest.data_snapshot_id), active).model_dump()
    else:
        with session_scope() as s:
            data = load_snapshot(s, manifest.data_snapshot_id)
        out = assess(data, active).model_dump()
    return _with_expectations(out, manifest)


def _with_expectations(out: dict, manifest: RunManifest) -> dict:
    """The atlas's expectations (D221), as quoted when the run was recorded: kept in the
    params, so a replay quotes the same atlas even after it is rebuilt."""
    quoted = (manifest.params or {}).get("expectations")
    if quoted is not None:
        out["expectations"] = quoted
    return out


def _plan_output(manifest: RunManifest, session: Session | None = None) -> dict:
    from caliper.contracts.intake import Intake
    from caliper.plan import build_plan
    from caliper.readiness import ReadinessReport

    ready = _readiness_output(manifest, session)
    ready.pop("expectations", None)
    return _with_expectations(
        build_plan(
            Intake.model_validate(manifest.params["intake"]),
            ReadinessReport.model_validate(ready),
        ),
        manifest,
    )


def _load_output(manifest: RunManifest, session: Session | None = None) -> dict:
    """A data load's summary, from its snapshot (D113)."""
    from caliper.data.load import summarize
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope

    if session is not None:
        return summarize(load_snapshot(session, manifest.data_snapshot_id))
    with session_scope() as s:
        return summarize(load_snapshot(s, manifest.data_snapshot_id))


def _screen_output(manifest: RunManifest, session: Session | None = None) -> dict:
    """A screen (D150): deterministic given the snapshot and params, so it
    replays exactly. Timing is left out of the hashed output."""
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope
    from caliper.screen import screen

    p = manifest.params

    def go(s: Session) -> dict:
        ds = load_snapshot(s, manifest.data_snapshot_id)
        r = screen(
            ds,
            p.get("space") or {},
            iterations=int(p["iterations"]),
            trials=int(p["trials"]),
            seed=int(p["seed"]),
            experiments=p.get("experiments") or [],
            kpi=p.get("kpi"),
        )
        return r.model_dump(mode="json", exclude={"timing"})

    if session is not None:
        return go(session)
    with session_scope() as s:
        return go(s)


def _recommend_test_output(manifest: RunManifest, session: Session | None = None) -> dict:
    """A test recommendation (D358): recomputed from the fit it ranks tests on and the
    options in the params; deterministic per seed. Timing is left out."""
    from caliper.db import session_scope
    from caliper.voi.service import replay_output

    if session is not None:
        return replay_output(manifest, session)
    with session_scope() as s:
        return replay_output(manifest, s)


def _forecast_output(manifest: RunManifest, session: Session | None = None) -> dict:
    """Predictions (D693): recomputed from the advice run in the params (its fit is
    refitted, bit-identical per seed) and the issue date recorded there."""
    from caliper.db import session_scope
    from caliper.forecast.service import replay_output

    if session is not None:
        return replay_output(manifest, session)
    with session_scope() as s:
        return replay_output(manifest, s)


def _scenario_output(manifest: RunManifest, session: Session | None = None) -> dict:
    """Budget scenarios (D700): recomputed from the advice run and the requests in the
    params (the fit is refitted, bit-identical per seed)."""
    from caliper.db import session_scope
    from caliper.forecast.scenarios import replay_output

    if session is not None:
        return replay_output(manifest, session)
    with session_scope() as s:
        return replay_output(manifest, s)


def _trust_report_output(manifest: RunManifest, session: Session | None = None) -> dict:
    """A trust report (D510): recomputed from the fit it grades and the options, business
    model and test readouts in its params (refits are bit-identical per seed). Wall
    times are left out. Recorded by `caliper.trust.service.record_report`, not `record`."""
    from caliper.trust.service import replay_output

    return replay_output(manifest, session)


def _brand_report_output(manifest: RunManifest, session: Session | None = None) -> dict:
    """`caliper report` (D644): the report rendered from the step outputs recorded in its
    params, so a replay checks the report is the same function of the same numbers."""
    from caliper.brand_report.render import build, chart_files

    v = manifest.engine.version
    if v == "1":  # recorded before the charts (D645)
        rep, md = build(
            manifest.params["bundle"],
            with_charts=False,
            with_goals=False,
            with_suggestions=False,
            with_withholding=False,
            with_model_checks=False,
            with_twin=False,
        )
        return {"report": rep, "markdown": md}
    # version 2 was recorded before the goals (D646), version 3 before the suggestions
    # (D647), version 4 before an unconverged fit's plan and test values were withheld (D651),
    # version 5 before the model checks (D665), version 6 before refit stability (D666),
    # version 7 before prior sensitivity (D667), version 8 before the twin's leans (D685),
    # version 9 before the recalibrated model checks (D687), version 10 before the
    # predictions (D693), version 11 before the earlier predictions' checks (D696), version
    # 12 before the scenarios (D700)
    rep, md = build(
        manifest.params["bundle"],
        with_goals=v != "2",
        with_suggestions=v not in ("2", "3"),
        with_withholding=v not in ("2", "3", "4"),
        with_model_checks=v not in ("2", "3", "4", "5"),
        with_refit_stability=v not in ("2", "3", "4", "5", "6"),
        with_prior_sensitivity=v not in ("2", "3", "4", "5", "6", "7"),
        with_twin=v not in ("2", "3", "4", "5", "6", "7", "8"),
        with_recalibrated=v not in ("2", "3", "4", "5", "6", "7", "8", "9"),
        with_predictions=v not in ("2", "3", "4", "5", "6", "7", "8", "9", "10"),
        with_checks=v not in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "11"),
        with_scenarios=v not in ("2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"),
    )
    return {"report": rep, "markdown": md, "charts": chart_files(rep)}


OUTPUTS = {
    "readiness": _readiness_output,
    "plan": _plan_output,
    "data_load": _load_output,
    "screen": _screen_output,
    "recommend_test": _recommend_test_output,
    "forecast": _forecast_output,
    "scenario": _scenario_output,
    "trust_report": _trust_report_output,
    "brand_report": _brand_report_output,
}


def _runner(name: str):
    def run(manifest: RunManifest) -> RunResult:
        out = OUTPUTS[name](manifest)
        done = manifest.model_copy(
            update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
        )
        return RunResult(
            manifest=done,
            diagnostics=Diagnostics(converged=True),
            estimates=[],
            result_hash=output_hash(out),
        )

    return run


for _name in OUTPUTS:
    register(_name)(_runner(_name))

VERSIONS = {
    "readiness": "4",
    "plan": "3",
    "data_load": "1",
    "screen": "1",
    "recommend_test": "3",
    "forecast": "1",
    "scenario": "1",
    "trust_report": "2",  # unused: trust runs are recorded by caliper.trust.service
    "brand_report": "13",
}


def record(
    session: Session,
    name: str,
    snapshot_id: str,
    actor: Actor,
    *,
    workspace_id: str | None = None,
    params: dict | None = None,
    reason: str | None = None,
) -> tuple[str, dict]:
    """Compute and record an analysis. Returns (run_id, output)."""
    kind = RunKind.REPORT if name in ("plan", "brand_report") else RunKind.ANALYSIS
    manifest = build_manifest(
        kind,
        EngineInfo(name=name, version=VERSIONS[name]),
        actor,
        params=params or {},
        data_snapshot_id=snapshot_id,
        reason=reason,
    )
    out = OUTPUTS[name](manifest, session)
    done = manifest.model_copy(
        update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    save_result(
        session,
        RunResult(
            manifest=done,
            diagnostics=Diagnostics(converged=True),
            estimates=[],
            result_hash=output_hash(out),
        ),
        workspace_id=workspace_id,
    )
    return manifest.run_id, out

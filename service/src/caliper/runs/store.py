"""Persist runs to Postgres (app.runs, app.run_outputs)."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from caliper import costs
from caliper.contracts import ComputeCall, RunManifest, RunResult, RunStatus
from caliper.db.models import Run, RunOutput


def _row(m: RunManifest, workspace_id: str | None) -> dict:
    return dict(
        workspace_id=workspace_id,
        kind=m.kind.value,
        status=m.status.value,
        engine=m.engine.name,
        spec_hash=m.spec_hash,
        data_snapshot_id=m.data_snapshot_id,
        parent_run_id=m.parent_run_id,
        manifest=m.model_dump(mode="json"),
        created_at=m.created_at,
        finished_at=m.finished_at,
    )


def save_running(session: Session, manifest: RunManifest, workspace_id: str | None = None) -> None:
    """Record a long run as started, so it is visible (and can be marked failed) while it runs.

    A retried job runs the same manifest again: its row (failed last time) goes back to
    running and keeps the paid calls the earlier attempts recorded (D163)."""
    m = manifest.model_copy(update={"status": RunStatus.RUNNING})
    row = session.get(Run, m.run_id)
    if row is None:
        session.add(Run(id=m.run_id, **_row(m, workspace_id)))
    else:
        earlier = RunManifest.model_validate(row.manifest).compute_calls
        m = m.model_copy(update={"compute_calls": earlier, "failure": None, "finished_at": None})
        for k, v in _row(m, workspace_id).items():
            setattr(row, k, v)
    session.flush()


def recorded_calls(session: Session, run_id: str) -> list[ComputeCall]:
    """Paid calls already on a run's record (earlier failed attempts)."""
    row = session.get(Run, run_id)
    if row is None:
        return []
    return RunManifest.model_validate(row.manifest).compute_calls


def add_calls(session: Session, run_id: str, compute_calls: list[ComputeCall]) -> None:
    """Append paid calls to a run's record without changing its status: a failed attempt
    that will be retried was still billed (D163)."""
    row = session.get(Run, run_id)
    if row is None:
        return
    old = RunManifest.model_validate(row.manifest)
    m = old.model_copy(update={"compute_calls": [*old.compute_calls, *compute_calls]})
    row.manifest = m.model_dump(mode="json")
    costs.close_dispatches(session, run_id)
    session.flush()


def mark_failed(
    session: Session,
    run_id: str,
    compute_calls: list[ComputeCall] | None = None,
    failure: str | None = None,
) -> None:
    """Mark a run failed, with the paid calls it made before failing (they were billed, so
    the run records them, D163) and why it failed."""
    row = session.get(Run, run_id)
    if row is None:
        return
    old = RunManifest.model_validate(row.manifest)
    m = old.model_copy(
        update={
            "status": RunStatus.FAILED,
            "finished_at": datetime.now(UTC),
            "compute_calls": [*old.compute_calls, *(compute_calls or [])],
            "failure": failure,
        }
    )
    row.status = m.status.value
    row.finished_at = m.finished_at
    row.manifest = m.model_dump(mode="json")
    costs.close_dispatches(session, run_id)
    if m.kind.value == "fit":
        from caliper import audit

        audit.record(
            session,
            m.started_by,
            "fit.fail",
            target=run_id,
            reason=failure,
            run_ids=[run_id],
            payload={
                "engine": m.engine.name,
                # every paid call on the run, earlier attempts' included
                "compute_calls": len(m.compute_calls),
                "estimated_usd": round(sum(c.estimated_usd for c in m.compute_calls), 6),
            },
            workspace_id=row.workspace_id,
        )
    session.flush()


#: Manifest params that change what a fit is, beyond its spec and data: the adapter's
#: mapping (reference engines), the Caliper engine's input mapping, and the compute variant.
EQUIVALENCE_PARAMS = ("adapter_version", "input_mapping", "variant")


def identical_fit(
    session: Session,
    manifest: RunManifest,
    result_hash: str,
    workspace_id,
    diagnostics=None,  # noqa: ANN001 - the new run's Diagnostics
) -> str | None:
    """The workspace's current model, if this run is the same model: a run with the same
    answer as the latest model isn't a new model (D164).

    The same model means the same engine and engine version, spec, data, the params in
    `EQUIVALENCE_PARAMS` (adapter and input mapping versions, compute variant), the same
    estimates, and the same convergence verdict. Identical estimates under a changed
    verdict (e.g. a cached fit re-diagnosed after a fix) are a new model: the verdict is
    part of what people see.

    Only the current model counts. After fits A (spec 1), B (spec 2) and C (spec 1, the
    same result as A), C is a new model again: it replaces B as the latest, and B's
    proposals expire."""
    from caliper.queries import latest_fit

    if workspace_id is None or manifest.kind.value != "fit":
        return None
    latest = latest_fit(session, workspace_id)
    if latest is None or latest.id == manifest.run_id:
        return None
    old = RunManifest.model_validate(latest.manifest)
    old_converged = (latest.diagnostics or {}).get("converged")
    new_converged = None if diagnostics is None else diagnostics.converged
    same = (
        latest.result_hash == result_hash
        and old.engine.name == manifest.engine.name
        and old.engine.version == manifest.engine.version
        and old.spec_hash == manifest.spec_hash
        and old.data_snapshot_id == manifest.data_snapshot_id
        and all(old.params.get(k) == manifest.params.get(k) for k in EQUIVALENCE_PARAMS)
        and old_converged == new_converged
    )
    return latest.id if same else None


def save_result(session: Session, result: RunResult, workspace_id: str | None = None) -> None:
    """Store a finished run. Completes the row if `save_running` recorded it earlier."""
    m = result.manifest
    fields = _row(m, workspace_id) | dict(
        diagnostics=result.diagnostics.model_dump(mode="json") if result.diagnostics else None,
        result_hash=result.result_hash,
        draws_uri=result.draws_uri,
    )
    row = session.get(Run, m.run_id)
    if row is None:
        session.add(Run(id=m.run_id, **fields))
    else:
        for k, v in fields.items():
            setattr(row, k, v)
    costs.close_dispatches(session, m.run_id)  # its paid calls are on the record now
    session.flush()
    new_model = m.same_result_as is None  # an identical result isn't a newer model (D164)
    if m.kind.value == "fit" and m.status.value == "succeeded" and workspace_id and new_model:
        from caliper.decisions import expire_superseded

        expire_superseded(session, workspace_id, m.run_id)
    for e in result.estimates:
        session.add(
            RunOutput(
                run_id=m.run_id,
                channel=e.channel,
                geo=e.geo,
                metric=e.metric,
                estimate=e.estimate,
                ci_low=e.ci_low,
                ci_high=e.ci_high,
                ci_level=e.ci_level,
            )
        )


def load_manifest(session: Session, run_id: str) -> tuple[RunManifest, str | None] | None:
    row = session.get(Run, run_id)
    if row is None:
        return None
    return RunManifest.model_validate(row.manifest), row.result_hash


def list_runs(session: Session, limit: int = 20) -> list[dict]:
    rows = session.scalars(select(Run).order_by(Run.created_at.desc()).limit(limit)).all()
    return [
        {
            "run_id": r.id,
            "kind": r.kind,
            "status": r.status,
            "engine": r.engine,
            "spec_hash": r.spec_hash,
            "result_hash": r.result_hash,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            # a fit with an identical result to an earlier one isn't a new model (D164)
            "cache_hit": (r.manifest or {}).get("cache_hit"),
            "same_result_as": (r.manifest or {}).get("same_result_as"),
        }
        for r in rows
    ]

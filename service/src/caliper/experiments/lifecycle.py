"""A test's lifecycle: launch, fix, stop and end (D406).

Every step that changes a test goes through an approved proposal, except the planned
end, which only issues the reversal list for a test that has run its course. None of
them writes to an ad account: each returns the change list the company's agent
applies with its own access, and records that it was issued.

designed -> launched (approved launch_test) -> ended (`caliper experiments end`, on or
after the last day) or stopped (approved stop_test) -> read_out -> calibrated.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from statistics import NormalDist

from sqlalchemy.orm import Session

from caliper import audit
from caliper.contracts import Actor
from caliper.contracts.experiment import ChangeAction, ChangeList, ExperimentStatus
from caliper.contracts.proposal import LaunchTest, StopTest, TestFix
from caliper.db.models import Experiment, Proposal
from caliper.decisions import APPLIERS, DecisionError, _err
from caliper.experiments import changes
from caliper.experiments.design import DesignError
from caliper.experiments.store import get_experiment, test_design_of, update_design


def _experiment(session: Session, workspace_id: str, experiment_id: str) -> Experiment:
    try:
        return get_experiment(session, workspace_id, experiment_id)
    except DesignError as exc:
        raise _err(exc.code, exc.message, exc.hint) from None


def _require_status(row: Experiment, *allowed: ExperimentStatus) -> None:
    if row.status not in {s.value for s in allowed}:
        raise _err(
            "E_EXPERIMENT_STATE",
            f"Experiment {row.id} is {row.status}; this needs it "
            + " or ".join(s.value for s in allowed)
            + ".",
            hint=f"`caliper experiments show {row.id}` shows where it is.",
        )


def apply_launch(session: Session, p: Proposal, dry_run: bool) -> dict:
    payload = LaunchTest.model_validate(p.payload)
    row = _experiment(session, p.workspace_id, payload.experiment_id)
    _require_status(row, ExperimentStatus.DESIGNED)
    if row.design_run_id != payload.design_run_id:
        # the caps checked the cited run's risk; it must be the design this experiment is
        raise _err(
            "E_DESIGN_MISMATCH",
            f"Experiment {row.id} was designed by run {row.design_run_id}, not "
            f"{payload.design_run_id}.",
            hint="Propose the launch with the experiment's own design run.",
        )
    audit_ = (row.design or {}).get("audit")
    if audit_ and audit_.get("status") == "fail":
        # the guard found the setup wrong; launching anyway would waste the test (D413)
        failed = [c["check"] for c in audit_.get("checks", []) if c.get("status") == "fail"]
        raise _err(
            "E_AUDIT_FAILED",
            f"The last setup audit of {row.id} ({audit_.get('checked_on')}) failed: "
            + ", ".join(failed)
            + ".",
            hint=f"Apply the audit's change list, then `caliper guard audit {row.id}` again.",
        )
    td = test_design_of(row)
    record = {
        "experiment_id": row.id,
        "status": ExperimentStatus.LAUNCHED.value,
        "audited": bool(audit_),
        "change_list": td.change_list.model_dump(mode="json"),
        "change_list_hash": td.change_list.content_hash(),
        "platform_writes": 0,
    }
    if not dry_run:
        row.status = ExperimentStatus.LAUNCHED.value
        row.approved_by = p.approved_by
        row.approved_at = p.decided_at or datetime.now(UTC)
        update_design(row, launch_proposal_id=p.id)
    return record


def apply_stop(session: Session, p: Proposal, dry_run: bool) -> dict:
    from caliper.clock import today

    payload = StopTest.model_validate(p.payload)
    row = _experiment(session, p.workspace_id, payload.experiment_id)
    _require_status(row, ExperimentStatus.LAUNCHED)
    td = test_design_of(row)
    on = max(today(), td.inputs.start_date)
    return _issue_reversal(session, row, on, ExperimentStatus.STOPPED, dry_run, payload.reason)


def apply_fix(session: Session, p: Proposal, dry_run: bool) -> dict:
    payload = TestFix.model_validate(p.payload)
    row = _experiment(session, p.workspace_id, payload.experiment_id)
    if payload.kind == "setup_fix":  # the setup audit's fixes, before or during the test
        _require_status(row, ExperimentStatus.DESIGNED, ExperimentStatus.LAUNCHED)
    else:
        _require_status(row, ExperimentStatus.LAUNCHED)
    fix = ChangeList.model_validate(payload.change_list)
    _check_fix(row, test_design_of(row), fix, payload.finding_ids)
    record = {
        "experiment_id": row.id,
        "platform": payload.platform,
        "kind": payload.kind,
        "finding_ids": payload.finding_ids,
        "change_list": fix.model_dump(mode="json"),
        "platform_writes": 0,
    }
    if not dry_run:
        issued = list((row.design or {}).get("fixes_issued") or [])
        issued.append({"proposal_id": p.id, "finding_ids": payload.finding_ids})
        update_design(row, fixes_issued=issued)
    return record


# what a fix may do: put the approved test back as designed, never widen it
FIX_ACTIONS = {
    ChangeAction.EXCLUDE_GEOS,
    ChangeAction.REMOVE_GEO_EXCLUSIONS,  # from control regions only: restores their delivery
    ChangeAction.STOP_HOLDOUT_DELIVERY,
    ChangeAction.REVERT_EDIT,
    ChangeAction.SET_LOCATION_PRESENCE,
    ChangeAction.SEPARATE_SHARED_BUDGET,
    ChangeAction.SEPARATE_PORTFOLIO_BIDDING,
    ChangeAction.END_CONFLICTING_TEST,
}


#: Actions that remove delivery from the test regions: only a holdout's own treatment.
HOLDOUT_ONLY = {ChangeAction.EXCLUDE_GEOS, ChangeAction.STOP_HOLDOUT_DELIVERY}


def _check_fix(row: Experiment, td, fix: ChangeList, finding_ids: list[str]) -> None:
    """A fix is bound to the test and to findings recorded on it. It may only restore the
    approved design (exclusions on the test's own regions, removing exclusions from its
    control regions, reverting edits, separating budgets): nothing that changes spend
    elsewhere or widens the test, which would need a new design and the launch's checks.
    Holding out delivery stays inside the test's dates; a setup repair (not a holdout)
    may come before the first day, never after the last."""
    inputs = td.inputs
    problems = []
    if fix.purpose != "fix" or fix.experiment_id != row.id:
        problems.append(f"the change list is a {fix.purpose} list for {fix.experiment_id}")
    if (
        fix.channel != inputs.channel
        or fix.treatment_type != inputs.treatment_type
        or sorted(fix.treatment_geos) != sorted(inputs.treatment_geos)
        or (fix.start_date, fix.end_date) != (inputs.start_date, inputs.end_date)
    ):
        problems.append("its channel, treatment, regions or dates differ from the approved design")
    test_geos, control_geos = set(inputs.treatment_geos), set(td.design.control_geos)
    for c in fix.changes:
        if c.action not in FIX_ACTIONS:
            problems.append(f"{c.change_id} is {c.action.value}, which a fix can't do")
        if c.channel != inputs.channel:
            problems.append(f"{c.change_id} is on {c.channel}, not {inputs.channel}")
        if c.action is ChangeAction.REMOVE_GEO_EXCLUSIONS:
            if not set(c.geos) <= control_geos:
                problems.append(f"{c.change_id} removes exclusions outside the control regions")
        elif not set(c.geos) <= test_geos:
            problems.append(f"{c.change_id} reaches regions outside the test")
        if c.action in HOLDOUT_ONLY and row.status == ExperimentStatus.DESIGNED.value:
            # holding out is the treatment: only the approved launch starts it
            problems.append(
                f"{c.change_id} ({c.action.value}) is the treatment, which only the approved "
                "launch starts"
            )
        if c.action in HOLDOUT_ONLY and inputs.treatment_type != "geo_holdout":
            # in a scale test this would turn a partial change into a holdout: new design
            problems.append(f"{c.change_id} ({c.action.value}) would hold out a scale test")
        if c.action in HOLDOUT_ONLY and (
            c.effective_to is None or c.effective_to > inputs.end_date
        ):
            problems.append(f"{c.change_id} must end by the test's last day ({inputs.end_date})")
        if c.effective_from is None:
            # a change without a start would apply as soon as it's issued, maybe before
            # the approved first day
            problems.append(f"{c.change_id} has no start date (effective_from)")
        first = inputs.start_date if c.action in HOLDOUT_ONLY else date.min
        for when in (c.effective_from, c.effective_to):
            if when is not None and not first <= when <= inputs.end_date:
                problems.append(
                    f"{c.change_id}'s dates go outside the test ({inputs.start_date} to "
                    f"{inputs.end_date})"
                )
                break
    known = {f.get("finding_id") for f in (row.design or {}).get("findings") or []}
    unknown = sorted(set(finding_ids) - known)
    if unknown:
        problems.append(f"findings {', '.join(unknown)} aren't recorded on this test")
    if problems:
        raise _err(
            "E_FIX_INVALID",
            f"This fix doesn't fit experiment {row.id}: " + "; ".join(problems) + ".",
            hint="A fix only restores the approved test, for findings the guard recorded. "
            "Anything else is a new design.",
        )


def _issue_reversal(
    session: Session,
    row: Experiment,
    on: date,
    status: ExperimentStatus,
    dry_run: bool,
    reason: str | None = None,
) -> dict:
    td = test_design_of(row)
    rev = changes.reversal(td.change_list, on=on)
    readout_due = on - timedelta(days=1) + timedelta(days=td.post_period_days)
    record = {
        "experiment_id": row.id,
        "status": status.value,
        "change_list": rev.model_dump(mode="json"),
        "post_period": {
            "start": on.isoformat(),
            "end": readout_due.isoformat(),
            "days": td.post_period_days,
        },
        "readout_due": readout_due.isoformat(),
        "platform_writes": 0,
    }
    if not dry_run:
        row.status = status.value
        row.cooldown_end = readout_due
        update_design(
            row,
            reversal=rev.model_dump(mode="json"),
            ended_on=on.isoformat(),
            readout_due=readout_due.isoformat(),
            **({"stop_reason": reason} if reason else {}),
        )
    return record


def end_experiment(
    session: Session,
    workspace_id: str,
    actor: Actor,
    experiment_id: str,
    *,
    dry_run: bool = False,
) -> dict:
    """The planned end: the reversal list from the day after the last day, the
    post-period, and when the readout is due. Only once the test has reached its last day
    (stopping early is a stop_test proposal a person approves)."""
    from caliper.clock import today

    row = _experiment(session, workspace_id, experiment_id)
    _require_status(row, ExperimentStatus.LAUNCHED)
    td = test_design_of(row)
    now = today()
    if now < td.inputs.end_date:
        raise _err(
            "E_TEST_RUNNING",
            f"The test runs to {td.inputs.end_date}; today is {now}.",
            hint="End it early only with a stop_test proposal a person approves.",
        )
    record = _issue_reversal(
        session, row, td.inputs.end_date + timedelta(days=1), ExperimentStatus.ENDED, dry_run
    )
    if not dry_run:
        audit.record(
            session,
            actor,
            "experiment.end",
            target=experiment_id,
            payload={"readout_due": record["readout_due"]},
            workspace_id=workspace_id,
        )
    return record


def mark_calibrated(
    session: Session,
    workspace_id: str,
    fit_run_id: str,
    rows: list[dict],
    actor: Actor,
    readouts: list[str] | None = None,
) -> None:
    """A fit used these readouts as ROI priors: keep them as the channel's calibration
    and mark their experiments calibrated (D407), against the readout run the fit used,
    so a later re-read can tell the model hasn't seen it."""
    from caliper.db.models import Calibration, Run

    used_run: dict[str, str] = {}
    for rid in readouts or []:
        run = session.get(Run, rid)
        eid = ((run.manifest or {}).get("params") or {}).get("experiment_id") if run else None
        if eid:
            used_run[eid] = rid
    for r in rows:
        row = session.get(Experiment, r.get("experiment_id") or "")
        if row is None or row.workspace_id != workspace_id:
            continue
        z = NormalDist().inv_cdf(0.5 + float(r.get("ci_level", 0.9)) / 2)
        session.add(
            Calibration(
                workspace_id=workspace_id,
                channel=r["channel_id"],
                source_experiment_id=row.id,
                metric=r.get("unit", "roi"),
                estimate=float(r["estimate"]),
                sd=(float(r["ci_high"]) - float(r["ci_low"])) / (2 * z),
                period_start=date.fromisoformat(r["start_date"]),
                period_end=date.fromisoformat(r["end_date"]),
                active=True,
                notes=f"used by fit {fit_run_id}",
            )
        )
        rid = used_run.get(row.id)
        current = (row.design or {}).get("readout_run_id")
        if rid is None or rid == current:
            # the fit used the experiment's current readout
            if row.status == ExperimentStatus.READ_OUT.value:
                row.status = ExperimentStatus.CALIBRATED.value
            update_design(row, calibrated_by=fit_run_id, calibrated_readout_run_id=rid or current)
        audit.record(
            session,
            actor,
            "experiment.calibrate",
            target=row.id,
            run_ids=[fit_run_id],
            workspace_id=workspace_id,
        )


APPLIERS["launch_test"] = apply_launch
APPLIERS["stop_test"] = apply_stop
APPLIERS["test_fix"] = apply_fix

__all__ = ["DecisionError", "end_experiment", "mark_calibrated"]

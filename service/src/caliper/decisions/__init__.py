"""Proposal lifecycle: create (agents or people) → approve/reject (approvers) → apply.

Rules enforced here, not in the UI:
- the actor comes from an authenticated token (caliper.auth), never from the caller's claim;
- a budget change must cite a converged fit of the workspace's current model, checked on
  create and again before auto-approval (D190, `caliper.decisions.evidence`);
- caps come from the workspace's safety policy (admin-only) and are checked against the
  budget ledger on create, approve and apply (apply re-checks under a workspace lock);
- only users with the approver or admin role approve, never their own proposal;
- auto-approval (opt-in) uses impact computed by a Caliper analysis run for this exact
  payload, never numbers the proposer supplied;
- a newer model run expires pending and approved-but-unapplied proposals; expiry is
  enforced at approve and apply;
- every step is in the audit log.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from pydantic import TypeAdapter
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from caliper import audit
from caliper.contracts import Actor, Problem
from caliper.contracts.proposal import (
    BudgetChange,
    Payload,
    ProposalIn,
    ProposalOut,
    ProposalStatus,
    approved_by_from_decider,
)
from caliper.db.models import Proposal, Run, RunOutput, Workspace
from caliper.decisions import caps
from caliper.decisions.evidence import evidence_problems, evidence_status
from caliper.workspaces import (
    AccessError,
    can_access,
    require_access,
    require_role,
    safety_policy,
    set_budget,
)

APPROVER_ROLES = {"approver", "admin"}
DEFAULT_TTL = timedelta(days=7)
_payload_adapter: TypeAdapter[Payload] = TypeAdapter(Payload)

#: Appliers turn an approved payload into changes (platform writes, experiment launches).
#: They must support dry_run and return a record of exactly what changed.
Applier = Callable[[Session, Proposal, bool], dict]
APPLIERS: dict[str, Applier] = {}


class DecisionError(Exception):
    def __init__(self, problems: list[Problem]):
        self.problems = problems
        super().__init__("; ".join(p.message for p in problems))


def _err(code: str, message: str, hint: str | None = None) -> DecisionError:
    return DecisionError([Problem(code=code, message=message, hint=hint)])


def _policy(session: Session, workspace_id: str):
    try:
        return safety_policy(session, workspace_id)
    except AccessError as exc:
        raise DecisionError(exc.problems) from None


def _check_caps(
    session: Session,
    workspace_id: str,
    payload: Payload,
    exclude: str | None = None,
    evidence: list[str] | None = None,
) -> None:
    """Every cap the payload breaks and, when `evidence` is given, every problem with the
    runs it cites (D190), reported together so a dry run lists them all."""
    problems = (
        [] if evidence is None else evidence_problems(session, workspace_id, payload, evidence)
    )
    problems += caps.check(session, workspace_id, payload, _policy(session, workspace_id), exclude)
    if problems:
        raise DecisionError(problems)


def payload_hash(payload: Payload) -> str:
    return hashlib.sha256(
        json.dumps(payload.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()


def to_out(p: Proposal, session: Session | None = None) -> ProposalOut:
    """The proposal as the API returns it; with a session, each cited run's status too
    (`evidence`: a fit's convergence, for the approval card, D190)."""
    out = ProposalOut.model_validate(p, from_attributes=True)
    if session is not None:
        out.evidence = evidence_status(session, p.workspace_id, p.evidence_run_ids or [])
    return out


def _idempotency_key(workspace_id: str, actor: Actor, proposal: ProposalIn) -> str:
    body = f"{workspace_id}|{actor.kind}:{actor.id}|{proposal.model_dump_json()}"
    return hashlib.sha256(body.encode()).hexdigest()


def create(
    session: Session,
    workspace_id: str,
    actor: Actor,
    proposal: ProposalIn,
    *,
    dry_run: bool = False,
    ttl: timedelta = DEFAULT_TTL,
) -> ProposalOut | None:
    """Create a proposal. Idempotent: the same actor submitting the same proposal gets the same one back.

    The actor must be able to use the workspace: a person with a role there, or an agent
    whose token was issued for it (D100)."""
    require_access(session, workspace_id, actor)
    key = _idempotency_key(workspace_id, actor, proposal)
    existing = session.scalar(select(Proposal).where(Proposal.idempotency_key == key))
    if existing is not None:
        return to_out(existing, session)
    _check_caps(session, workspace_id, proposal.payload, evidence=proposal.evidence_run_ids)
    if dry_run:
        return None
    now = datetime.now(UTC)
    row = Proposal(
        id=f"prop_{uuid.uuid4().hex[:12]}",
        workspace_id=workspace_id,
        created_by=f"{actor.kind}:{actor.id}",
        type=proposal.payload.type,
        payload=proposal.payload.model_dump(mode="json"),
        expected_impact=proposal.expected_impact.model_dump(mode="json")
        if proposal.expected_impact
        else {},
        risk={},
        evidence_run_ids=proposal.evidence_run_ids,
        reason=proposal.reason,
        idempotency_key=key,
        status=ProposalStatus.PENDING.value,
        created_at=now,
        expires_at=now + ttl,
    )
    session.add(row)
    audit.record(
        session,
        actor,
        "proposal.create",
        target=row.id,
        reason=proposal.reason,
        run_ids=proposal.evidence_run_ids,
        payload=row.payload,
        workspace_id=workspace_id,
    )
    session.flush()
    _maybe_auto_approve(session, row, proposal.payload)
    return to_out(row, session)


def dry_run_result(session: Session, workspace_id: str, proposal: ProposalIn) -> dict:
    """What a dry run that passed reports: within every cap, and each cited run's status
    (a budget change's fits converged and are the current model, D190)."""
    return {
        "dry_run": True,
        "within_caps": True,
        "evidence": [
            e.model_dump(mode="json")
            for e in evidence_status(session, workspace_id, proposal.evidence_run_ids)
        ],
    }


def verified_impact(session: Session, row: Proposal, payload: Payload) -> dict | None:
    """Impact from a succeeded Caliper analysis run made for exactly this payload, newer than the latest fit."""
    ph = payload_hash(payload)
    latest_fit = session.scalar(
        select(Run.created_at)
        .where(
            Run.workspace_id == row.workspace_id,
            Run.kind == "fit",
            Run.status == "succeeded",
            # an identical refit isn't a newer model (D164)
            Run.manifest["same_result_as"].astext.is_(None),
        )
        .order_by(Run.created_at.desc())
        .limit(1)
    )
    for run_id in row.evidence_run_ids or []:
        run = session.get(Run, run_id)
        if run is None or run.kind != "analysis" or run.status != "succeeded":
            continue
        if (
            run.workspace_id != row.workspace_id
            or (run.manifest.get("params") or {}).get("proposal_payload_hash") != ph
        ):
            continue
        if latest_fit is not None and run.created_at < latest_fit:
            continue
        outs = {
            o.metric: o
            for o in session.scalars(select(RunOutput).where(RunOutput.run_id == run.id))
        }
        if "prob_improvement" in outs and "kpi_delta" in outs:
            return {
                "run_id": run.id,
                "prob_improvement": outs["prob_improvement"].estimate,
                "downside": outs["kpi_delta"].ci_low,
            }
    return None


def _maybe_auto_approve(session: Session, row: Proposal, payload: Payload) -> None:
    safety = _policy(session, row.workspace_id)
    if not safety.auto_approve or not isinstance(payload, BudgetChange):
        return
    # create already refused unconverged evidence; auto-approval checks it again itself, so
    # nothing is approved without a person unless a converged current model backs it (D190)
    if evidence_problems(session, row.workspace_id, payload, row.evidence_run_ids or []):
        return
    impact = verified_impact(session, row, payload)
    if (
        impact is None
        or impact["prob_improvement"] < safety.auto_approve_min_probability
        or impact["downside"] < 0
    ):
        return
    note = (
        f"Auto-approved: within caps; analysis run {impact['run_id']} gives "
        f"P(improvement)={impact['prob_improvement']:.2f} ≥ {safety.auto_approve_min_probability:.2f} "
        f"and downside {impact['downside']:.2f} ≥ 0"
    )
    _decide(row, ProposalStatus.APPROVED, Actor(kind="system", id="auto-approve"), note)
    audit.record(
        session,
        Actor(kind="system", id="auto-approve"),
        "proposal.approve",
        target=row.id,
        reason=note,
        run_ids=[impact["run_id"]],
        workspace_id=row.workspace_id,
    )


def _load(session: Session, proposal_id: str, actor: Actor) -> Proposal:
    """The proposal, locked. One in a workspace the actor can't use is "not found", the
    same as one that doesn't exist, so a token can't decide (or probe) other workspaces."""
    row = session.get(Proposal, proposal_id, with_for_update=True)
    if row is None or not can_access(session, row.workspace_id, actor):
        raise _err("E_PROPOSAL_NOT_FOUND", f"No proposal {proposal_id}")
    now = datetime.now(UTC)
    if (
        row.status in (ProposalStatus.PENDING.value, ProposalStatus.APPROVED.value)
        and row.expires_at
        and row.expires_at < now
    ):
        row.status = ProposalStatus.EXPIRED.value
        audit.record(
            session,
            Actor(kind="system", id="expiry"),
            "proposal.expire",
            target=row.id,
            reason="Past its expiry time",
            workspace_id=row.workspace_id,
        )
    return row


def _require_approver(session: Session, row: Proposal, actor: Actor) -> None:
    try:
        require_role(session, row.workspace_id, actor, APPROVER_ROLES)
    except AccessError as exc:
        if exc.problems[0].code == "H_HUMAN_REQUIRED":
            raise _err(
                "H_APPROVAL_REQUIRED",
                f"{actor.kind}s can't approve proposals; a person must.",
                hint=f"Ask an approver to review {row.id} on the Approvals page.",
            ) from None
        raise DecisionError(exc.problems) from None
    if row.created_by == f"user:{actor.id}":
        raise _err("E_SELF_APPROVAL", "You can't approve your own proposal.")


def _decide(row: Proposal, status: ProposalStatus, actor: Actor, note: str | None) -> None:
    """Record a decision on the row itself, so the proposal carries who decided and why."""
    row.status = status.value
    # decided_by is canonical (kind:id, like the audit log's actor); approved_by is the same
    # decider in its old form, kept for compatibility and set on reject too.
    row.decided_by = f"{actor.kind}:{actor.id}"
    row.approved_by = approved_by_from_decider(row.decided_by)
    row.decision_note = note
    row.decided_at = datetime.now(UTC)


def approve(
    session: Session, proposal_id: str, actor: Actor, note: str | None = None
) -> ProposalOut:
    row = _load(session, proposal_id, actor)
    if row.status != ProposalStatus.PENDING.value:
        raise _err("E_PROPOSAL_STATE", f"Proposal is {row.status}, not pending.")
    _require_approver(session, row, actor)
    # evidence again (D190): a proposal created before the gate, or whose fit has since
    # been found unconverged or superseded, can't be approved on it
    _check_caps(
        session,
        row.workspace_id,
        _payload_adapter.validate_python(row.payload),
        exclude=row.id,
        evidence=list(row.evidence_run_ids or []),
    )
    _decide(row, ProposalStatus.APPROVED, actor, note)
    audit.record(
        session,
        actor,
        "proposal.approve",
        target=row.id,
        reason=note,
        workspace_id=row.workspace_id,
    )
    return to_out(row, session)


def reject(
    session: Session, proposal_id: str, actor: Actor, note: str | None = None
) -> ProposalOut:
    row = _load(session, proposal_id, actor)
    if row.status != ProposalStatus.PENDING.value:
        raise _err("E_PROPOSAL_STATE", f"Proposal is {row.status}, not pending.")
    _require_approver(session, row, actor)
    _decide(row, ProposalStatus.REJECTED, actor, note)
    audit.record(
        session, actor, "proposal.reject", target=row.id, reason=note, workspace_id=row.workspace_id
    )
    return to_out(row, session)


def apply(session: Session, proposal_id: str, actor: Actor, *, dry_run: bool = False) -> dict:
    """Carry out an approved proposal. Locks the workspace so concurrent applies can't jointly break caps."""
    row = _load(session, proposal_id, actor)
    if row.status != ProposalStatus.APPROVED.value:
        raise _err(
            "E_PROPOSAL_STATE", f"Only approved proposals can be applied; this one is {row.status}."
        )
    if to_out(row).decided_by != "system:auto-approve":
        _require_approver(session, row, actor)
    session.get(Workspace, row.workspace_id, with_for_update=True)
    payload = _payload_adapter.validate_python(row.payload)
    _check_caps(
        session,
        row.workspace_id,
        payload,
        exclude=row.id,
        evidence=list(row.evidence_run_ids or []),
    )
    import caliper.experiments  # noqa: F401 - registers the test appliers

    applier = APPLIERS.get(row.type)
    if applier is None:
        raise _err("E_NO_APPLIER", f"Nothing can apply {row.type} proposals yet.")
    record = applier(session, row, dry_run)
    if not dry_run:
        if isinstance(payload, BudgetChange):
            for c in payload.changes:
                set_budget(
                    session,
                    row.workspace_id,
                    c.channel,
                    c.proposed_daily,
                    payload.effective_from,
                    source=f"proposal:{row.id}",
                )
        row.status = ProposalStatus.APPLIED.value
        row.applied_at = datetime.now(UTC)
        audit.record(
            session,
            actor,
            "proposal.apply",
            target=row.id,
            payload=record,
            workspace_id=row.workspace_id,
        )
    return record


def expire_superseded(session: Session, workspace_id: str, new_run_id: str) -> int:
    """A newer model run makes pending and approved-but-unapplied proposals stale."""
    res = session.execute(
        update(Proposal)
        .where(
            Proposal.workspace_id == workspace_id,
            Proposal.status.in_([ProposalStatus.PENDING.value, ProposalStatus.APPROVED.value]),
        )
        .values(status=ProposalStatus.EXPIRED.value)
        .returning(Proposal.id)
    )
    ids = [r[0] for r in res]
    if ids:
        audit.record(
            session,
            Actor(kind="system", id="expiry"),
            "proposal.expire",
            target=",".join(ids),
            reason=f"Superseded by run {new_run_id}",
            run_ids=[new_run_id],
            workspace_id=workspace_id,
        )
    return len(ids)


def get_proposal(session: Session, proposal_id: str, actor: Actor) -> ProposalOut:
    """One proposal, if the actor can use its workspace; otherwise E_PROPOSAL_NOT_FOUND."""
    row = session.get(Proposal, proposal_id)
    if row is None or not can_access(session, row.workspace_id, actor):
        raise _err("E_PROPOSAL_NOT_FOUND", f"No proposal {proposal_id}")
    return to_out(row, session)


def list_proposals(
    session: Session, workspace_id: str | None = None, status: str | None = None, limit: int = 50
) -> list[ProposalOut]:
    q = select(Proposal).order_by(Proposal.created_at.desc()).limit(limit)
    if workspace_id:
        q = q.where(Proposal.workspace_id == workspace_id)
    if status:
        q = q.where(Proposal.status == status)
    return [to_out(p, session) for p in session.scalars(q)]

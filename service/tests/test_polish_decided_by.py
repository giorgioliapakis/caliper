"""decided_by is the canonical decider (kind:id, like the audit log's actor); approved_by
is the same decider in its old form (a person's bare email, system:auto-approve as is).
Both always agree, for approve and reject, through the decisions module, the API and
MCP, and on old rows that hold only one of them."""

import asyncio
import uuid

import pytest
from sqlalchemy import select, text

from caliper import decisions
from caliper.auth import scoped
from caliper.contracts import Actor
from caliper.contracts.proposal import (
    BudgetChange,
    ChannelBudget,
    ProposalIn,
    ProposalOut,
    approved_by_from_decider,
    decider_from_approved_by,
)
from caliper.db.models import AuditLog, Proposal

pytestmark = pytest.mark.db

AGENT = scoped(Actor(kind="agent", id="modelling-agent"), "ws_test")
APPROVER = Actor(kind="user", id="approver@example.com")


def _proposal(proposed: float) -> ProposalIn:
    return ProposalIn(
        payload=BudgetChange(
            changes=[ChannelBudget(channel="meta", current_daily=1000.0, proposed_daily=proposed)],
            effective_from="2026-11-02",
        ),
        evidence_run_ids=["fit_x"],
        reason="Meta is below its saturation point.",
    )


def _consistent(p: ProposalOut, decider: str) -> None:
    assert p.decided_by == decider
    assert p.approved_by == approved_by_from_decider(decider)
    assert decider_from_approved_by(p.approved_by) == p.decided_by


@pytest.mark.parametrize("verb", ["approve", "reject"])
def test_approve_and_reject_name_the_same_decider(session, workspace, verb):
    p = decisions.create(session, workspace, AGENT, _proposal(1050.0))
    out = getattr(decisions, verb)(session, p.id, APPROVER, note="From the polish test")
    _consistent(out, "user:approver@example.com")
    assert out.approved_by == "approver@example.com"  # the old form, unchanged
    # The audit log's actor is the same kind:id as decided_by.
    entry = session.scalar(
        select(AuditLog).where(AuditLog.target == p.id, AuditLog.action == f"proposal.{verb}")
    )
    assert f"{entry.actor_kind}:{entry.actor_id}" == out.decided_by
    # Read back, through the module the API and MCP both use.
    again = decisions.get_proposal(session, p.id, APPROVER)
    assert (again.decided_by, again.approved_by) == (out.decided_by, out.approved_by)
    row = session.get(Proposal, p.id)
    assert (row.decided_by, row.approved_by) == (out.decided_by, out.approved_by)


def test_pending_proposals_have_neither(session, workspace):
    p = decisions.create(session, workspace, AGENT, _proposal(1040.0))
    assert p.decided_by is None and p.approved_by is None


def test_old_rows_still_read(session, workspace):
    """A row from before migration 0004 holds only approved_by; a row written with only
    decided_by has no approved_by. Each reads with both fields filled and in agreement."""
    a = decisions.create(session, workspace, AGENT, _proposal(1030.0))
    b = decisions.create(session, workspace, AGENT, _proposal(1020.0))
    c = decisions.create(session, workspace, AGENT, _proposal(1010.0))
    session.execute(
        text(
            "update app.proposals set status = 'approved', decided_by = null, approved_by = :who "
            "where id = :id"
        ),
        {"id": a.id, "who": "approver@example.com"},
    )
    session.execute(
        text(
            "update app.proposals set status = 'approved', decided_by = null, approved_by = :who "
            "where id = :id"
        ),
        {"id": b.id, "who": "system:auto-approve"},
    )
    session.execute(
        text(
            "update app.proposals set status = 'rejected', decided_by = :who, approved_by = null "
            "where id = :id"
        ),
        {"id": c.id, "who": "user:approver@example.com"},
    )
    session.expire_all()
    by_id = {p.id: p for p in decisions.list_proposals(session, workspace, None)}
    _consistent(by_id[a.id], "user:approver@example.com")
    _consistent(by_id[b.id], "system:auto-approve")
    assert by_id[b.id].approved_by == "system:auto-approve"
    _consistent(by_id[c.id], "user:approver@example.com")


def test_contract_documents_both_fields():
    props = ProposalOut.model_json_schema()["properties"]
    assert props["approved_by"].get("deprecated") is True
    assert "decided_by" in props["approved_by"]["description"]
    assert "kind:id" in props["decided_by"]["description"]


def test_api_and_mcp_return_both_in_agreement(db_engine, monkeypatch):
    from service_testkit import agent_token, member_client

    from caliper.db import session_scope
    from caliper.demo_seed import reset, seed

    wid = f"ws_polish_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        seed(s, wid)
    try:
        c = member_client(wid)
        items = c.get(f"/api/workspaces/{wid}/proposals").json()["data"]
        decided = [p for p in items if p["decided_by"]]
        assert {p["status"] for p in decided} >= {"approved", "rejected"}
        for p in items:
            if p["decided_by"] is None:
                assert p["approved_by"] is None
            else:
                assert p["approved_by"] == approved_by_from_decider(p["decided_by"])
        pending = next(p for p in items if p["status"] == "pending")
        r = c.post(f"/api/proposals/{pending['id']}/reject", params={"note": "Line one\nLine two"})
        assert r.status_code == 200, r.text
        out = r.json()["data"]
        assert out["decided_by"] == "user:owner@example.com"
        assert out["approved_by"] == "owner@example.com"
        assert out["decision_note"] == "Line one\nLine two"

        monkeypatch.setenv("CALIPER_TOKEN", agent_token(wid))
        from caliper.mcp import server

        result = asyncio.run(server.call_tool("proposal_status", {"workspace": wid}))
        listed = result.structured_content["data"]
        mine = next(p for p in listed if p["id"] == pending["id"])
        assert (mine["decided_by"], mine["approved_by"]) == (out["decided_by"], out["approved_by"])
    finally:
        with session_scope(db_engine) as s:
            reset(s, wid)


def test_approved_by_keeps_the_form_it_had_before_decided_by():
    """approved_by was the actor's bare id for every decider but auto-approval; only people
    and auto-approval decide, so a bare id maps back to a person."""
    assert approved_by_from_decider("user:a@example.com") == "a@example.com"
    assert approved_by_from_decider("system:auto-approve") == "system:auto-approve"
    assert approved_by_from_decider("schedule:nightly") == "nightly"  # as before (actor.id)
    assert decider_from_approved_by("a@example.com") == "user:a@example.com"
    assert decider_from_approved_by("system:auto-approve") == "system:auto-approve"

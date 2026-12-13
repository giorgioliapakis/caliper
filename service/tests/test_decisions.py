from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import select

from caliper import decisions
from caliper.auth import scoped
from caliper.config import SafetyCaps
from caliper.contracts import Actor, Diagnostics, EngineInfo, Estimate, RunKind, RunResult, RunStatus
from caliper.contracts.proposal import (
    BudgetChange,
    ChannelBudget,
    DesignInputs,
    ExpectedImpact,
    LaunchTest,
    ProposalIn,
)
from caliper.db.models import AuditLog, Proposal, Workspace
from caliper.decisions import DecisionError
from caliper.manifest import build_manifest, result_hash
from caliper.runs.store import save_result

pytestmark = pytest.mark.db

# Agents act through a token issued for the workspace (D100); `scoped` stands in for it.
AGENT = scoped(Actor(kind="agent", id="modelling-agent"), "ws_test")
APPROVER = Actor(kind="user", id="approver@example.com")
ANALYST = Actor(kind="user", id="analyst@example.com")
DAY = date(2026, 11, 2)


def budget(
    current=1000.0, proposed=1080.0, channel="meta", impact=None, effective=DAY, evidence=("fit_x",)
):
    return ProposalIn(
        payload=BudgetChange(
            changes=[
                ChannelBudget(channel=channel, current_daily=current, proposed_daily=proposed)
            ],
            effective_from=effective,
        ),
        expected_impact=impact,
        evidence_run_ids=list(evidence),
        reason="Meta is below its saturation point.",
    )


def codes(exc):
    return [p.code for p in exc.value.problems]


def _set_policy(session, ws, **kw):
    row = session.get(Workspace, ws)
    row.settings = {
        **row.settings,
        "safety": SafetyCaps(**{**row.settings["safety"], **kw}).model_dump(),
    }


def _record_run(session, ws, kind, outputs, params=None):
    m = build_manifest(
        kind,
        EngineInfo(name="test", version="1"),
        Actor(kind="system", id="t"),
        params=params or {},
    )
    m = m.model_copy(update={"status": RunStatus.SUCCEEDED})
    est = [Estimate(metric=k, estimate=v[0], ci_low=v[1], ci_high=v[2]) for k, v in outputs.items()]
    save_result(
        session,
        RunResult(
            manifest=m,
            diagnostics=Diagnostics(converged=True),
            estimates=est,
            result_hash=result_hash(est),
        ),
        workspace_id=ws,
    )
    return m.run_id


def test_agent_creates_and_human_approves(session, workspace):
    p = decisions.create(session, workspace, AGENT, budget())
    assert p.status == "pending"
    with pytest.raises(DecisionError) as exc:
        decisions.approve(session, p.id, AGENT)
    assert codes(exc) == ["H_APPROVAL_REQUIRED"]
    with pytest.raises(DecisionError) as exc:
        decisions.approve(session, p.id, ANALYST)
    assert codes(exc) == ["E_FORBIDDEN"]
    assert decisions.approve(session, p.id, APPROVER).status == "approved"
    actions = session.scalars(select(AuditLog.action).where(AuditLog.target == p.id)).all()
    assert actions == ["proposal.create", "proposal.approve"]


def test_create_is_idempotent(session, workspace):
    assert (
        decisions.create(session, workspace, AGENT, budget()).id
        == decisions.create(session, workspace, AGENT, budget()).id
    )


def test_dry_run_writes_nothing(session, workspace):
    assert decisions.create(session, workspace, AGENT, budget(), dry_run=True) is None
    assert decisions.list_proposals(session, workspace) == []


def test_caps_use_the_ledger_not_the_proposers_baseline(session, workspace):
    # Review finding: claiming a big current budget made a huge target look small.
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, budget(current=10_000.0, proposed=10_500.0))
    assert "E_STALE_BASELINE" in codes(exc) and "E_CAP_CHANNEL_CHANGE" in codes(exc)


def test_no_baseline_needs_a_human(session, workspace):
    with pytest.raises(DecisionError) as exc:
        decisions.create(
            session, workspace, AGENT, budget(channel="tiktok", current=100, proposed=105)
        )
    assert codes(exc) == ["H_NO_BASELINE"]


@pytest.mark.parametrize(
    "prop,code",
    [
        (budget(proposed=1200.0), "E_CAP_CHANNEL_CHANGE"),
        (budget(channel="brand_search", current=500.0, proposed=520.0), "E_CAP_PROTECTED_CHANNEL"),
    ],
)
def test_caps_block_creation(session, workspace, prop, code):
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, prop)
    assert code in codes(exc)


def test_caps_are_cumulative_across_proposals(session, workspace):
    # Review finding: several individually compliant changes could exceed the weekly cap.
    # Weekly cap 8% of the 2,500/day total. Each step alone moves ~4%; together 210/2500 = 8.4%.
    _set_policy(session, workspace, max_weekly_change_pct_total=8)
    p1 = decisions.create(session, workspace, AGENT, budget(proposed=1100.0, effective=DAY))
    decisions.approve(session, p1.id, APPROVER)
    p2 = budget(current=1100.0, proposed=1210.0, effective=DAY + timedelta(days=1))
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, p2)
    assert "E_CAP_TOTAL_CHANGE" in codes(exc)
    with pytest.raises(DecisionError) as exc:  # same channel, same day as an approved change
        decisions.create(
            session, workspace, AGENT, budget(current=1000.0, proposed=1050.0, effective=DAY)
        )
    assert "E_CONFLICTING_CHANGE" in codes(exc) or "E_STALE_BASELINE" in codes(exc)


def test_holdout_risk_comes_from_the_design_run(session, workspace):
    def test_prop(run_id):
        return ProposalIn(
            payload=LaunchTest(
                experiment_id="e1",
                channel="meta",
                treatment_geos=["US-CA"],
                start_date=DAY,
                end_date=DAY + timedelta(days=28),
                design_run_id=run_id,
            ),
            reason="t",
        )

    # Design runs record what they designed; the proposal must match it (D101).
    designed = DesignInputs.from_launch(test_prop("unused").payload).as_params()
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, test_prop("design_missing"))
    assert codes(exc) == ["E_NO_DESIGN_EVIDENCE"]
    risky = _record_run(
        session, workspace, RunKind.DESIGN, {"revenue_at_risk_pct": (7.0, 6.0, 8.0)}, designed
    )
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, test_prop(risky))
    assert codes(exc) == ["E_CAP_HOLDOUT_REVENUE"]
    ok = _record_run(
        session, workspace, RunKind.DESIGN, {"revenue_at_risk_pct": (2.0, 1.5, 2.5)}, designed
    )
    assert decisions.create(session, workspace, AGENT, test_prop(ok)).status == "pending"


def test_missing_safety_policy_blocks_writes(session, workspace):
    row = session.get(Workspace, workspace)
    row.settings = {}
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, budget())
    assert codes(exc) == ["E_NO_SAFETY_POLICY"]


def test_no_self_approval(session, workspace):
    p = decisions.create(session, workspace, APPROVER, budget())
    with pytest.raises(DecisionError) as exc:
        decisions.approve(session, p.id, APPROVER)
    assert codes(exc) == ["E_SELF_APPROVAL"]


def test_new_fit_expires_pending_and_approved(session, workspace):
    pending = decisions.create(session, workspace, AGENT, budget())
    approved = decisions.create(
        session, workspace, AGENT, budget(channel="google", proposed=1050.0)
    )
    decisions.approve(session, approved.id, APPROVER)
    _record_run(session, workspace, RunKind.FIT, {"roi": (1.0, 0.5, 1.5)})
    for pid in (pending.id, approved.id):
        assert session.get(Proposal, pid).status == "expired"


def test_expiry_enforced_at_apply(session, workspace):
    p = decisions.create(session, workspace, AGENT, budget())
    decisions.approve(session, p.id, APPROVER)
    session.get(Proposal, p.id).expires_at = datetime.now(UTC) - timedelta(seconds=1)
    with pytest.raises(DecisionError) as exc:
        decisions.apply(session, p.id, APPROVER)
    assert codes(exc) == ["E_PROPOSAL_STATE"]


def test_auto_approve_ignores_agent_supplied_impact(session, workspace):
    # Review finding: probability 1 and downside 0 from the agent auto-approved with no evidence.
    _set_policy(session, workspace, auto_approve=True)
    fake = ExpectedImpact(
        kpi_delta=1e9, ci_low=1, ci_high=2e9, prob_improvement=1.0, downside=0, horizon_days=28
    )
    assert decisions.create(session, workspace, AGENT, budget(impact=fake)).status == "pending"


def test_auto_approve_with_verified_analysis_run(session, workspace):
    _set_policy(session, workspace, auto_approve=True)
    prop = budget(proposed=1060.0)
    ph = decisions.payload_hash(prop.payload)
    weak = _record_run(
        session,
        workspace,
        RunKind.ANALYSIS,
        {"prob_improvement": (0.7, 0.7, 0.7), "kpi_delta": (100, -50, 250)},
        {"proposal_payload_hash": ph},
    )
    assert (
        decisions.create(
            session, workspace, AGENT, prop.model_copy(update={"evidence_run_ids": ["fit_x", weak]})
        ).status
        == "pending"
    )
    other = budget(proposed=1070.0)
    strong_wrong_payload = _record_run(
        session,
        workspace,
        RunKind.ANALYSIS,
        {"prob_improvement": (0.97, 0.97, 0.97), "kpi_delta": (300, 20, 600)},
        {"proposal_payload_hash": "not-this-one"},
    )
    assert (
        decisions.create(
            session,
            workspace,
            AGENT,
            other.model_copy(update={"evidence_run_ids": ["fit_x", strong_wrong_payload]}),
        ).status
        == "pending"
    )
    strong = _record_run(
        session,
        workspace,
        RunKind.ANALYSIS,
        {"prob_improvement": (0.97, 0.97, 0.97), "kpi_delta": (300, 20, 600)},
        {"proposal_payload_hash": decisions.payload_hash(other.payload)},
    )
    p = decisions.create(
        session,
        workspace,
        scoped(Actor(kind="agent", id="other-agent"), workspace),
        other.model_copy(update={"evidence_run_ids": ["fit_x", strong]}),
    )
    assert p.status == "approved" and p.approved_by == "system:auto-approve"
    assert p.decided_by == "system:auto-approve"
    assert p.decision_note and p.decision_note.startswith("Auto-approved")


def test_apply_writes_the_ledger(session, workspace):
    p = decisions.create(session, workspace, AGENT, budget())
    with pytest.raises(DecisionError) as exc:
        decisions.apply(session, p.id, APPROVER)
    assert codes(exc) == ["E_PROPOSAL_STATE"]
    decisions.approve(session, p.id, APPROVER)
    calls = []
    decisions.APPLIERS["budget_change"] = lambda s, row, dry: calls.append(dry) or {"dry_run": dry}
    try:
        assert decisions.apply(session, p.id, APPROVER, dry_run=True)["dry_run"] is True
        decisions.apply(session, p.id, APPROVER)
    finally:
        decisions.APPLIERS.pop("budget_change")
    assert calls == [True, False]
    assert decisions.list_proposals(session, workspace)[0].status == "applied"
    nxt = budget(current=1080.0, proposed=1100.0, effective=DAY + timedelta(days=1))
    assert (
        decisions.create(session, workspace, AGENT, nxt).status == "pending"
    )  # ledger now says 1080

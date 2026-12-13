"""Hard caps, checked against authoritative state, never the proposer's numbers.

Budgets come from the ledger (`app.channel_budgets`) plus approved changes not
yet applied (reservations). Daily caps compare a channel's new budget with its
budget the day before it takes effect; the weekly cap compares the total budget
moved against the budget seven days earlier, across every planned change.
Holdout risk comes from a design run in the same workspace whose recorded design
inputs (channel, regions, dates, treatment) hash exactly to the proposal's (D101).
"""

from __future__ import annotations

from datetime import date, timedelta

from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.orm import Session

from caliper.config import SafetyCaps
from caliper.contracts import Problem
from caliper.contracts.proposal import BudgetChange, DesignInputs, LaunchTest, Payload
from caliper.db.models import ChannelBudget, Proposal, Run, RunOutput

TOL = 1e-6
_payload = TypeAdapter(Payload)


def _events(
    session: Session, workspace_id: str, exclude: str | None
) -> dict[str, list[tuple[date, float, str]]]:
    """Per channel, (effective_from, budget, source) from the ledger and approved-but-unapplied
    proposals, oldest first. `source` is the ledger row's source or `proposal:<id>`."""
    events: dict[str, list[tuple[date, float, str]]] = {}
    for b in session.scalars(
        select(ChannelBudget)
        .where(ChannelBudget.workspace_id == workspace_id)
        .order_by(ChannelBudget.effective_from, ChannelBudget.id)
    ):
        events.setdefault(b.channel, []).append((b.effective_from, b.daily_budget, b.source))
    q = select(Proposal).where(
        Proposal.workspace_id == workspace_id,
        Proposal.status == "approved",
        Proposal.type == "budget_change",
    )
    for p in session.scalars(q.order_by(Proposal.created_at, Proposal.id)):
        if p.id == exclude:
            continue
        bc = _payload.validate_python(p.payload)
        for c in bc.changes:
            events.setdefault(c.channel, []).append(
                (bc.effective_from, c.proposed_daily, f"proposal:{p.id}")
            )
    for ev in events.values():
        ev.sort(key=lambda e: e[0])
    return events


def _timeline(
    session: Session, workspace_id: str, exclude: str | None
) -> dict[str, list[tuple[date, float]]]:
    """Per channel, (effective_from, budget) events from the ledger and approved-but-unapplied proposals."""
    return {
        ch: [(eff, b) for eff, b, _ in ev]
        for ch, ev in _events(session, workspace_id, exclude).items()
    }


def budgets_on(session: Session, workspace_id: str, day: date) -> dict:
    """Each channel's daily budget in effect on `day`, exactly as the caps read it (the
    ledger plus approved changes not yet applied), and the changes scheduled after it.

    A proposal's `current_daily` must equal `daily` here on the day before its
    `effective_from` (else E_STALE_BASELINE)."""
    channels, upcoming = [], []
    for ch, ev in sorted(_events(session, workspace_id, None).items()):
        now = None
        for eff, b, src in ev:
            if eff <= day:
                now = (eff, b, src)
            else:
                upcoming.append(
                    {"channel": ch, "daily": b, "effective_from": eff.isoformat(), "source": src}
                )
        if now is not None:
            channels.append(
                {
                    "channel": ch,
                    "daily": now[1],
                    "effective_from": now[0].isoformat(),
                    "source": now[2],
                }
            )
    upcoming.sort(key=lambda u: (u["effective_from"], u["channel"]))
    return {"on": day.isoformat(), "channels": channels, "upcoming": upcoming}


def _budget_at(events: list[tuple[date, float]], day: date) -> float | None:
    value = None
    for eff, b in events:
        if eff <= day:
            value = b
    return value


def check(
    session: Session,
    workspace_id: str,
    payload: Payload,
    caps: SafetyCaps,
    exclude_proposal_id: str | None = None,
) -> list[Problem]:
    """Every cap the payload breaks, given current state. Empty means within caps."""
    problems: list[Problem] = []
    if isinstance(payload, BudgetChange):
        tl = _timeline(session, workspace_id, exclude_proposal_id)
        day_before = payload.effective_from - timedelta(days=1)
        week_before = payload.effective_from - timedelta(days=7)
        for c in payload.changes:
            ev = tl.get(c.channel, [])
            base = _budget_at(ev, day_before)
            if base is None:
                problems.append(
                    Problem(
                        code="H_NO_BASELINE",
                        message=f"No recorded budget for {c.channel}.",
                        hint="An admin records it with `caliper budgets set`, or a platform sync does.",
                    )
                )
                continue
            if abs(base - c.current_daily) > TOL * max(1.0, base):
                problems.append(
                    Problem(
                        code="E_STALE_BASELINE",
                        message=(
                            f"{c.channel}: proposal assumes {c.current_daily:g}/day but the "
                            f"ledger says {base:g}/day on {day_before}."
                        ),
                        hint="Rebuild the proposal from current budgets.",
                    )
                )
            if any(eff == payload.effective_from for eff, _ in ev):
                problems.append(
                    Problem(
                        code="E_CONFLICTING_CHANGE",
                        message=f"{c.channel} already has a change taking effect {payload.effective_from}.",
                    )
                )
            if c.channel in caps.protected_channels and abs(c.proposed_daily - base) > TOL:
                problems.append(
                    Problem(
                        code="E_CAP_PROTECTED_CHANNEL",
                        message=f"{c.channel} is protected; its budget can't change.",
                        hint="Remove it, or ask an admin to change the safety policy.",
                    )
                )
            pct = (
                100.0 * (c.proposed_daily - base) / base
                if base > 0
                else (0.0 if c.proposed_daily == 0 else float("inf"))
            )
            if abs(pct) > caps.max_daily_change_pct_per_channel + TOL:
                problems.append(
                    Problem(
                        code="E_CAP_CHANNEL_CHANGE",
                        message=(
                            f"{c.channel}: {pct:+.1f}% exceeds the "
                            f"{caps.max_daily_change_pct_per_channel:g}% per-channel daily cap."
                        ),
                        hint="Split it into smaller steps on different days.",
                    )
                )
        proposed = {c.channel: c.proposed_daily for c in payload.changes}
        base_total = moved = 0.0
        for ch, ev in tl.items():
            b0 = _budget_at(ev, week_before)
            if b0 is None:
                continue
            b1 = proposed.get(ch, _budget_at(ev, payload.effective_from))
            base_total += b0
            moved += abs((b1 or 0.0) - b0)
        if base_total > 0 and 100.0 * moved / base_total > caps.max_weekly_change_pct_total + TOL:
            problems.append(
                Problem(
                    code="E_CAP_TOTAL_CHANGE",
                    message=(
                        f"Budget moved over the 7 days to {payload.effective_from} would be "
                        f"{100 * moved / base_total:.1f}% of spend, above the "
                        f"{caps.max_weekly_change_pct_total:g}% weekly cap."
                    ),
                    hint="Stage the change over more weeks.",
                )
            )
    if isinstance(payload, LaunchTest):
        if payload.channel in caps.protected_channels:
            problems.append(
                Problem(
                    code="E_CAP_PROTECTED_CHANNEL",
                    message=f"{payload.channel} is protected; it can't be held out.",
                )
            )
        risk, mismatch = _design_risk(session, workspace_id, payload)
        if mismatch is not None:
            problems.append(mismatch)
        elif risk is None:
            problems.append(
                Problem(
                    code="E_NO_DESIGN_EVIDENCE",
                    message=(
                        f"No succeeded design run {payload.design_run_id} with a revenue at "
                        "risk in this workspace."
                    ),
                    hint="Design the test with `caliper design` first. For a KPI that isn't "
                    "revenue, set kpi.revenue_per_kpi in the data manifest: until then the "
                    "revenue at risk is unknown and nothing launches.",
                )
            )
        elif risk > caps.max_holdout_revenue_pct + TOL:
            problems.append(
                Problem(
                    code="E_CAP_HOLDOUT_REVENUE",
                    message=(
                        f"The test puts {risk:.1f}% of revenue at risk, above the "
                        f"{caps.max_holdout_revenue_pct:g}% cap."
                    ),
                    hint="Fewer treatment regions, a shorter test, or a scale-down instead of a holdout.",
                )
            )
    return problems


def _design_risk(
    session: Session, workspace_id: str, payload: LaunchTest
) -> tuple[float | None, Problem | None]:
    """Revenue at risk from the design run the proposal cites, if that run designed exactly
    this test: same workspace, and recorded design inputs whose hash equals the proposal's.
    A run in another workspace is treated as missing, so it can't be probed."""
    run = session.get(Run, payload.design_run_id)
    if (
        run is None
        or run.workspace_id != workspace_id
        or run.kind != "design"
        or run.status != "succeeded"
    ):
        return None, None
    params = (run.manifest or {}).get("params") or {}
    wanted = DesignInputs.from_launch(payload)
    recorded_hash = params.get("design_inputs_hash")
    if recorded_hash != wanted.inputs_hash():
        recorded = params.get("design_inputs") or {}
        mine = wanted.model_dump(mode="json")
        differs = [k for k in mine if recorded.get(k) != mine[k]] if recorded else []
        what = (
            f"its {', '.join(differs)} differ{'s' if len(differs) == 1 else ''} from the proposal's"
            if differs
            else (
                "it recorded no design inputs"
                if recorded_hash is None
                else "its recorded design inputs don't match their hash"
            )
        )
        return None, Problem(
            code="E_DESIGN_MISMATCH",
            message=f"Design run {run.id} didn't design this test: {what}.",
            hint=(
                "Design exactly this test (channel, treatment_geos, start_date, end_date, "
                "treatment_type) with `caliper design`, and cite that run."
            ),
        )
    risk = session.scalar(
        select(RunOutput.estimate).where(
            RunOutput.run_id == run.id, RunOutput.metric == "revenue_at_risk_pct"
        )
    )
    return risk, None

"""Daily monitoring of a running test (D414).

Each day of the test the platform has reported (up to yesterday) is read once:
- leak: the channel's campaigns that exclude the test regions still deliver there,
  above `leak_share` of the usual spend in those regions;
- campaign_missing_exclusions: a campaign on the channel (often created after launch)
  doesn't exclude every test region;
- mid_test_edit: a campaign's budget or bid strategy differs from the audit's, or it
  excludes a region the test compares against that it didn't at the audit;
- delivery_drop: the control regions get less than `drop_share` of their usual spend;
- treatment_off_target: a scale test's regions get less than `scale_share` of the
  designed change in spend.

A leak counts spend or impressions, whichever is the larger share of usual. Platforms
fill in late delivery, so the last `recheck_days` reported days are read again each
morning and their rows replaced.

Every finding has a stable id, so the same problem seen on several days is one alert.
A new finding is recorded in the audit log (`experiment.alert`) and, with an agent or
schedule token, becomes a `test_fix` proposal a person approves: the change list the
company's agent applies. A finding an operator's run saw first gets its proposal on
the next agent run. Nothing is written to the ad account.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from caliper import audit as audit_log
from caliper.contracts import Actor
from caliper.contracts.experiment import (
    Change,
    ChangeAction,
    ExperimentStatus,
    Finding,
    FindingKind,
    MonitorDay,
)
from caliper.db.models import TestMonitoringDaily
from caliper.guard.audit import baseline, fix_list, propose_fix
from caliper.guard.clients import CampaignInfo, DeliveryRow
from caliper.guard.context import GuardContext, guard_context
from caliper.guard.errors import GuardError

#: The worst finding names the day.
SEVERITY = [
    FindingKind.LEAK,
    FindingKind.CAMPAIGN_MISSING_EXCLUSIONS,
    FindingKind.DELIVERY_DROP,
    FindingKind.TREATMENT_OFF_TARGET,
    FindingKind.MID_TEST_EDIT,
]
FIX_KIND = {
    FindingKind.LEAK: "stop_holdout_delivery",
    FindingKind.CAMPAIGN_MISSING_EXCLUSIONS: "add_geo_exclusions",
    FindingKind.MID_TEST_EDIT: "revert_edit",
    FindingKind.DELIVERY_DROP: "check_delivery",
    FindingKind.TREATMENT_OFF_TARGET: "check_treatment",
}


def _days_to_check(session: Session, ctx: GuardContext, yesterday: date) -> list[date]:
    i = ctx.td.inputs
    last = session.scalar(
        select(TestMonitoringDaily.day)
        .where(
            TestMonitoringDaily.experiment_id == ctx.row.id,
            TestMonitoringDaily.platform == ctx.platform,
        )
        .order_by(TestMonitoringDaily.day.desc())
        .limit(1)
    )
    # the last few reported days again: late delivery can turn a quiet day into a leak
    again = timedelta(days=ctx.guard.recheck_days)
    start = max(i.start_date, last + timedelta(days=1) - again) if last else i.start_date
    end = min(yesterday, i.end_date)
    return [start + timedelta(days=k) for k in range((end - start).days + 1)]


def _day_findings(
    ctx: GuardContext,
    day: date,
    rows: list[DeliveryRow],
    campaigns: list[CampaignInfo],
    base: dict[str, Any],
) -> tuple[list[Finding], float, float, float | None]:
    p, ch = ctx.platform, ctx.channel
    mine = {c.id: c for c in ctx.test_campaigns(campaigns)}
    holdout = ctx.td.inputs.treatment_type == "geo_holdout"
    in_t = [r for r in rows if r.campaign_id in mine and r.geo in ctx.treatment]
    in_c = [r for r in rows if r.campaign_id in mine and r.geo in ctx.control]
    t_spend = sum(r.spend for r in in_t)
    t_imps = sum(r.impressions for r in in_t)
    c_spend = sum(r.spend for r in in_c)
    usual_t = base.get("treatment_daily_spend") or 0.0
    usual_ti = base.get("treatment_daily_impressions") or 0.0
    usual_c = base.get("control_daily_spend") or 0.0
    ratio = t_spend / usual_t if usual_t > 0 else None
    findings: list[Finding] = []

    def add(kind: FindingKind, fid: str, message: str, **kw: Any) -> None:
        findings.append(
            Finding(
                finding_id=fid,
                kind=kind,
                platform=p,
                first_seen=day,
                day=day,
                message=message,
                **kw,
            )
        )

    if holdout:
        # campaigns without every exclusion: a fix the agent can make
        missing = {cid: sorted(ctx.treatment - c.excluded) for cid, c in mine.items()}
        for cid, geos in sorted(missing.items()):
            if not geos:
                continue
            c = mine[cid]
            spent = sum(r.spend for r in in_t if r.campaign_id == cid)
            add(
                FindingKind.CAMPAIGN_MISSING_EXCLUSIONS,
                f"missing:{p}:{cid}",
                f"'{c.name}'"
                + (f" (created {c.created_on})" if c.created_on else "")
                + f" doesn't exclude {', '.join(geos)}"
                + (f": it spent {spent:,.2f} there on {day}." if spent else "."),
                campaigns=[cid],
                geos=geos,
                value=spent,
            )
        # campaigns that do exclude them but deliver anyway: a leak
        leak_rows = [r for r in in_t if not missing.get(r.campaign_id)]
        leaked = sum(r.spend for r in leak_rows)
        leaked_imps = sum(r.impressions for r in leak_rows)

        def share_of(x: float, usual: float) -> float:
            return x / usual if usual > 0 else (1.0 if x > 0 else 0.0)

        # impressions too: some delivery (bonus, make-goods, free placements) costs nothing
        share = max(share_of(leaked, usual_t), share_of(leaked_imps, usual_ti))
        if (leaked > 0 or leaked_imps > 0) and share > ctx.guard.leak_share:
            hit = [r for r in leak_rows if r.spend > 0 or r.impressions > 0]
            camps = sorted({r.campaign_id for r in hit})
            geos = sorted({r.geo for r in hit if r.geo})
            kinds = sorted({mine[c].type_label for c in camps})
            what = f"{leaked:,.2f}" if leaked > 0 else f"{leaked_imps:,.0f} impressions"
            add(
                FindingKind.LEAK,
                # the campaigns are part of the id: a new one leaking needs its own fix
                f"leak:{p}:{','.join(camps)}",
                f"{ch} delivered {what} ({share:.0%} of usual) in {len(geos)} excluded "
                f"test region(s) on {day}, through {len(camps)} campaign(s) that exclude them "
                f"({', '.join(kinds)}).",
                campaigns=camps,
                geos=geos,
                value=share,
            )
    else:
        # a scale test: the regions' spend should move by the designed multiplier
        m = ctx.td.spend_multiplier
        if usual_t > 0 and ratio is not None and m != 1.0:
            delivered = (ratio - 1.0) / (m - 1.0)  # 1: as designed; 0: unchanged
            if delivered < ctx.guard.scale_share:
                add(
                    FindingKind.TREATMENT_OFF_TARGET,
                    f"scale:{p}",
                    f"{ch} spent {ratio:.0%} of usual in the test regions on {day}; the test "
                    f"needs {m:.0%}. The spend change isn't live, or is only partly live, so "
                    "the test may measure too small a change.",
                    geos=sorted(ctx.treatment),
                    value=ratio,
                )
    if usual_c > 0 and c_spend < ctx.guard.drop_share * usual_c:
        add(
            FindingKind.DELIVERY_DROP,
            f"drop:{p}",
            f"{ch} spent {c_spend:,.2f} in the control regions on {day}, "
            f"{c_spend / usual_c:.0%} of usual: something stopped delivery (a disapproval, a "
            "budget, a payment). The test compares against these regions.",
            value=c_spend / usual_c,
        )
    before = base.get("settings") or {}
    for cid, c in sorted(mine.items()):
        old = before.get(cid)
        if old is None:
            continue
        diff = {k: (old.get(k), v) for k, v in c.settings.items() if old.get(k) != v}
        if diff:
            add(
                FindingKind.MID_TEST_EDIT,
                f"edit:{p}:{cid}",
                f"'{c.name}' was edited during the test: "
                + "; ".join(f"{k} {a} -> {b}" for k, (a, b) in diff.items())
                + ".",
                campaigns=[cid],
                value=None,
            )
    # targeting: a region the test compares against, excluded since the audit (a holdout's
    # own regions are excluded by the launch, so only its control regions count)
    watched = ctx.control if holdout else ctx.control | ctx.treatment
    was_excluded = base.get("excluded")
    for cid, c in sorted(mine.items()):
        if was_excluded is None or cid not in was_excluded:
            continue
        now = c.excluded_any if c.excluded_any is not None else c.excluded
        added = sorted((now & watched) - set(was_excluded[cid]))
        if added:
            add(
                FindingKind.MID_TEST_EDIT,
                f"targeting:{p}:{cid}:{','.join(added)}",
                f"'{c.name}' now excludes {', '.join(added)}, which the test compares "
                "against; it didn't at the audit.",
                campaigns=[cid],
                geos=added,
                value=None,
            )
    return findings, t_spend, t_imps, ratio


def _fix(ctx: GuardContext, f: Finding, mine: dict[str, CampaignInfo], today: date) -> dict:
    i = ctx.td.inputs
    p, ch = ctx.platform, ctx.channel
    changes: list[Change] = []
    notes = [f"For finding {f.finding_id}: {f.message}"]
    if today > i.end_date:
        # seen after the last day (delivery is reported a day late): nothing to fix now
        notes.append(
            f"The test's treatment ended on {i.end_date}, so there is nothing to change. End "
            f"the test (`caliper experiments end {ctx.row.id}`) and apply its reversal list; "
            "the readout reads these days as they were."
        )
    elif f.kind is FindingKind.CAMPAIGN_MISSING_EXCLUSIONS:
        changes.append(
            Change(
                change_id="c1",
                action=ChangeAction.EXCLUDE_GEOS,
                channel=ch,
                platform=p,
                campaigns=f.campaigns,
                # every test region, not only those seen: one finding id per campaign, so
                # its fix must still hold if more regions go missing later
                geos=sorted(ctx.treatment),
                effective_from=today,
                effective_to=i.end_date,
                detail=f"Exclude {', '.join(sorted(ctx.treatment))} from "
                f"{', '.join(repr(mine[c].name) for c in f.campaigns if c in mine)} now, "
                f"until {i.end_date}.",
            )
        )
    elif f.kind is FindingKind.LEAK:
        changes.append(
            Change(
                change_id="c1",
                action=ChangeAction.STOP_HOLDOUT_DELIVERY,
                channel=ch,
                platform=p,
                campaigns=f.campaigns,
                geos=sorted(ctx.treatment),  # every test region: the id is per campaign set
                effective_from=today,
                effective_to=i.end_date,
                detail="These campaigns exclude the test regions but still deliver there. "
                "Turn off audience or location expansion, or pause the campaigns in those "
                "regions. If the platform can't stop it, say so: the readout then reads a "
                "partial holdout.",
            )
        )
    elif f.kind is FindingKind.MID_TEST_EDIT and f.finding_id.startswith("targeting:"):
        restore = [g for g in f.geos if g in ctx.control]
        if restore:
            changes.append(
                Change(
                    change_id="c1",
                    action=ChangeAction.REMOVE_GEO_EXCLUSIONS,
                    channel=ch,
                    platform=p,
                    campaigns=f.campaigns,
                    geos=restore,
                    effective_from=today,
                    detail=f"Remove the exclusion of {', '.join(restore)} from "
                    f"{', '.join(repr(mine[c].name) for c in f.campaigns if c in mine)}: "
                    "the test compares against those regions.",
                )
            )
        if other := [g for g in f.geos if g not in ctx.control]:
            notes.append(
                f"{', '.join(other)} are test regions: removing their exclusion changes the "
                "treatment, which only a new design can do. The readout reads these days as "
                "they were."
            )
    elif f.kind is FindingKind.MID_TEST_EDIT:
        cid = f.campaigns[0]
        was = ((ctx.row.design or {}).get("guard_baseline") or {}).get("settings", {}).get(cid, {})
        changes.append(
            Change(
                change_id="c1",
                action=ChangeAction.REVERT_EDIT,
                channel=ch,
                platform=p,
                campaigns=[cid],
                effective_from=today,
                detail="Put the campaign's settings back as they were at launch: "
                + ", ".join(f"{k} {v}" for k, v in was.items() if v is not None)
                + ".",
            )
        )
    elif f.kind is FindingKind.TREATMENT_OFF_TARGET:
        notes.append(
            "No new change: check the launch's change list is live (region bid adjustments, "
            "region budgets) and the campaigns have the budget to spend it. The readout uses "
            "the spend change that happened, so a smaller one gives a wider interval."
        )
    else:
        notes.append(
            "No change to apply: find out why the channel stopped delivering (disapprovals, "
            "budgets, billing). The test's days without delivery will be read as they are."
        )
    return fix_list(ctx, changes, notes).model_dump(mode="json")


def _propose(
    session: Session, ctx: GuardContext, actor: Actor, f: Finding, change_list: dict
) -> str | None:
    """A test_fix proposal for a finding, or None when the actor can't propose."""
    return propose_fix(
        session,
        ctx,
        actor,
        FIX_KIND[f.kind],
        [f.finding_id],
        change_list,
        f"Test {ctx.row.id}: {f.message}",
    )


def monitor_experiment(
    session: Session,
    workspace_id: str,
    actor: Actor,
    experiment_id: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Check every reported day of a running test not checked yet."""
    from caliper.clock import today as clock_today
    from caliper.experiments.store import update_design

    ctx = guard_context(session, workspace_id, experiment_id)
    if ctx.row.status != ExperimentStatus.LAUNCHED.value:
        raise GuardError(
            "E_EXPERIMENT_STATE",
            f"Experiment {experiment_id} is {ctx.row.status}; only a running test is monitored.",
        )
    today = clock_today()
    days = _days_to_check(session, ctx, today - timedelta(days=1))
    design = ctx.row.design or {}
    base = design.get("guard_baseline")
    campaigns = ctx.client.campaigns()
    mine = {c.id: c for c in ctx.test_campaigns(campaigns)}
    warnings = []
    if base is None or base.get("platform") != ctx.platform:
        lo, hi = ctx.baseline_window(today)
        base = baseline(ctx, ctx.client.delivery(lo, hi), (hi - lo).days + 1, set(mine))
        base.update(platform=ctx.platform, since=lo.isoformat(), until=hi.isoformat())
        warnings.append(
            "The test wasn't audited before launch, so usual delivery is read now and edits "
            "made before today can't be seen. Audit tests before launch."
        )
    rows = ctx.client.delivery(days[0], days[-1]) if days else []
    by_day: dict[date, list[DeliveryRow]] = defaultdict(list)
    for r in rows:
        by_day[r.day].append(r)
    known: dict[str, dict] = {f["finding_id"]: f for f in design.get("findings") or []}
    out_days: list[MonitorDay] = []
    new: list[Finding] = []
    for d in days:
        found, t_spend, t_imps, ratio = _day_findings(ctx, d, by_day.get(d, []), campaigns, base)
        for f in found:
            if f.finding_id in known:
                f.first_seen = date.fromisoformat(str(known[f.finding_id]["first_seen"]))
                f.proposal_id = known[f.finding_id].get("proposal_id")
            elif all(n.finding_id != f.finding_id for n in new):
                new.append(f)
        kinds = {f.kind for f in found}
        status = next((k.value for k in SEVERITY if k in kinds), "ok")
        out_days.append(
            MonitorDay(
                experiment_id=experiment_id,
                day=d,
                platform=ctx.platform,
                status=status,
                holdout_spend=t_spend,
                holdout_impressions=t_imps,
                treatment_delivery_ratio=ratio,
                findings=found,
            )
        )
        for f in found:
            known[f.finding_id] = f.model_dump(mode="json")
    # findings recorded before without a proposal (an operator's run saw them first),
    # whether or not they were seen again today
    fresh = {f.finding_id for f in new}
    unproposed = [
        Finding.model_validate(f)
        for fid, f in known.items()
        if fid not in fresh
        and not f.get("proposal_id")
        and f.get("kind") in FIX_KIND  # setup findings belong to the audit
    ]
    proposals: list[str] = []
    if not dry_run:
        for f in unproposed:
            pid = _propose(session, ctx, actor, f, _fix(ctx, f, mine, today))
            if pid:
                known[f.finding_id] = {**known[f.finding_id], "proposal_id": pid}
                proposals.append(pid)
        for f in new:
            pid = _propose(session, ctx, actor, f, _fix(ctx, f, mine, today))
            f.proposal_id = pid
            known[f.finding_id] = {**known[f.finding_id], "proposal_id": pid}
            if pid:
                proposals.append(pid)
            audit_log.record(
                session,
                actor,
                "experiment.alert",
                target=experiment_id,
                reason=f.message[:500],
                payload={
                    "finding_id": f.finding_id,
                    "kind": f.kind.value,
                    "platform": f.platform,
                    "proposal_id": pid,
                },
                workspace_id=workspace_id,
            )
        if out_days:  # a day read again replaces what was read before
            session.execute(
                delete(TestMonitoringDaily).where(
                    TestMonitoringDaily.experiment_id == experiment_id,
                    TestMonitoringDaily.platform == ctx.platform,
                    TestMonitoringDaily.day.in_([m.day for m in out_days]),
                )
            )
        for m in out_days:
            for f in m.findings:
                f.proposal_id = known[f.finding_id].get("proposal_id")
            session.add(
                TestMonitoringDaily(
                    experiment_id=experiment_id,
                    day=m.day,
                    platform=m.platform,
                    holdout_spend=m.holdout_spend,
                    holdout_impressions=m.holdout_impressions,
                    treatment_delivery_ratio=m.treatment_delivery_ratio,
                    status=m.status,
                    details={"findings": [f.model_dump(mode="json") for f in m.findings]},
                )
            )
        update_design(ctx.row, findings=list(known.values()))
        session.flush()
    if (new or unproposed) and actor.kind not in ("agent", "schedule"):
        warnings.append(
            "No fix proposals were made: monitoring runs with an agent or schedule token "
            "(--token) to propose fixes."
        )
    return {
        "experiment_id": experiment_id,
        "platform": ctx.platform,
        "days": [m.model_dump(mode="json") for m in out_days],
        "new_alerts": [f.model_dump(mode="json") for f in new],
        "proposals": proposals,
        "dry_run": dry_run,
        "warnings": warnings,
    }

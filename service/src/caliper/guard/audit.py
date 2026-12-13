"""The setup audit before launch (D413): a pass/warn/fail checklist and the exact change
list that fixes the failures.

It reads the ad account only. Checks, on the platform the tested channel runs on:
- the token is read-only;
- the account's timezone and currency match the data's;
- every campaign on the channel, automated types included, excludes the holdout regions
  (before launch they're pending: the approved launch list adds them from the first
  day) and no campaign excludes a control region;
- automated campaign types (Advantage+, Performance Max, Smart+), which can ignore
  exclusions in part;
- Google location options reach people *in* the regions, not people interested in them;
- no shared budget or portfolio bid strategy spans the test's campaigns and others;
- no platform experiment on the channel overlaps the test or its post-period;
- the test regions had delivery before the test (the usual delivery the monitor
  compares against is stored as the baseline).

Each failed check is recorded as a finding, and with an agent token the fix list is one
`setup_fix` proposal: nothing changes in the account until a person approves it.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from sqlalchemy.orm import Session

from caliper import audit as audit_log
from caliper.contracts import Actor
from caliper.contracts.experiment import (
    AuditCheck,
    Change,
    ChangeAction,
    ChangeList,
    CheckStatus,
    ExperimentStatus,
    Finding,
    FindingKind,
    SetupAudit,
)
from caliper.guard.clients import CampaignInfo, DeliveryRow
from caliper.guard.context import GuardContext, guard_context
from caliper.guard.errors import GuardError

ORDER = {CheckStatus.PASS: 0, CheckStatus.WARN: 1, CheckStatus.FAIL: 2}


def worst(statuses: list[CheckStatus]) -> CheckStatus:
    return max(statuses, key=ORDER.__getitem__, default=CheckStatus.PASS)


def fix_list(ctx: GuardContext, changes: list[Change], notes: list[str]) -> ChangeList:
    i = ctx.td.inputs
    return ChangeList(
        experiment_id=ctx.td.experiment_id,
        purpose="fix",
        channel=i.channel,
        treatment_type=i.treatment_type,
        treatment_geos=list(i.treatment_geos),
        control_geos=sorted(ctx.control),
        start_date=i.start_date,
        end_date=i.end_date,
        changes=changes,
        notes=notes,
    )


def propose_fix(
    session: Session,
    ctx: GuardContext,
    actor: Actor,
    kind: str,
    finding_ids: list[str],
    change_list: dict,
    reason: str,
) -> str | None:
    """A test_fix proposal a person approves, or None when the actor can't propose (only
    agent and schedule tokens propose; an operator reads the alert and acts)."""
    from caliper.contracts.proposal import ProposalIn
    from caliper.decisions import DecisionError, create
    from caliper.workspaces import AccessError

    if actor.kind not in ("agent", "schedule"):
        return None
    body = ProposalIn.model_validate(
        {
            "payload": {
                "type": "test_fix",
                "experiment_id": ctx.row.id,
                "platform": ctx.platform,
                "kind": kind,
                "finding_ids": finding_ids,
                "change_list": change_list,
            },
            "evidence_run_ids": [ctx.row.design_run_id] if ctx.row.design_run_id else [],
            "reason": reason[:500],
        }
    )
    try:
        out = create(session, ctx.row.workspace_id, actor, body)
    except (DecisionError, AccessError):
        return None
    return out.id if out is not None else None


def _names(cs: list[CampaignInfo]) -> str:
    shown = ", ".join(c.name for c in cs[:3])
    return shown + (f" and {len(cs) - 3} more" if len(cs) > 3 else "")


def baseline(
    ctx: GuardContext, rows: list[DeliveryRow], days: int, campaign_ids: set[str]
) -> dict[str, Any]:
    """Usual daily delivery of the channel's campaigns in the test and control regions."""
    test_ids = campaign_ids
    t_spend = t_imps = c_spend = 0.0
    for r in rows:
        if r.campaign_id not in test_ids or r.geo is None:
            continue
        if r.geo in ctx.treatment:
            t_spend += r.spend
            t_imps += r.impressions
        elif r.geo in ctx.control:
            c_spend += r.spend
    n = max(days, 1)
    return {
        "treatment_daily_spend": t_spend / n,
        "treatment_daily_impressions": t_imps / n,
        "control_daily_spend": c_spend / n,
    }


def run_checks(ctx: GuardContext, today: date) -> tuple[list[AuditCheck], list[Change], dict]:
    p, ch = ctx.platform, ctx.channel
    i = ctx.td.inputs
    checks: list[AuditCheck] = [
        AuditCheck(
            check="credentials",
            platform=p,
            status=CheckStatus.PASS,
            message=f"The {p} token is read-only ({', '.join(ctx.scopes)}).",
        )
    ]
    changes: list[Change] = []

    def change(**kw: Any) -> str:
        cid = f"c{len(changes) + 1}"
        changes.append(Change(change_id=cid, channel=ch, platform=p, **kw))
        return cid

    # account timezone and currency --------------------------------------------------
    acct = ctx.client.account()
    want_tz, want_cur = ctx.manifest.get("timezone"), ctx.manifest.get("reporting_currency")
    problems = []
    if want_tz and acct.timezone and acct.timezone != want_tz:
        problems.append(
            f"the account's timezone is {acct.timezone}, the data's {want_tz}: the change "
            "list's dates are the account's days, so apply them at the account's midnight"
        )
    if want_cur and acct.currency and acct.currency != want_cur:
        problems.append(
            f"the account reports in {acct.currency}, the data in {want_cur}: compare spend "
            "after conversion"
        )
    checks.append(
        AuditCheck(
            check="account_timezone_currency",
            platform=p,
            status=CheckStatus.WARN if problems else CheckStatus.PASS,
            message=("; ".join(problems).capitalize() + ".")
            if problems
            else f"The account's timezone ({acct.timezone}) and currency ({acct.currency}) "
            "match the data's.",
        )
    )

    campaigns = ctx.client.campaigns()
    mine = ctx.test_campaigns(campaigns)
    [c for c in campaigns if c.channel != ch]
    unmapped = [c for c in campaigns if c.channel is None]
    if not mine:
        raise GuardError(
            "E_GUARD_NO_CAMPAIGNS",
            f"No {p} campaign is on {ch}.",
            hint="Check the connection's account, or set `channel_patterns` for "
            f"[guard.platforms.{p}] so campaign names map to channels.",
        )
    if unmapped:
        checks.append(
            AuditCheck(
                check="campaign_channels",
                platform=p,
                status=CheckStatus.WARN,
                message=f"{len(unmapped)} campaign(s) don't map to a channel "
                f"({_names(unmapped)}), so the guard doesn't know if they are part of the test.",
                campaigns=[c.id for c in unmapped],
            )
        )

    # holdout exclusions -----------------------------------------------------------
    if i.treatment_type == "geo_holdout":
        missing = {c.id: sorted(ctx.treatment - c.excluded) for c in mine}
        missing = {k: v for k, v in missing.items() if v}

        # a control region excluded on any ad set already loses delivery
        def anywhere(c: CampaignInfo) -> set[str]:
            return c.excluded if c.excluded_any is None else c.excluded_any

        over = {c.id: sorted(anywhere(c) & ctx.control) for c in mine if anywhere(c) & ctx.control}
        # before launch the exclusions are the launch's own change list, approved with it
        # and effective from the first day: missing ones are pending, not a failure
        pending = ctx.row.status == ExperimentStatus.DESIGNED.value
        fixes = []
        for cid, geos in ({} if pending else missing).items():
            name = next(c.name for c in mine if c.id == cid)
            fixes.append(
                change(
                    action=ChangeAction.EXCLUDE_GEOS,
                    campaigns=[cid],
                    geos=geos,
                    effective_from=max(today, i.start_date),
                    effective_to=i.end_date,
                    detail=f"Exclude {', '.join(geos)} from '{name}' before {i.start_date}.",
                )
            )
        for cid, geos in over.items():
            name = next(c.name for c in mine if c.id == cid)
            fixes.append(
                change(
                    action=ChangeAction.REMOVE_GEO_EXCLUSIONS,
                    campaigns=[cid],
                    geos=geos,
                    effective_from=today,
                    detail=f"'{name}' excludes control regions {', '.join(geos)}; remove "
                    "those exclusions so the control regions get their usual delivery.",
                )
            )
        if over or (missing and not pending):
            msg = []
            if missing and not pending:
                msg.append(
                    f"{len(missing)} of {len(mine)} {ch} campaigns don't exclude every test region"
                )
            if over:
                msg.append(f"{len(over)} exclude control regions")
            status, message = CheckStatus.FAIL, "; ".join(msg) + "."
        elif missing:
            status = CheckStatus.PASS
            message = (
                f"{len(missing)} of {len(mine)} {ch} campaigns don't exclude the test regions "
                f"yet: the launch's change list excludes them from {i.start_date}. Audit "
                "again once it's applied."
            )
        else:
            status = CheckStatus.PASS
            message = (
                f"All {len(mine)} {ch} campaigns exclude the {len(ctx.treatment)} test regions."
            )
        checks.append(
            AuditCheck(
                check="holdout_exclusions",
                platform=p,
                status=status,
                message=message,
                campaigns=sorted({*({} if pending else missing), *over}),
                fixes=fixes,
            )
        )
    else:
        checks.append(
            AuditCheck(
                check="geo_scaling",
                platform=p,
                status=CheckStatus.WARN,
                message=f"A scale test changes {ch} spend by region, which the platform "
                "can't show as a setting: the guard checks it in delivery once the test "
                "runs. Make sure region bid adjustments or region campaigns are ready.",
            )
        )

    # automated campaign types -----------------------------------------------------------
    auto = [c for c in mine if c.automated]
    if auto:
        kinds = sorted({c.type_label for c in auto})
        checks.append(
            AuditCheck(
                check="automated_campaigns",
                platform=p,
                status=CheckStatus.WARN,
                message=f"{len(auto)} {', '.join(kinds)} campaign(s) ({_names(auto)}) can "
                "deliver into excluded regions anyway. The monitor checks their delivery in "
                "the test regions every day.",
                campaigns=[c.id for c in auto],
            )
        )

    # location presence (Google) ---------------------------------------------------------
    if any(c.presence is not None for c in mine):
        interest = [c for c in mine if c.presence and c.presence != "PRESENCE"]
        fixes = []
        if interest:
            fixes.append(
                change(
                    action=ChangeAction.SET_LOCATION_PRESENCE,
                    campaigns=[c.id for c in interest],
                    effective_from=today,
                    detail="Set location options to 'Presence: people in or regularly in your "
                    f"targeted locations' on {_names(interest)}.",
                )
            )
        checks.append(
            AuditCheck(
                check="location_presence",
                platform=p,
                status=CheckStatus.FAIL if interest else CheckStatus.PASS,
                message=(
                    f"{len(interest)} campaign(s) also target people *interested in* their "
                    "locations, so people in the test regions can still see the ads."
                )
                if interest
                else f"All {len(mine)} campaigns target people in their locations.",
                campaigns=[c.id for c in interest],
                fixes=fixes,
            )
        )

    # shared budgets and portfolio bid strategies ------------------------------------------
    for check, attr, action, what in (
        ("shared_budgets", "budget_id", ChangeAction.SEPARATE_SHARED_BUDGET, "budget"),
        (
            "portfolio_bidding",
            "bid_strategy_id",
            ChangeAction.SEPARATE_PORTFOLIO_BIDDING,
            "portfolio bid strategy",
        ),
    ):
        groups: dict[str, list[CampaignInfo]] = defaultdict(list)
        for c in campaigns:
            key = getattr(c, attr)
            if key and (attr != "budget_id" or c.budget_shared):
                groups[key].append(c)
        spanning = {
            k: v
            for k, v in groups.items()
            if any(c.channel == ch for c in v) and any(c.channel != ch for c in v)
        }
        fixes = []
        bad: list[str] = []
        for k, cs in sorted(spanning.items()):
            ins = [c for c in cs if c.channel == ch]
            outs = [c for c in cs if c.channel != ch]
            bad.extend(c.id for c in cs)
            fixes.append(
                change(
                    action=action,
                    campaigns=[c.id for c in ins],
                    effective_from=today,
                    detail=f"The {what} {k} is shared by {ch} campaigns ({_names(ins)}) and "
                    f"others ({_names(outs)}). Give the {ch} campaigns their own {what} at "
                    "today's level, so money held out of the test regions isn't moved to "
                    "other campaigns.",
                )
            )
        checks.append(
            AuditCheck(
                check=check,
                platform=p,
                status=CheckStatus.FAIL if spanning else CheckStatus.PASS,
                message=f"{len(spanning)} shared {what}(s) span the test's campaigns and others."
                if spanning
                else f"No shared {what} spans the test's campaigns and others.",
                campaigns=sorted(set(bad)),
                fixes=fixes,
            )
        )

    # the platform's own experiments -------------------------------------------------------
    tests = ctx.client.experiments()
    window_end = i.end_date + timedelta(days=ctx.td.post_period_days)
    if tests is None:
        checks.append(
            AuditCheck(
                check="conflicting_experiments",
                platform=p,
                status=CheckStatus.WARN,
                message=f"The guard can't read {p}'s own tests: check by hand that none runs "
                f"on {ch} from {i.start_date} to {window_end}.",
            )
        )
    else:
        ids = {c.id for c in mine}
        clash = [
            t
            for t in tests
            if set(t.campaigns) & ids
            and (t.start or date.min) <= window_end
            and (t.end or date.max) >= i.start_date
        ]
        fixes = [
            change(
                action=ChangeAction.END_CONFLICTING_TEST,
                campaigns=sorted(set(t.campaigns) & ids),
                effective_from=today,
                detail=f"The {p} {t.kind.lower().replace('_', ' ')} '{t.name}' ({t.start} to "
                f"{t.end}) runs on these campaigns during the test or its post-period. End "
                "it before the test, or move the test.",
            )
            for t in clash
        ]
        checks.append(
            AuditCheck(
                check="conflicting_experiments",
                platform=p,
                status=CheckStatus.FAIL if clash else CheckStatus.PASS,
                message=f"{len(clash)} {p} test(s) overlap the test or its post-period "
                f"({', '.join(t.name for t in clash)})."
                if clash
                else f"No {p} test runs on {ch} from {i.start_date} to {window_end}.",
                campaigns=sorted({c for t in clash for c in t.campaigns} & ids),
                fixes=fixes,
            )
        )

    # usual delivery -----------------------------------------------------------------
    lo, hi = ctx.baseline_window(today)
    rows = ctx.client.delivery(lo, hi) if hi >= lo else []
    base = baseline(ctx, rows, (hi - lo).days + 1, {c.id for c in mine})
    base.update(
        platform=p,
        since=lo.isoformat(),
        until=hi.isoformat(),
        campaigns=sorted(c.id for c in mine),
        settings={c.id: c.settings for c in mine},
        # targeting the monitor compares against: a region excluded later biases the test
        excluded={
            c.id: sorted(c.excluded_any if c.excluded_any is not None else c.excluded) for c in mine
        },  # fmt: skip
    )
    if base["treatment_daily_spend"] <= 0:
        checks.append(
            AuditCheck(
                check="baseline",
                platform=p,
                status=CheckStatus.WARN,
                message=f"{ch} had no spend in the test regions from {lo} to {hi}: holding it "
                "out changes nothing there.",
            )
        )
    else:
        checks.append(
            AuditCheck(
                check="baseline",
                platform=p,
                status=CheckStatus.PASS,
                message=f"Usual {ch} spend in the test regions: "
                f"{base['treatment_daily_spend']:,.2f} a day ({lo} to {hi}). The monitor "
                "compares against it.",
            )
        )
    return checks, changes, base


def audit_experiment(
    session: Session,
    workspace_id: str,
    actor: Actor,
    experiment_id: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Audit a designed (or running) test's setup; store it on the experiment unless
    `dry_run`. Nothing is written to the ad account."""
    from caliper.clock import today as clock_today
    from caliper.experiments.store import update_design

    ctx = guard_context(session, workspace_id, experiment_id)
    if ctx.row.status not in (ExperimentStatus.DESIGNED.value, ExperimentStatus.LAUNCHED.value):
        raise GuardError(
            "E_EXPERIMENT_STATE",
            f"Experiment {experiment_id} is {ctx.row.status}; a setup audit is for a test "
            "about to launch or running.",
        )
    today = clock_today()
    checks, changes, base = run_checks(ctx, today)
    if today > ctx.td.inputs.end_date:
        # the treatment is over: a change now can't help the test, only end it
        changes = []
        for c in checks:
            c.fixes = []
        checks.append(
            AuditCheck(
                check="test_window",
                platform=ctx.platform,
                status=CheckStatus.WARN,
                message=f"The test's last day ({ctx.td.inputs.end_date}) has passed, so there "
                f"is nothing to change: end it (`caliper experiments end {experiment_id}`) and "
                "apply its reversal list.",
            )
        )
    result = SetupAudit(
        experiment_id=experiment_id,
        checked_on=today,
        platforms=[ctx.platform],
        status=worst([c.status for c in checks]),
        checks=checks,
        change_list=fix_list(
            ctx,
            changes,
            [
                "Apply these before the test's first day. Then audit again: "
                f"`caliper guard audit {experiment_id}`."
            ],
        )
        if changes
        else None,
    )
    out = result.model_dump(mode="json")
    out["proposal_id"] = None
    if not dry_run:
        # each failed check is a finding, so its fixes go through an approved test_fix
        failed = [c for c in checks if c.status is CheckStatus.FAIL]
        known = {
            f["finding_id"]: f
            for f in (ctx.row.design or {}).get("findings") or []
            if f.get("kind") != FindingKind.SETUP.value  # the last audit's replace them
        }
        ids = []
        for c in failed:
            fid = f"audit:{ctx.platform}:{c.check}"
            ids.append(fid)
            known[fid] = Finding(
                finding_id=fid,
                kind=FindingKind.SETUP,
                platform=ctx.platform,
                first_seen=today,
                day=today,
                campaigns=c.campaigns,
                message=c.message,
            ).model_dump(mode="json")
        if result.change_list is not None and ids:
            pid = propose_fix(
                session,
                ctx,
                actor,
                "setup_fix",
                ids,
                result.change_list.model_dump(mode="json"),
                f"Setup audit of {experiment_id} failed: "
                + ", ".join(c.check for c in failed)
                + ".",
            )
            out["proposal_id"] = pid
            for fid in ids:
                known[fid]["proposal_id"] = pid
        update_design(ctx.row, audit=out, guard_baseline=base, findings=list(known.values()))
        audit_log.record(
            session,
            actor,
            "experiment.audit",
            target=experiment_id,
            payload={"status": result.status.value, "platform": ctx.platform},
            workspace_id=workspace_id,
        )
    return out

"""Change lists: what the company's agent applies (brief 6.4, D402).

Caliper writes nothing to ad platforms. A launch list says exactly which regions,
channel, dates and treatment; a reversal list undoes it; fix lists come from the
guard. Each change is platform-neutral: `campaigns=None` means every campaign on
the channel, including automated types and campaigns created during the test.
"""

from __future__ import annotations

from datetime import date, timedelta

from caliper.contracts.experiment import Change, ChangeAction, ChangeList
from caliper.contracts.proposal import DesignInputs

LAUNCH_NOTES = [
    "Apply every change on every platform where the channel runs, before the first day "
    "starts in the account's own timezone.",
    "Keep budgets, bids, bid strategies and targeting otherwise as they are until the "
    "test ends: edits during the test are flagged by the guard.",
    "Google Ads: location targeting must reach people in the regions (presence), not "
    "people interested in them, or the holdout leaks.",
    "Automated campaign types (Advantage+, Performance Max, Smart+) can partly ignore "
    "exclusions; the guard watches their delivery in the holdout regions daily.",
    "Campaigns created during the test need the same exclusions.",
]


def _geos(geos: list[str]) -> str:
    return f"{len(geos)} region{'s' if len(geos) != 1 else ''} ({', '.join(geos)})"


def launch(
    experiment_id: str,
    inputs: DesignInputs,
    multiplier: float,
    control_geos: list[str],
) -> ChangeList:
    """The launch change list for a design."""
    geos = list(inputs.treatment_geos)
    dates = f"from {inputs.start_date} to {inputs.end_date} inclusive"
    if inputs.treatment_type == "geo_holdout":
        change = Change(
            change_id="c1",
            action=ChangeAction.EXCLUDE_GEOS,
            channel=inputs.channel,
            geos=geos,
            effective_from=inputs.start_date,
            effective_to=inputs.end_date,
            detail=f"Exclude {_geos(geos)} from every {inputs.channel} campaign, "
            f"including automated types and campaigns created during the test, {dates}. "
            "No spend or impressions should reach them.",
        )
    else:
        verb = "Cut" if multiplier < 1 else "Raise"
        change = Change(
            change_id="c1",
            action=ChangeAction.SCALE_GEO_SPEND,
            channel=inputs.channel,
            geos=geos,
            multiplier=multiplier,
            effective_from=inputs.start_date,
            effective_to=inputs.end_date,
            detail=f"{verb} {inputs.channel} spend in {_geos(geos)} to {multiplier:g} times "
            f"its usual level, {dates}, for example with region bid adjustments or "
            "region-only campaigns. Leave the other regions as they are.",
        )
    return ChangeList(
        experiment_id=experiment_id,
        purpose="launch",
        channel=inputs.channel,
        treatment_type=inputs.treatment_type,
        treatment_geos=geos,
        control_geos=sorted(control_geos),
        start_date=inputs.start_date,
        end_date=inputs.end_date,
        changes=[change],
        notes=list(LAUNCH_NOTES),
    )


def reversal(launch_list: ChangeList, on: date | None = None) -> ChangeList:
    """Undo a launch list from the day after the test (or `on`, when stopped early)."""
    start = on or launch_list.end_date + timedelta(days=1)
    changes = []
    for i, c in enumerate(launch_list.changes, start=1):
        if c.action == ChangeAction.EXCLUDE_GEOS:
            action, what = (
                ChangeAction.REMOVE_GEO_EXCLUSIONS,
                f"Remove the test's exclusions of {_geos(c.geos)} from every "
                f"{c.channel} campaign that has them",
            )
        elif c.action == ChangeAction.SCALE_GEO_SPEND:
            action, what = (
                ChangeAction.RESTORE_GEO_SPEND,
                f"Return {c.channel} spend in {_geos(c.geos)} to its usual level",
            )
        else:
            continue
        changes.append(
            Change(
                change_id=f"r{i}",
                action=action,
                channel=c.channel,
                platform=c.platform,
                campaigns=c.campaigns,
                geos=c.geos,
                effective_from=start,
                detail=f"{what}, from {start}. Keep everything else as it is through the "
                "post-period, so the readout can measure the carryover.",
            )
        )
    return launch_list.model_copy(
        update={
            "purpose": "reversal",
            "changes": changes,
            "notes": [
                "Remove only what the launch list added; exclusions that were there "
                "before the test stay.",
            ],
        }
    )

"""Measurement plan: what to model now, what needs a test first, what data to add.

Deterministic from the intake and the readiness report. Written to
`context/measurement-plan.md` and shown in the app.
"""

from __future__ import annotations

from caliper.contracts.intake import ChannelInfo, Intake
from caliper.readiness import RECORD_BUDGETS, ChannelReadiness, ReadinessReport

#: What to do about spend that moves with sales, once the intake says how budgets are set.
BUDGET_ACTIONS = {
    "fixed_plan": (
        "Budgets follow a fixed plan (from the intake), so spend moving with sales probably "
        "means the plan was built around the seasons; a geo test would confirm the effect "
        "isn't just demand."
    ),
    "follows_sales": (
        "Budgets follow sales (from the intake), so the model can mistake demand for ad "
        "effect: run a geo test and use its result to calibrate the model."
    ),
    "auto_bidding": (
        "Automated bidding sets the budgets (from the intake) and spends more when demand is "
        "high; a geo test gives an unconfounded answer."
    ),
    "agency": (
        "An agency sets the budgets (from the intake): ask them how they decide, and run a "
        "geo test for an unconfounded answer."
    ),
}


def _action(r: ChannelReadiness, ch: ChannelInfo | None) -> str | None:
    """The readiness action, with the intake's answer about budgets taken into account:
    only ask how budgets are set when the intake doesn't say."""
    if r.action == RECORD_BUDGETS:
        if ch is not None and ch.budget_set_by in BUDGET_ACTIONS:
            return BUDGET_ACTIONS[ch.budget_set_by]
        return (
            "Record how budgets are set in the intake (channels[].budget_set_by); a geo test "
            "gives an unconfounded answer."
        )
    return r.action


def build_plan(intake: Intake, readiness: ReadinessReport) -> dict:
    by_channel = {c.channel: c for c in readiness.channels}
    info = {c.name: c for c in intake.channels}
    model_now, with_caveats, test_first, data_to_add = [], [], [], []
    for name, r in by_channel.items():
        ch = info.get(name)
        action = _action(r, ch)
        if r.status == "green":
            model_now.append({"channel": name})
        elif r.status == "amber":
            with_caveats.append(
                {
                    "channel": name,
                    "why": [k.explanation for k in r.checks if k.status != "green"],
                    "action": action,
                }
            )
        else:
            can_test = ch is None or (ch.can_hold_out_regions and ch.can_pause)
            test_first.append(
                {
                    "channel": name,
                    "why": [k.explanation for k in r.checks if k.status == "red"],
                    "action": action
                    if can_test
                    else (
                        "This channel can't be paused or held out, so use a scale-up test or flighting changes instead."
                    ),
                }
            )
        if ch and ch.budget_set_by == "follows_sales":
            with_caveats.append(
                {
                    "channel": name,
                    "why": ["Budgets follow sales, which can be mistaken for ad effect."],
                    "action": "Prefer experiment-calibrated priors for this channel.",
                }
            )
    for src in intake.data_sources:
        if src.status in ("missing", "elsewhere"):
            data_to_add.append({"source": src.name, "status": src.status, "notes": src.notes})
    return {
        "brand": intake.brand,
        "summary": readiness.summary,
        "model_now": model_now,
        "model_with_caveats": with_caveats,
        "test_first": test_first,
        "confounded_groups": [g.model_dump() for g in readiness.groups],
        "data_to_add": data_to_add,
        "questions": intake.open_questions,
    }


def render_markdown(plan: dict) -> str:
    lines = [f"# Measurement plan: {plan['brand']}", "", plan["summary"], ""]

    def section(title: str, items: list[dict], fmt) -> None:
        lines.extend([f"## {title}", ""])
        lines.extend(fmt(i) for i in items) if items else lines.append("Nothing here.")
        lines.append("")

    section("Model now", plan["model_now"], lambda i: f"- **{i['channel']}**")
    section(
        "Model with caveats",
        plan["model_with_caveats"],
        lambda i: f"- **{i['channel']}**: {' '.join(i['why'])} Next: {i['action']}",
    )
    section(
        "Needs a test or new variation first",
        plan["test_first"],
        lambda i: f"- **{i['channel']}**: {' '.join(i['why'])} Next: {i['action']}",
    )
    section(
        "Channels the data can't separate",
        plan["confounded_groups"],
        lambda g: f"- {g['explanation']} {g['action']}",
    )
    section(
        "Data to add",
        plan["data_to_add"],
        lambda d: f"- **{d['source']}** ({d['status']}){': ' + d['notes'] if d['notes'] else ''}",
    )
    exp = plan.get("expectations")
    if exp and exp.get("summary"):
        m = exp.get("matched") or {}
        lines.extend(
            [
                "## What to expect (from the expectations atlas)",
                "",
                f"Matched to: {(m.get('business_model') or 'all business models')}, "
                f"{m.get('profile')} data, {m.get('programme')}.",
                "",
            ]
            + [f"- {x}" for x in exp["summary"]]
            + [""]
        )
    if plan["questions"]:
        lines.extend(
            ["## Questions we're answering", ""]
            + [f"{n}. {q}" for n, q in enumerate(plan["questions"], 1)]
        )
    return "\n".join(lines) + "\n"

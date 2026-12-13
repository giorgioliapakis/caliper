"""Suggestions tracked across reports (D647).

Each report lists what would most improve what the brand can decide, each suggestion with
a fixed id (`geo_test:meta`, `refit_more_draws`), so the next report can say whether it
was resolved, whether someone acted on it (`context/actions.yaml`, `caliper report
--actions`), and how the numbers it was about moved: act on one, rerun, see if it helped.

Pure functions of a built report (and the earlier report's slimmed copy, which the
pipeline records in the bundle), so a replay re-derives them. The rules are templates over
numbers the report already has; nothing here estimates anything.
"""

from __future__ import annotations

import math
from typing import Any

#: A range is "narrower" or "wider" than the earlier one when its width moved by more
#: than this share; inside it, "about the same".
WIDTH_CHANGE = 0.1
#: Trust grades that call for a test even when the range clears break-even (D510).
LOW_GRADES = ("C", "D")

_CHANNEL_KEEP = ("channel", "roi", "roi_low", "roi_high", "roi_interval", "decision_ready")


def _finite(*xs: Any) -> bool:
    return all(isinstance(x, int | float) and math.isfinite(x) for x in xs)


def _spans(lo: Any, hi: Any, x: float) -> bool | None:
    if not _finite(lo, hi):
        return None
    return lo < x <= hi


def _unvalued(rep: dict[str, Any]) -> bool:
    return not rep.get("kpi_is_revenue") and not rep.get("revenue_per_kpi")


def _verdicts(rep: dict[str, Any], ch: str) -> dict[str, str]:
    out = {}
    for t in (rep.get("goals") or {}).get("targets") or []:
        for c in t.get("channels") or []:
            if c.get("channel") == ch and c.get("verdict") not in (None, "not_applicable"):
                out[t["kind"]] = c["verdict"]
    return out


def channel_measure(rep: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """What a channel suggestion is about: its ROI decision range, readiness, grade and
    goal verdicts, copied from the report."""
    return {
        **{k: c.get(k) for k in _CHANNEL_KEEP},
        "trust_grade": c.get("trust_grade"),
        "readiness": c.get("readiness"),
        "verdicts": _verdicts(rep, c["channel"]),
    }


def _planned(rep: dict[str, Any]) -> dict[str, float]:
    rp = rep.get("replan") or {}
    return {
        c["channel"]: c["planned_spend_today"]
        for c in rp.get("channels") or []
        if _finite(c.get("planned_spend_today"))
    }


#: Data warnings that can stop a fit converging, so an unconverged report asks for them to
#: be fixed before a refit with more draws (D650).
FIT_BREAKING_DATA = ("W_DATA_CONTROL_OUTLIER",)


def _control_of(message: str) -> str | None:
    """The control a `W_DATA_CONTROL_OUTLIER` message names ("[controls_daily] name: ...")."""
    head = message.split("] ", 1)[-1]
    return head.split(":", 1)[0].strip() or None if ":" in head else None


def data_fixes_before_refit(rep: dict[str, Any]) -> list[dict[str, Any]]:
    """For an unconverged fit: the data warnings that can stop it converging, each with
    the control it names and whether that control's parameters are among the fit's
    failing checks. Empty for a converged fit or clean data."""
    fit = rep.get("fit") or {}
    if fit.get("converged") is not False:
        return []
    problems = " ".join(fit.get("problems") or [])
    out = []
    for w in (rep.get("data") or {}).get("warnings") or []:
        if w.get("code") not in FIT_BREAKING_DATA:
            continue
        name = _control_of(w.get("message") or "")
        out.append(
            {
                "code": w["code"],
                "control": name,
                "implicated": bool(name) and f"[{name}]" in problems,
                "message": w.get("message"),
            }
        )
    return out


def derive(rep: dict[str, Any]) -> list[dict[str, Any]]:
    """The report's suggestions, most decisive first: what blocks reading the report at
    all, then data fixes, then geo tests (biggest planned spend first), then acting on a
    confident budget shift. Each is {id, who (agent or person), channel, text, why,
    measure}."""
    out: list[dict[str, Any]] = []
    fit = rep.get("fit") or {}
    kpi = rep.get("kpi") or "the KPI"

    def add(sid, who, text, why, measure, channel=None):
        out.append(
            {
                "id": sid,
                "who": who,
                "channel": channel,
                "text": text,
                "why": why,
                "measure": measure,
            }
        )

    failed = rep.get("failed_step")
    if not rep.get("complete", True) and failed:
        errs = failed.get("errors") or [{}]
        e = errs[0]
        add(
            f"fix_step:{failed['step']}",
            "person",
            f"Fix what stopped the `{failed['step']}` step, then rerun the report."
            + (f" {e['hint']}" if e.get("hint") else ""),
            f"`{e.get('code')}`: {e.get('message')}",
            {"complete": False, "step": failed["step"]},
        )
    for f in data_fixes_before_refit(rep):
        name = f["control"] or "the control"
        add(
            f"fix_data:{f['code']}:{name}",
            "person",
            f"Fix {name}'s outlying values at the source (`{f['code']}`), then rerun the "
            "report. More draws won't fix a fit that bad data stops converging.",
            (
                f"The fit's failing checks include {name}'s parameters, and the data has "
                if f["implicated"]
                else "The model didn't converge, and the data has "
            )
            + f"values far outside {name}'s usual level: {f['message']}",
            {"converged": False, "data_warning": f["code"], "control": f["control"]},
        )
    if fit.get("converged") is False:
        add(
            "refit_more_draws",
            "agent",
            "Refit with more draws (a `--spec` with a larger sampler, skill `first-fit`).",
            "The model didn't converge ("
            + ("; ".join(fit.get("problems") or []) or "a sampler check failed")
            + "), so no number in this report should be acted on.",
            {"converged": False},
        )
    tr = rep.get("trust")
    if tr is not None and tr.get("ok") is False and fit.get("run_id"):
        add(
            "rerun_trust",
            "agent",
            f"Grade the channels: `caliper trust run {fit['run_id']}`.",
            "The trust report failed, so no channel has a grade.",
            {"trust_ok": False},
        )
    chans = rep.get("channels") or []
    if chans and _unvalued(rep):
        add(
            "add_revenue_per_kpi",
            "person",
            f"Give a value per {kpi} (`revenue_per_kpi` in dataset.yaml).",
            f"Without it, returns are {kpi} per unit spent: there is no break-even to read them "
            "against and the budget shift can't be costed.",
            {"revenue_per_kpi": None},
        )
    for c in chans:
        if c.get("readiness") not in (None, "green") and c.get("readiness_action"):
            add(
                f"data:{c['channel']}",
                "person",
                c["readiness_action"],
                f"Data readiness for {c['channel']} is {c['readiness']}.",
                channel_measure(rep, c),
                c["channel"],
            )
    planned = _planned(rep)
    tests = []
    for c in chans:
        why = []
        lo, hi, which = c.get("roi_low"), c.get("roi_high"), c.get("roi_interval")
        rng = f"{_num(lo)} to {_num(hi)}, {which}" if _finite(lo, hi) else "no range"
        # the range itself, not `decision_ready`: that is also false for an unconverged fit,
        # which a test doesn't fix (the refit suggestion covers it)
        if not _unvalued(rep) and c.get("decision_ready") is not True and _spans(lo, hi, 1.0):
            why.append(f"its 90% ROI range ({rng}) spans break-even")
        unclear = [k for k, v in _verdicts(rep, c["channel"]).items() if v == "unclear"]
        if unclear:
            why.append(
                "it spans your "
                + " and ".join(
                    "target ROI" if k == "roi" else "cost-per-unit target" for k in unclear
                )
            )
        if c.get("trust_grade") in LOW_GRADES:
            why.append(f"its trust grade is {c['trust_grade']}")
        if why:
            tests.append((c, why))
    tests.sort(key=lambda x: (-planned.get(x[0]["channel"], -1.0), x[0]["channel"]))
    for c, why in tests:
        add(
            f"geo_test:{c['channel']}",
            "person",
            f"Run a geo test on {c['channel']} (skill `design-geo-test`), then rerun the report "
            "with its readout in the experiments table.",
            f"{c['channel']}: " + "; ".join(why) + ".",
            channel_measure(rep, c),
            c["channel"],
        )
    rp = rep.get("replan") or {}
    if rp.get("moves") and fit.get("converged") is not False:
        add(
            "propose_budget",
            "agent",
            "Draft a budget proposal from the confident re-plan (skill "
            "`prepare-budget-proposal`); a person approves it.",
            "The re-plan found a change confident enough to recommend.",
            {"moves": True, "gain_bad_case": rp.get("gain_bad_case")},
        )
    return out


def _num(x: Any) -> str:
    from caliper.brand_report.render import ratio

    return ratio(x)


def _targets(rep: dict[str, Any]) -> list[list[Any]]:
    return sorted(
        [t.get("kind"), t.get("target")]
        for t in (rep.get("goals") or {}).get("targets") or []
        if isinstance(t, dict)
    )


def _calibrated(rep: dict[str, Any]) -> list[str]:
    cal = (rep.get("fit") or {}).get("calibration") or {}
    return sorted(str(x["channel"]) for x in cal.get("channels") or [] if x.get("channel"))


def _graded(rep: dict[str, Any]) -> bool:
    return any(c.get("trust_grade") for c in rep.get("channels") or [] if isinstance(c, dict))


def judgeable(rep: dict[str, Any]) -> bool:
    """Whether this report can say an earlier suggestion no longer applies: it ran to the
    end and its fit converged (otherwise a suggestion goes quiet for the wrong reason)."""
    return bool(rep.get("complete", True)) and (rep.get("fit") or {}).get("converged") is not False


def previous_entry(prev: dict[str, Any], path: str) -> dict[str, Any]:
    """What a report keeps of the one before it: enough to compare channel by channel and
    to track its suggestions. A report from before D647 has no suggestions; they are
    derived from it with today's rules (`derived`). A report that stopped early passes on
    the one before it (`carried`), so one failed run doesn't erase the history. Raises
    ValueError on a file that isn't a Caliper report."""
    if not isinstance(prev, dict) or not isinstance(prev.get("channels"), list):
        raise ValueError("it isn't a Caliper report.json (no channels list)")
    if not prev.get("report_version") or not isinstance(prev.get("fit"), dict):
        raise ValueError("it isn't a Caliper report.json (no report_version or fit)")
    carried = prev.get("carried_previous")
    if prev.get("complete") is False and isinstance(carried, dict):
        return {**carried, "carried_past": {"file": path, "generated_on": prev.get("generated_on")}}
    sugg = prev.get("suggestions")
    derived = not isinstance(sugg, list)
    if derived:
        sugg = derive(prev)
    first = prev.get("generated_on")
    seen: set[str] = set()
    kept = []
    for x in sugg:
        if isinstance(x, dict) and x.get("id") and x["id"] not in seen:
            seen.add(x["id"])
            kept.append(
                {
                    **{k: x.get(k) for k in ("id", "who", "channel", "text", "measure")},
                    "first_seen": x.get("first_seen") or first,
                }
            )
    return {
        "file": path,
        "report_version": prev.get("report_version"),
        "generated_on": first,
        "report_run_id": prev.get("report_run_id"),
        "brand": prev.get("brand"),
        "kpi": prev.get("kpi"),
        "currency": prev.get("currency"),
        "kpi_is_revenue": prev.get("kpi_is_revenue"),
        "revenue_per_kpi": prev.get("revenue_per_kpi"),
        "source": prev.get("source"),
        "complete": prev.get("complete", True),
        "data": {k: (prev.get("data") or {}).get(k) for k in ("first_day", "last_day", "regions")},
        "spec_origin": (prev.get("spec") or {}).get("origin"),
        "fit": {
            "run_id": prev["fit"].get("run_id"),
            "converged": prev["fit"].get("converged"),
            "calibrated": _calibrated(prev),
        },
        "graded": _graded(prev),
        "targets": _targets(prev),
        "channels": [
            {**{k: c.get(k) for k in _CHANNEL_KEEP}, "trust_grade": c.get("trust_grade")}
            for c in prev["channels"]
            if isinstance(c, dict) and c.get("channel")
        ],
        "suggestions": kept,
        "derived": derived,
    }


def _width(lo: Any, hi: Any) -> float | None:
    return hi - lo if _finite(lo, hi) else None


def _range_change(before: dict[str, Any], now: dict[str, Any]) -> dict[str, Any]:
    wb, wn = (
        _width(before.get("roi_low"), before.get("roi_high")),
        _width(now.get("roi_low"), now.get("roi_high")),
    )
    ratio = wn / wb if wb and wn is not None and wb > 0 else None
    change = (
        "unknown"
        if ratio is None
        else "narrower"
        if ratio < 1 - WIDTH_CHANGE
        else "wider"
        if ratio > 1 + WIDTH_CHANGE
        else "about the same"
    )
    est = now.get("roi")
    outside = (
        None
        if not _finite(est, before.get("roi_low"), before.get("roi_high"))
        else not (before["roi_low"] <= est <= before["roi_high"])
    )
    return {
        "width_ratio": None if ratio is None else round(ratio, 3),
        "change": change,
        "like_for_like": before.get("roi_interval") == now.get("roi_interval"),
        "estimate_outside_earlier_range": outside,
    }


def _actions_for(actions: list[dict[str, Any]], sid: str, since: Any) -> list[dict[str, Any]]:
    """The actions on a suggestion since it was first made (an older one was about an
    earlier time the same suggestion was made)."""
    return sorted(
        (
            a
            for a in actions
            if a.get("suggestion") == sid and (since is None or str(a.get("date")) >= str(since))
        ),
        key=lambda a: str(a.get("date")),
    )


def _units(r: dict[str, Any]) -> tuple[Any, ...]:
    return (r.get("currency"), bool(r.get("kpi_is_revenue")), r.get("revenue_per_kpi"))


def _show(x: Any) -> str:
    return "not set" if x is None else str(x)


def _inputs(rep: dict[str, Any], previous: dict[str, Any]) -> list[dict[str, Any]]:
    d, pd = rep.get("data") or {}, previous.get("data") or {}
    out = []

    def diff(what, before, now):
        if before != now:
            out.append({"what": what, "before": before, "now": now})

    diff("data folder", previous.get("source"), rep.get("source"))
    diff("data starts", pd.get("first_day"), d.get("first_day"))
    diff("data ends", pd.get("last_day"), d.get("last_day"))
    diff("regions", pd.get("regions"), d.get("regions"))
    diff("currency", previous.get("currency"), rep.get("currency"))
    diff("value per KPI unit", previous.get("revenue_per_kpi"), rep.get("revenue_per_kpi"))
    diff("model spec", previous.get("spec_origin"), (rep.get("spec") or {}).get("origin"))
    diff(
        "channels calibrated on a test",
        previous.get("fit", {}).get("calibrated", []),
        _calibrated(rep),
    )
    diff(
        "trust grades",
        "graded" if previous.get("graded") else "not graded",
        "graded" if _graded(rep) else "not graded",
    )
    diff("targets from the intake", previous.get("targets", []), _targets(rep))
    return out


def _status(
    s: dict[str, Any], now: dict[str, Any] | None, rep: dict[str, Any], previous: dict[str, Any]
) -> tuple[str, str | None]:
    """(open | resolved | unknown, why unknown). Resolved only when this report could have
    made the suggestion again and didn't: it ran to the end and converged, and what the
    suggestion was about is still measured (the channel, its grade, the targets)."""
    if now is not None:
        return "open", None
    if not judgeable(rep):
        return "unknown", "this report " + (
            "stopped early" if not rep.get("complete", True) else "didn't converge"
        )
    if s["id"] == "rerun_trust" and rep.get("trust") is None:
        return "unknown", "this report didn't run the trust report"
    if s["id"] == "propose_budget" and not rep.get("replan"):
        return "unknown", "this report has no budget re-plan"
    ch = s.get("channel")
    if ch:
        chans = {c["channel"]: c for c in rep.get("channels") or []}
        if ch not in chans:
            return "unknown", f"{ch} is no longer in the model"
        was = s.get("measure") or {}
        if was.get("trust_grade") and not chans[ch].get("trust_grade"):
            return "unknown", f"{ch} has no trust grade in this report"
        if (was.get("verdicts") or {}) and not _verdicts(rep, ch):
            return "unknown", "this report has no targets to compare with"
    return "resolved", None


def track(
    rep: dict[str, Any],
    current: list[dict[str, Any]],
    previous: dict[str, Any] | None,
    actions: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """(suggestions with `first_seen`, `status` and `acted_on`; the comparison with the
    earlier report or None). An earlier report for another brand or KPI is not compared;
    one in other units (currency, value per KPI unit) is tracked but its ranges aren't."""
    actions = actions or []
    today = rep.get("generated_on")
    comparable = previous is not None and (
        previous.get("brand") == rep.get("brand") and previous.get("kpi") == rep.get("kpi")
    )
    before = {s["id"]: s for s in (previous or {}).get("suggestions") or []} if comparable else {}
    sugg = []
    for s in current:
        first = before[s["id"]].get("first_seen") if s["id"] in before else today
        sugg.append(
            {
                **s,
                "first_seen": first,
                "status": "open" if s["id"] in before else "new",
                "acted_on": _actions_for(actions, s["id"], first),
            }
        )
    if previous is None:
        return sugg, None
    head = {
        k: previous.get(k)
        for k in (
            "file",
            "generated_on",
            "report_run_id",
            "brand",
            "kpi",
            "derived",
            "carried_past",
        )
    }
    known = {s["id"] for s in current} | {s["id"] for s in (previous.get("suggestions") or [])}
    unknown = sorted({str(a["suggestion"]) for a in actions if a.get("suggestion") not in known})
    if not comparable:
        return sugg, {
            "previous": head,
            "comparable": False,
            "reason": f"the earlier report is for {_show(previous.get('brand'))} with KPI "
            f"{_show(previous.get('kpi'))}; this one is for {_show(rep.get('brand'))} with KPI "
            f"{_show(rep.get('kpi'))}",
            "ranges_compared": False,
            "inputs": [],
            "channels": [],
            "suggestions": [],
            "unknown_actions": unknown,
        }
    same_units = _units(previous) == _units(rep)
    now_ch = {c["channel"]: c for c in rep.get("channels") or []}
    was_ch = {c["channel"]: c for c in previous.get("channels") or []}
    channels = []
    if same_units and rep.get("channels"):
        for ch in sorted(set(now_ch) | set(was_ch)):
            b, n = was_ch.get(ch), now_ch.get(ch)
            row: dict[str, Any] = {
                "channel": ch,
                "before": b,
                "now": None if n is None else channel_measure(rep, n),
            }
            if b is None:
                row["change"] = "new channel"
            elif n is None:
                row["change"] = "no longer in the model"
            else:
                row.update(_range_change(b, n))
            channels.append(row)
    now_ids = {s["id"]: s for s in sugg}
    tracked = []
    for s in previous.get("suggestions") or []:
        n = now_ids.get(s["id"])
        ch = s.get("channel")
        status, why = _status(s, n, rep, previous)
        tracked.append(
            {
                "id": s["id"],
                "text": s.get("text"),
                "channel": ch,
                "first_seen": s.get("first_seen"),
                "status": status,
                "status_reason": why,
                "acted_on": _actions_for(actions, s["id"], s.get("first_seen")),
                "before": s.get("measure"),
                "now": (
                    channel_measure(rep, now_ch[ch])
                    if ch and ch in now_ch
                    else (n or {}).get("measure")
                ),
            }
        )
    return sugg, {
        "previous": head,
        "comparable": True,
        "reason": None,
        "ranges_compared": bool(channels),
        "ranges_reason": None
        if channels
        else (
            "the ROI units changed (currency or value per KPI unit), so ranges can't be compared"
            if not same_units
            else "this report has no channel estimates"
        ),
        "judgeable": judgeable(rep),
        "inputs": _inputs(rep, previous),
        "channels": channels,
        "suggestions": tracked,
        "unknown_actions": unknown,
    }

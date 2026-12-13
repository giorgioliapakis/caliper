"""`caliper scenario`: budget what-ifs with probabilities (queue item 9; D697-D700).

A scenario is a change to today's plan over the advice run's decision weeks: the total cut
or raised by a factor (the mix kept), one channel paused, or a share of one channel's spend
moved to another (the total kept). For each, from the fit's posterior on the shipped
re-plan's widened response model (the decision `caliper forecast` rebuilds, D693):

- the change in the KPI over the plan's weeks and their carryover (raw posterior ranges);
- the change in profit (KPI value less the spend added), its 50/80/90% ranges and its
  chance of a gain, raw and recalibrated through its direction's frozen map (cuts and
  pauses; raises; shifts), the maps D697 learned on dev worlds and D699's holdout passed;
- what that holdout measured for the kind (or, for a size it didn't test, the direction).

The arithmetic is `bench/scenarios/scen_dev.py`'s (`scenario_draws`), which the holdout
scored; a test checks the two agree. Pure functions of the advice run and the request.
"""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from caliper.forecast import core
from caliper.forecast.service import ForecastError, _window, as_tested, decision

CALIBRATION_FILE = Path(__file__).with_name("scenario_calibration.json")
#: the sizes the holdout tested (D698): totals, 20% shifts whose receiver stays within x3
TESTED_TOTALS = (0.8, 0.9, 1.1, 1.25)
TESTED_SHARE = 0.2
#: no scenario takes a channel past this multiple of its planned spend (D697 skipped shifts
#: past it; the response curves there are extrapolation)
MAX_MULT = 3.0
LEVELS = ("0.5", "0.8", "0.9")
KPI_LEVELS = ("0.8", "0.9")


class ScenarioError(ForecastError):
    pass


@cache
def calibration() -> dict:
    return json.loads(CALIBRATION_FILE.read_text())


# --- requests ------------------------------------------------------------------------------


def parse_shift(text: str) -> dict:
    """'A:B' or 'A:B:share' (share of A's planned spend, 0-1; default 0.2)."""
    parts = text.split(":")
    if len(parts) not in (2, 3) or not all(parts[:2]):
        raise ScenarioError(
            "E_SCENARIO_REQUEST",
            f"--shift {text!r}: write FROM:TO or FROM:TO:SHARE, e.g. meta:tiktok:0.2.",
        )
    try:
        share = float(parts[2]) if len(parts) == 3 else TESTED_SHARE
    except ValueError:
        raise ScenarioError(
            "E_SCENARIO_REQUEST", f"--shift {text!r}: SHARE isn't a number."
        ) from None
    return {"kind": "shift", "from": parts[0], "to": parts[1], "share": share}


def requests(
    totals: list[float] | None, pauses: list[str] | None, shifts: list[str] | None
) -> list[dict]:
    """The request list from CLI options; empty means the standard set."""
    out = [{"kind": "total", "factor": float(f)} for f in totals or []]
    out += [{"kind": "pause", "channel": c} for c in pauses or []]
    out += [parse_shift(s) for s in shifts or []]
    return out


def standard(chans: list[str], plan_spend: np.ndarray) -> list[dict]:
    """The report's set: the tested totals and a pause of each channel with planned spend."""
    out: list[dict] = [{"kind": "total", "factor": f} for f in TESTED_TOTALS]
    out += [{"kind": "pause", "channel": c} for j, c in enumerate(chans) if plan_spend[j] > 0]
    return out


def resolve(req: dict, chans: list[str], plan_spend: np.ndarray) -> dict:
    """{id, name, kind, request, multipliers, size}: one request on the decision's channels.
    Raises ScenarioError for what can't be stated."""
    live = [c for j, c in enumerate(chans) if plan_spend[j] > 0]

    def known(c: str) -> None:
        if c not in chans:
            raise ScenarioError(
                "E_SCENARIO_CHANNEL",
                f"No channel {c!r} in the fit (channels: {', '.join(chans)}).",
            )
        if c not in live:
            raise ScenarioError(
                "E_SCENARIO_NO_SPEND",
                f"{c} has no planned spend over the decision's weeks, so there is nothing to "
                "pause or move.",
            )

    k = req["kind"]
    if k == "total":
        f = float(req["factor"])
        if not (math.isfinite(f) and 0 <= f <= MAX_MULT) or abs(f - 1) < 1e-12:
            raise ScenarioError(
                "E_SCENARIO_SIZE",
                f"--total {f:g}: give a factor from 0 to {MAX_MULT:g}, not 1 (e.g. 0.8 cuts 20%).",
            )
        side = [t for t in TESTED_TOTALS if (t < 1) == (f < 1)]
        size = (
            "tested"
            if any(abs(f - t) < 1e-9 for t in TESTED_TOTALS)
            else ("between_tested" if min(side) <= f <= max(side) else "untested")
        )
        pct = round((f - 1) * 100, 6)
        return {
            "id": f"total.x{f:g}",
            "name": f"{'cut' if f < 1 else 'raise'} the total by {abs(pct):g}%, mix kept",
            "kind": "total",
            "request": {"factor": f},
            "multipliers": {c: f for c in live},
            "size": size,
        }
    if k == "pause":
        c = req["channel"]
        known(c)
        return {
            "id": f"pause.{c}",
            "name": f"pause {c}",
            "kind": "pause",
            "request": {"channel": c},
            "multipliers": {c: 0.0},
            "size": "tested",
        }
    if k == "shift":
        a, b, share = req["from"], req["to"], float(req["share"])
        known(a)
        if b not in chans:
            known(b)
        if a == b:
            raise ScenarioError("E_SCENARIO_REQUEST", f"--shift {a}:{b}: two different channels.")
        if not (math.isfinite(share) and 0 < share <= 1):
            raise ScenarioError(
                "E_SCENARIO_SIZE", f"--shift share {share:g}: give a share above 0, at most 1."
            )
        sa, sb = float(plan_spend[chans.index(a)]), float(plan_spend[chans.index(b)])
        if sb <= 0:
            raise ScenarioError(
                "E_SCENARIO_NO_SPEND",
                f"{b} has no planned spend, so a shift into it has no response curve to start "
                "from (the model can't say what a new channel would do).",
            )
        mb = 1 + share * sa / sb
        if mb > MAX_MULT:
            raise ScenarioError(
                "E_SCENARIO_SIZE",
                f"Moving {share:.0%} of {a} to {b} takes {b} to {mb:.1f}x its planned spend; "
                f"scenarios stop at {MAX_MULT:g}x (past that the curve is a guess).",
                hint="Move a smaller share.",
            )
        return {
            "id": f"shift.{a}.{b}.{share:g}",
            "name": f"move {share:.0%} of {a}'s spend to {b}",
            "kind": "shift",
            "request": {"from": a, "to": b, "share": share},
            "multipliers": {a: 1 - share, b: mb},
            "size": "tested" if abs(share - TESTED_SHARE) < 1e-9 else "untested",
        }
    raise ScenarioError("E_SCENARIO_REQUEST", f"unknown scenario kind {k!r}")


def direction(kind: str, spend_added: float) -> str:
    """The holdout's groups (D698): shifts are flat, otherwise by the spend change."""
    if kind == "shift":
        return "flat"
    return "up" if spend_added > 0 else "down"


# --- the arithmetic ------------------------------------------------------------------------


def scenario_draws(ctx, mults: dict[str, float]) -> tuple[np.ndarray, np.ndarray, float]:
    """(profit gain per draw, revenue change per draw, spend added) of `mults` over the
    decision's horizon and carryover, on the re-plan's widened response model (as
    `bench/scenarios/scen_dev.scenario_draws`, which the holdout scored)."""
    pb, model = ctx.problem, ctx.model
    chans = list(model.channels)
    levels = sorted({1.0, *(float(m) for m in mults.values())})
    t = np.asarray(
        model.curves.decision_table(pb.start, pb.end, pb.decision.tail_weeks, levels), float
    )  # (N, M, K)
    one = levels.index(1.0)
    rev = np.zeros(t.shape[0])
    added = 0.0
    for c, m in mults.items():
        j = chans.index(c)
        rev += t[:, j, levels.index(float(m))] - t[:, j, one]
        added += float(pb.plan_spend[j]) * (float(m) - 1.0)
    return rev - added, rev, added


def _q(x: np.ndarray, lv: str) -> list[float]:
    a = (1 - float(lv)) / 2
    return [float(v) for v in np.quantile(x, [a, 1 - a])]


def recalibrated_median(gains: np.ndarray, pits) -> float:
    """The draws' quantile at R^-1(0.5): the centre the recalibrated ranges sit around (the
    smallest PIT whose R reaches 0.5, as `core.recalibrated_range`'s lower end). Not judged
    on its own; the holdout judged the 50/80/90% ranges."""
    x = core._pits(pits)
    i = int(np.ceil(0.5 * len(x) - 1e-9)) - 1
    return float(np.quantile(np.asarray(gains, float), float(x[min(max(i, 0), len(x) - 1)])))


def profit_summary(gains: np.ndarray, group: str) -> dict:
    """Raw and recalibrated (the direction's frozen map) statements of a scenario's profit
    gain draws."""
    g = np.asarray(gains, float)
    pits = calibration()["groups"][group]["pits"]
    chance = float((g > 0).mean())
    return {
        "mean": float(g.mean()),
        "median": float(np.median(g)),
        "raw": {
            "median": float(np.median(g)),
            "ranges": {lv: _q(g, lv) for lv in LEVELS},
            "chance_gain": chance,
        },
        "recalibrated": {
            "median": recalibrated_median(g, pits),
            "ranges": {lv: core.recalibrated_range(g, float(lv), pits) for lv in LEVELS},
            "chance_gain": core.recalibrated_chance(chance, pits),
        },
    }


def holdout_for(sc: dict, group: str) -> dict:
    """What D699 measured: the kind's own rows when this size was tested, else the
    direction's."""
    g = calibration()["groups"][group]
    key = {"total": f"total x{sc['request'].get('factor', 0):g}", "pause": "pause"}.get(
        sc["kind"], "shift"
    )
    by = g["holdout_by_kind"].get(key) if sc["size"] == "tested" else None
    m = by or g["holdout"]
    return {
        "measured_on": "kind" if by else "direction",
        "rows": m["n"],
        "recalibrated_cover": {lv: m[f"recal{int(float(lv) * 100)}"] for lv in LEVELS},
        "raw_cover": {lv: m[f"raw{int(float(lv) * 100)}"] for lv in LEVELS},
        "kpi_raw_cover90": g["holdout_kpi_raw90"],
    }


DIRECTION_WORDS = {"down": "cuts and pauses", "up": "raises", "flat": "shifts"}


def state(ctx, d, sc: dict, valued: bool) -> dict:
    """One scenario's statement (contracts.scenario.Scenario as JSON)."""
    pb = ctx.problem
    planned = float(np.asarray(pb.plan_spend, float).sum())
    gains, rev, added = scenario_draws(ctx, sc["multipliers"])
    grp = direction(sc["kind"], added)
    dk = rev / float(d.revenue_per_kpi)
    notes = []
    if sc["size"] == "between_tested":
        notes.append(
            "This size sits between two sizes the holdout tested in its direction (cuts x0.8 "
            "and x0.9, raises x1.1 and x1.25); its reliability is the direction's."
        )
    elif sc["size"] == "untested":
        notes.append(
            "The holdout didn't test a change this size (it tested totals x0.8, x0.9, x1.1 and "
            "x1.25, single pauses and 20% shifts): the direction's map is applied, but how it "
            "holds here is not measured."
        )
    if any(m > 1.5 for m in sc["multipliers"].values()):
        notes.append(
            "A channel goes past 1.5x its planned spend, beyond most of what the data saw."
        )
    return {
        "id": sc["id"],
        "name": sc["name"],
        "kind": sc["kind"],
        "request": sc["request"],
        "direction": grp,
        "size": sc["size"],
        "multipliers": {c: float(m) for c, m in sc["multipliers"].items()},
        "spend_change": float(added),
        "spend_change_pct": float(added / planned * 100) if planned > 0 else 0.0,
        "kpi_change": {
            "median": float(np.median(dk)),
            "ranges": {lv: _q(dk, lv) for lv in KPI_LEVELS},
        },
        "profit_change": profit_summary(gains, grp) if valued else None,
        "holdout": holdout_for(sc, grp),
        "notes": notes,
    }


def scenarios_for_advice(session, advice_run_id: str, reqs: list[dict]) -> dict[str, Any]:
    """The scenarios (contracts.scenario.ScenarioSet as JSON) of `reqs` (empty: the
    standard set) on advice run `advice_run_id`'s decision. Computes only."""
    from caliper.contracts.scenario import ScenarioSet

    try:
        dc = decision(session, advice_run_id)
    except ForecastError as exc:
        if exc.code != "E_FORECAST_NO_PLAN":
            raise
        raise ScenarioError(
            "E_SCENARIO_ADVICE",
            f"Advice run {advice_run_id} was made without --gate, so it has no shipped "
            "re-plan's decision to state scenarios on.",
            hint="Run `caliper recommend-test <fit> --gate 0.8` and pass that run.",
        ) from exc
    ctx, d, wk, spec, opt = dc.ctx, dc.d, dc.wk, dc.spec, dc.opt
    chans = list(ctx.model.channels)
    ps = np.asarray(ctx.problem.plan_spend, float)
    if not (ps > 0).any():
        raise ScenarioError(
            "E_SCENARIO_NO_SPEND",
            "Today's plan has no spend over the decision's weeks, so there is nothing to change.",
        )
    use = reqs or standard(chans, ps)
    resolved = [resolve(r, chans, ps) for r in use]
    seen: set[str] = set()
    resolved = [r for r in resolved if not (r["id"] in seen or seen.add(r["id"]))]
    valued = bool(spec.kpi_is_revenue) or wk.revenue_per_kpi is not None
    kpi90 = {g: calibration()["groups"][g]["holdout_kpi_raw90"] for g in ("down", "up", "flat")}
    kpi_note = (
        "The KPI change's ranges are the raw posterior's (not recalibrated): on the holdout its "
        f"90% ranges held {kpi90['down']:.0%} (cuts, pauses), {kpi90['up']:.0%} (raises) and "
        f"{kpi90['flat']:.0%} (shifts) of the time, so they are too narrow."
    )
    if valued:
        caveats = [
            "Recalibrated numbers use maps learned on simulated brands and passed once on 74 "
            "fresh ones (D699); on a real brand they are an assumption. On those brands the "
            "model under-rated what spend changes do at the margin: cuts and pauses tended to "
            "lose more, and raises to gain more, than the raw numbers say.",
            "After the map, raises and shifts still held the truth slightly less often than "
            "stated (90% ranges: raises 82%, shifts 87%); for shifts the recalibrated chance of "
            "a gain was only barely better than the raw one, within noise. Weakest on "
            "direct-to-consumer brands' raises (44% at 90%).",
            kpi_note,
        ]
    else:
        caveats = [
            f"{spec.kpi} has no value per unit, so there is no profit change or chance of a "
            "gain: only the KPI change.",
            kpi_note,
        ]
    caveats.append(
        "A scenario is a what-if, not advice: the suggested shift is the report's budget section."
    )
    if not as_tested(opt):
        caveats.append(
            "The advice run used settings other than the shipped re-plan's, which is what the "
            "holdout measured; its measured coverage may not carry over."
        )
    if dc.diag.get("converged") is False:
        caveats.insert(0, "The fit didn't converge: treat every number here as unreliable.")
    s0, h, tail = dc.start_week, int(dc.dec.horizon_weeks), int(dc.dec.tail_weeks)
    cal = calibration()
    out = ScenarioSet(
        data_end=dc.daily.dates[-1].isoformat(),
        kpi=spec.kpi,
        kpi_is_revenue=bool(spec.kpi_is_revenue),
        valued=valued,
        currency=opt.currency,
        fit_run_id=dc.fit_run_id,
        advice_run_id=advice_run_id,
        fit_converged=dc.diag.get("converged"),
        window=_window(wk, s0, h + tail),
        plan_weeks=h,
        carryover_weeks=tail,
        planned_spend={c: float(ps[j]) for j, c in enumerate(chans)},
        scenarios=[state(ctx, d, sc, valued) for sc in resolved],
        method={
            "draws": "the shipped re-plan's widened response model, per posterior draw: D624, D697",
            "recalibration": f"per direction (cuts and pauses, raises, shifts), "
            f"caliper/forecast/scenario_calibration.json version {cal['version']}: D697, D698, "
            "D699",
        },
        caveats=caveats,
    )
    return out.model_dump(mode="json")


def replay_output(manifest, session) -> dict:
    p = manifest.params
    return scenarios_for_advice(session, p["advice_run_id"], p.get("requests") or [])


def record_scenarios(session, advice_run_id: str, reqs: list[dict], actor, workspace: str):
    """Compute and record the scenarios as a `scenario` analysis run in `workspace` (the
    advice run must belong to it). Returns (run id, scenario set)."""
    from caliper import analyses
    from caliper.db.models import Run
    from caliper.forecast.service import _advice_manifest

    row = session.get(Run, advice_run_id)
    if row is None or (row.workspace_id is not None and row.workspace_id != workspace):
        raise ScenarioError(
            "E_RUN_NOT_FOUND",
            f"No advice run {advice_run_id} in workspace {workspace}.",
            hint="List runs: caliper runs list",
        )
    adv = _advice_manifest(session, advice_run_id)
    rid, out = analyses.record(
        session,
        "scenario",
        adv.data_snapshot_id,
        actor,
        workspace_id=workspace,
        params={"advice_run_id": advice_run_id, "requests": reqs},
        reason="scenario",
    )
    return rid, {**out, "scenario_run_id": rid}

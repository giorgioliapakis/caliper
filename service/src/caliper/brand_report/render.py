"""The report itself: a pure function of what the pipeline collected (D644).

`build(bundle)` returns the report as plain JSON (`report.json`) and as Markdown
(`report.md`). Every number in it is copied or rounded from a step's envelope; the
sentences are templates. Nothing here computes an estimate, and nothing comes from an LLM.
"""

from __future__ import annotations

import math
from typing import Any

#: 2 (D645): `charts`, the chart files written beside report.md.
#: 3 (D646): `goals`, the intake's targets and budget limits (`caliper report --intake`).
#: 4 (D647): `suggestions` (each with a fixed id) and `since_previous`, the comparison with
#: the earlier report and what was done about its suggestions.
#: 5 (D651): an unconverged fit's report withholds the budget shift and the test ranking
#: (`replan.withheld`, `tests.withheld`): no plan, multipliers, gains or test values.
#: 6 (D665): `model_checks`, the sampler and the fit to the KPI. 7 (D666): refit stability.
#: 8 (D667): prior sensitivity. 9 (D685): `twin`, the brand twin's channel leans
#: (`caliper report --twin`), None without one. 10 (D687): the recalibrated model checks.
#: 11 (D693): `predictions`, the dated KPI forecasts and the suggested shift's numbers that
#: `caliper forecast` recorded and the report writes to predictions.json. 12 (D696):
#: `forecast_checks`, the folder's earlier predictions checked against this report's data
#: (`caliper check --as-run`), None when there were none to check. 13 (D700): `scenarios`,
#: the standard budget what-ifs `caliper scenario` recorded (total x0.8-1.25, each channel
#: paused), recalibrated per direction.
REPORT_VERSION = "13"

#: Why a section is withheld (`replan.withheld`, `tests.withheld`).
WITHHELD_UNCONVERGED = "not_converged"

#: The budget limits Caliper's confident re-plan was chosen with (D356, D624).
DEFAULT_GROWTH, DEFAULT_CUT = 1.5, 0.5

ADVICE_FALLBACK = (
    "Advice only: this ranking is the model's own estimate of what each test is worth; on "
    "simulated brands it has not picked a better channel to test than chance (D643)."
)


# --- formatting ------------------------------------------------------------------------


def money(x: float | None, cur: str = "") -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    unit = f"{cur} " if cur else ""
    if a >= 1e9:
        return f"{sign}{unit}{a / 1e9:.2f}bn"
    if a >= 1e6:
        return f"{sign}{unit}{a / 1e6:.2f}m"
    if a >= 1e4:
        return f"{sign}{unit}{a / 1e3:.0f}k"
    return f"{sign}{unit}{a:,.0f}"


def money_in(cur: str):
    return lambda x: money(x, cur)


def count(x: float | None) -> str:
    """A KPI count (orders, sign-ups), abbreviated like money but with no currency."""
    return money(x)


def ratio(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def _interval(block: dict[str, Any]) -> tuple[float | None, float | None, str]:
    """The interval the product decides on: the calibrated one when the fit has it, else
    the model's own (the estimates' `decision_interval`)."""
    cal = block.get("calibrated_interval")
    if block.get("decision_interval") == "calibrated" and cal:
        return cal.get("ci_low"), cal.get("ci_high"), "calibrated"
    return block.get("ci_low"), block.get("ci_high"), "model"


def _step(bundle: dict[str, Any], name: str) -> dict[str, Any] | None:
    for s in bundle.get("steps", []):
        if s["step"] == name:
            return s
    return None


def _data(bundle: dict[str, Any], name: str) -> dict[str, Any]:
    s = _step(bundle, name)
    return (s or {}).get("data") or {}


# --- the report as data -----------------------------------------------------------------


def _channels(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    est = _data(bundle, "estimates").get("channels") or {}
    trust = {c["channel"]: c for c in (_data(bundle, "trust").get("claims") or [])}
    ready = {c["channel"]: c for c in (_data(bundle, "readiness").get("channels") or [])}
    out = []
    for ch, blk in sorted(est.items()):
        roi, mroi, con = blk.get("roi") or {}, blk.get("mroi") or {}, blk.get("contribution") or {}
        lo, hi, which = _interval(roi)
        mlo, mhi, mwhich = _interval(mroi)
        clo, chi, cwhich = _interval(con)
        t = trust.get(ch) or {}
        r = ready.get(ch) or {}
        out.append(
            {
                "channel": ch,
                "roi": roi.get("estimate"),
                "roi_low": lo,
                "roi_high": hi,
                "roi_interval": which,
                "roi_model_low": roi.get("ci_low"),
                "roi_model_high": roi.get("ci_high"),
                "mroi": mroi.get("estimate"),
                "mroi_low": mlo,
                "mroi_high": mhi,
                "mroi_interval": mwhich,
                "contribution": con.get("estimate"),
                "contribution_low": clo,
                "contribution_high": chi,
                "contribution_interval": cwhich,
                "decision_ready": roi.get("decision_ready"),
                "decision_ready_reason": roi.get("decision_ready_reason"),
                "trust_grade": t.get("grade"),
                "trust_reason": t.get("grade_reason"),
                "readiness": r.get("status"),
                "readiness_action": r.get("action"),
            }
        )
    return out


def _unconverged(bundle: dict[str, Any]) -> bool:
    return (_data(bundle, "fit").get("diagnostics") or {}).get("converged") is False


def _replan(bundle: dict[str, Any], withhold: bool = False) -> dict[str, Any] | None:
    """The confident re-plan. `withhold` (an unconverged fit, D651): only today's planned
    spend is kept, so nothing in the report reads as a plan from a model that failed."""
    adv = _data(bundle, "advice")
    g = adv.get("gated")
    if not g:
        return None
    today = (adv.get("today") or {}).get("planned_spend") or {}
    dec = adv.get("decision") or {}
    if withhold:
        return {
            "withheld": WITHHELD_UNCONVERGED,
            "gate": g.get("threshold"),
            "moves": False,
            "sentence": None,
            "gain_bad_case": None,
            "gain_mean": None,
            "chance_gain": None,
            "horizon_weeks": dec.get("horizon_weeks"),
            "channels": [
                {"channel": ch, "planned_spend_today": today.get(ch)}
                for ch in sorted((g.get("spend") or {}).keys() | today.keys())
            ],
            "not_informed": [],
            "width_unknown": [],
        }
    moves = []
    for ch, new in sorted((g.get("spend") or {}).items()):
        old = today.get(ch)
        moves.append(
            {
                "channel": ch,
                "planned_spend_today": old,
                "planned_spend_new": new,
                "multiplier": (g.get("multipliers") or {}).get(ch),
                "changed": ch in (g.get("changed") or []),
                "forced": ch in (g.get("forced") or []),
                "not_informed": ch in (g.get("not_informed") or []),
            }
        )
    out = {
        "withheld": None,
        "gate": g.get("threshold"),
        "moves": bool(g.get("moves")),
        "sentence": g.get("sentence"),
        "gain_bad_case": g.get("gain_bad_case"),
        "gain_mean": g.get("gain_mean"),
        "chance_gain": g.get("chance_gain"),
        "horizon_weeks": dec.get("horizon_weeks"),
        "channels": moves,
        "not_informed": list(g.get("not_informed") or []),
        "width_unknown": list(g.get("width_unknown") or []),
    }
    if g.get("guard") is not None:  # the loss guard (D678); absent from earlier runs
        out["guard"] = g["guard"]
    return out


def _predictions(bundle: dict[str, Any], withhold: bool = False) -> dict[str, Any] | None:
    """The forecast step's predictions (D693), as `caliper forecast` recorded them; None
    when it didn't run (no re-plan, or a report before it). `withhold` (an unconverged
    fit): no numbers, as for the budget shift."""
    st = _step(bundle, "forecast")
    if withhold:
        return {"withheld": WITHHELD_UNCONVERGED, "ok": None}
    if st is None:
        return None
    if not st.get("ok"):
        return {"withheld": None, "ok": False, "errors": st.get("errors") or []}
    d = st.get("data") or {}
    return {
        "withheld": None,
        "ok": True,
        "run_id": d.get("run_id"),
        "file": "predictions.json",
        "issued_on": d.get("issued_on"),
        "data_end": d.get("data_end"),
        "kpi_forecasts": [
            {k: f.get(k) for k in ("id", "plan", "window", "median", "ranges", "band", "centre")}
            for f in d.get("kpi_forecasts") or []
        ],
        "shift": None
        if d.get("shift") is None
        else {
            k: d["shift"].get(k)
            for k in (
                "window",
                "plan_weeks",
                "carryover_weeks",
                "gain_mean",
                "gain_median",
                "ranges",
                "chance_gain",
                "reliability",
            )
        },
        "caveats": list(d.get("caveats") or []),
    }


def _scenarios(bundle: dict[str, Any], withhold: bool = False) -> dict[str, Any] | None:
    """The scenario step's what-ifs (D700), as `caliper scenario` recorded them; None when
    it didn't run (no advice run, or a report before it). `withhold` (an unconverged fit):
    no numbers, as for the budget shift."""
    st = _step(bundle, "scenario")
    if withhold:
        return {"withheld": WITHHELD_UNCONVERGED, "ok": None}
    if st is None:
        return None
    if not st.get("ok"):
        return {"withheld": None, "ok": False, "errors": st.get("errors") or []}
    d = st.get("data") or {}
    keep = ("id", "name", "kind", "direction", "size", "multipliers", "spend_change",
            "spend_change_pct", "kpi_change", "profit_change", "holdout", "notes")  # fmt: skip
    return {
        "withheld": None,
        "ok": True,
        "run_id": d.get("run_id"),
        "valued": d.get("valued"),
        "window": d.get("window"),
        "plan_weeks": d.get("plan_weeks"),
        "carryover_weeks": d.get("carryover_weeks"),
        "scenarios": [{k: x.get(k) for k in keep} for x in d.get("scenarios") or []],
        "caveats": list(d.get("caveats") or []),
    }


def _forecast_checks(bundle: dict[str, Any]) -> dict[str, Any] | None:
    """The check step (D696): the predictions earlier reports left in the output folder,
    checked against this report's data under the spend that ran. None when there were none
    (or `--no-check`). Not withheld on an unconverged fit: the forecasts are the earlier
    fits', and this fit plays no part in checking them."""
    st = _step(bundle, "check")
    if st is None:
        return None
    if not st.get("ok"):
        return {"ok": False, "errors": st.get("errors") or [], "warnings": []}
    d = st.get("data") or {}
    counted = set(d.get("counted") or [])
    return {
        "ok": True,
        "ledger": d.get("ledger"),
        "prediction_sets": d.get("prediction_sets"),
        "checked": [
            {**e, "counted": e.get("key") in counted}
            for e in d.get("checked") or []
            if e.get("status") != "not_covered"
        ],
        #: forecasts whose window began before this data starts (can't be checked with it)
        "not_covered": sum(1 for e in d.get("checked") or [] if e.get("status") == "not_covered"),
        "summary": d.get("summary"),
        "warnings": [
            {k: w.get(k) for k in ("code", "message")}
            for w in st.get("warnings") or []
            if w.get("code") != "W_CHECK_DATA"  # this data's own warnings are shown above
        ],
    }


def _tests(bundle: dict[str, Any], withhold: bool = False) -> dict[str, Any] | None:
    """The test advice. `withhold` (an unconverged fit, D651): no ranking and no values,
    which are the failed model's own estimates of what each test is worth."""
    adv = _data(bundle, "advice")
    if not adv:
        return None
    if withhold:
        return {
            "withheld": WITHHELD_UNCONVERGED,
            "advice_note": adv.get("advice_note") or ADVICE_FALLBACK,
            "warnings": [],
            "headline": None,
            "candidates": [],
        }
    return {
        "withheld": None,
        "advice_note": adv.get("advice_note") or ADVICE_FALLBACK,
        "warnings": [
            p
            for p in (_step(bundle, "advice") or {}).get("warnings") or []
            if p.get("code") != "W_VOI_ADVICE_ONLY"  # the advice note says it already
        ],
        "headline": adv.get("headline"),
        "candidates": [
            {
                "key": (c.get("candidate") or {}).get("key"),
                "sentence": c.get("sentence"),
                "worth_it": c.get("worth_it"),
            }
            for c in (adv.get("candidates") or [])
        ],
    }


def _verdict(lo: float | None, hi: float | None, target: float | None) -> str:
    """Whether a channel's decision range clears a target in ROI units: `meets` (even its
    low end does), `misses` (even its high end doesn't), `unclear` (it spans the target)."""
    if any(x is None or not math.isfinite(x) for x in (lo, hi, target)):
        return "unknown"
    if lo >= target:
        return "meets"
    if hi < target:
        return "misses"
    return "unclear"


def _goals(bundle: dict[str, Any], rep: dict[str, Any]) -> dict[str, Any] | None:
    """The intake's targets, each channel's ROI range against them, and the budget limits
    the re-plan used (D646). A target is compared in the report's ROI units: a cost per KPI
    unit becomes value (or KPI units) per unit spent."""
    g = bundle.get("goals")
    if not g:
        return None
    targets = []
    if g.get("target_roi") is not None:
        targets.append({"kind": "roi", "target": g["target_roi"], "roi_units": g["target_roi"]})
    cost = g.get("target_cost_per_kpi")
    if cost is not None:
        rpk = rep.get("revenue_per_kpi")
        units = None if rep.get("kpi_is_revenue") else (rpk / cost if rpk else 1 / cost)
        targets.append({"kind": "cost_per_kpi", "target": cost, "roi_units": units})
    for t in targets:
        t["channels"] = [
            {
                "channel": c["channel"],
                "verdict": "not_applicable"
                if t["roi_units"] is None
                else _verdict(c["roi_low"], c["roi_high"], t["roi_units"]),
                "interval": c["roi_interval"],
            }
            for c in rep["channels"]
        ]
    keep = (
        "intake",
        "target_roi",
        "target_cost_per_kpi",
        "monthly_budget",
        "max_channel_growth",
        "min_channel_cut",
        "fixed_channels",
        "limits",
    )
    return {**{k: g.get(k) for k in keep}, "targets": targets}


def _data_warnings(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """The validation and load warnings, each once (a load validates again)."""
    seen, out = set(), []
    for name in ("validate", "load"):
        for p in (_step(bundle, name) or {}).get("warnings") or []:
            key = (p.get("code"), p.get("message"))
            if key not in seen:
                seen.add(key)
                out.append(p)
    return out


def _refit_stability(bundle: dict[str, Any]) -> dict[str, Any]:
    """The trust report's refit without the last weeks (D666), or why it is missing."""
    tr = _step(bundle, "trust")
    td = _data(bundle, "trust")
    rs = td.get("refit_stability") if tr is not None and tr.get("ok") else None
    if tr is None:
        missing = "not run (--no-trust)"
    elif not tr.get("ok"):
        missing = "the trust report failed"
    elif td.get("status") == "refused":
        missing = "the trust report was refused"
    elif rs is None:
        missing = "the trust report has no refit stability (made before it existed)"
    elif rs.get("status") != "ok":
        missing = f"the refit was {rs.get('status')}: {rs.get('reason')}"
    else:
        missing = None
    return {
        "dropped_weeks": None if rs is None else rs.get("dropped_weeks"),
        "channels": [] if rs is None else rs.get("channels") or [],
        "limits": None if rs is None else rs.get("limits"),
        "rhat_max": None if rs is None else rs.get("rhat_max"),
        "refit_settled": None if rs is None else rs.get("refit_settled"),
        "rhat_limit": None if rs is None else rs.get("rhat_limit"),
        "warnings": [] if rs is None else rs.get("warnings") or [],
        "missing": missing,
        **({"recent_spend": rs["recent_spend"]} if rs and "recent_spend" in rs else {}),
    }


def _prior_sensitivity(bundle: dict[str, Any]) -> dict[str, Any]:
    """The trust report's refit under a more sceptical ROI prior (D667), or why it is
    missing."""
    tr = _step(bundle, "trust")
    td = _data(bundle, "trust")
    ps = td.get("prior_sensitivity") if tr is not None and tr.get("ok") else None
    if tr is None:
        missing = "not run (--no-trust)"
    elif not tr.get("ok"):
        missing = "the trust report failed"
    elif td.get("status") == "refused":
        missing = "the trust report was refused"
    elif ps is None:
        missing = "the trust report has no prior sensitivity (made before it existed)"
    elif ps.get("status") != "ok" and not ps.get("channels"):
        missing = f"the refit was {ps.get('status')}: {ps.get('reason')}"
    else:
        missing = None
    keys = ("shift_sigmas", "limits", "rhat_max", "refit_settled", "rhat_limit", "status")
    return {
        **{k: None if ps is None else ps.get(k) for k in keys},
        "channels": [] if ps is None else ps.get("channels") or [],
        "warnings": [] if ps is None else ps.get("warnings") or [],
        "missing": missing,
        **({"notes": ps["notes"]} if ps and "notes" in ps else {}),
    }


def _model_checks(
    bundle: dict[str, Any], with_refit: bool = True, with_prior: bool = True
) -> dict[str, Any] | None:
    """The table-stakes checks (D665): the fit's sampler health, with the limits its
    `converged` uses, and the trust report's in-sample and held-out-weeks fit; with
    `with_refit` (version 7, D666) its refit without the last weeks, with `with_prior`
    (version 8, D667) its refit under a more sceptical prior. None when no fit ran."""
    from caliper.diagnostics import DEFAULT_THRESHOLDS

    th = DEFAULT_THRESHOLDS
    if _step(bundle, "fit") is None:
        return None
    diag = _data(bundle, "fit").get("diagnostics") or {}
    tr = _step(bundle, "trust")
    fc = _data(bundle, "trust").get("fit_checks") if tr is not None and tr.get("ok") else None
    if tr is None:
        missing = "not run (--no-trust)"
    elif not tr.get("ok"):
        missing = "the trust report failed"
    elif fc is None:
        missing = (
            "the trust report was refused, so it has no fit checks"
            if _data(bundle, "trust").get("status") == "refused"
            else "the trust report has no fit checks (made before they existed)"
        )
    else:
        missing = None
    out = {
        "sampler": {
            "rhat_max": diag.get("rhat_max"),
            "ess_bulk_min": diag.get("ess_bulk_min"),
            "ess_tail_min": diag.get("ess_tail_min"),
            "divergences": diag.get("divergences"),
            "limits": {
                "rhat_max": th.rhat_max,
                "ess_bulk_min": th.ess_bulk_min,
                "ess_tail_min": th.ess_tail_min,
                "divergences_max": th.divergences_max,
            },
        },
        "in_sample": None if fc is None else fc.get("in_sample"),
        "held_out": None if fc is None else fc.get("held_out"),
        **({"adopted": fc["adopted"]} if fc and "adopted" in fc else {}),
        "warnings": [] if fc is None else fc.get("warnings") or [],
        "fit_checks_missing": missing,
    }
    if with_refit:
        out["refit_stability"] = _refit_stability(bundle)
    if with_refit and with_prior:
        out["prior_sensitivity"] = _prior_sensitivity(bundle)
    return out


#: What the look-alike leans do and don't establish (D684), said wherever they are shown.
TWIN_LIMITS = (
    "On simulated brands, where look-alikes leaned on a channel, the model's error on the "
    "brand itself went the same way about 3 times in 4 (41 of 55 in a test whose rules were "
    "published first, D684), better than a fixed list by channel type (30). Counting only "
    "brands whose own fit converged, as this report's must for a budget shift, it was 15 of "
    "22, against 12 for the fixed list. It is a direction, not a size: the look-alikes' "
    "error level did not predict the brand's (D683). It was tested on the simulator's "
    "multi-channel retail brands (and reported on 4 direct-to-consumer ones), not on other "
    "kinds of business or other generators' brands (where 2 of 6 matched in development); "
    "on ordinary brands it did no better than the fixed list, and much of its edge came "
    "from brands whose fits never settled."
)
#: The tested threshold (`caliper.contracts.twin.LEAN_THRESHOLD`), as "over N% one way".
_TWIN_LEAN_PCT = 22


def _twin(bundle: dict[str, Any], rep: dict[str, Any]) -> dict[str, Any] | None:
    """The brand twin's channel leans (D685), from `twin_leans.json` (`caliper report --twin`;
    its contract has already checked each lean and `validated` follow from its numbers).
    Shown only when the file describes this report's data, was built as D684 tested it, and
    this report fitted the model the twins were fitted with (the default spec); a channel
    calibrated on a test shows no lean (the test speaks for it). Cautions name a budget move
    against a lean (a cut to a channel look-alikes say the model under-rates, a raise to
    one it over-rates)."""
    t = bundle.get("twin")
    if not t:
        return None
    doc = t.get("leans") or {}
    ds = doc.get("dataset") or {}
    load = _data(bundle, "load")
    mismatch = []
    if load:
        if ds.get("start") != load.get("first_day"):
            mismatch.append(f"it starts on {ds.get('start')}, this data on {load.get('first_day')}")
        if ds.get("n_days") != load.get("days"):
            mismatch.append(f"it has {ds.get('n_days')} days, this data {load.get('days')}")
        if ds.get("n_geos") != load.get("geos"):
            mismatch.append(f"it has {ds.get('n_geos')} regions, this data {load.get('geos')}")
        if ds.get("kpi_name") != rep.get("kpi"):
            mismatch.append(f"its KPI is {ds.get('kpi_name')}, this data's {rep.get('kpi')}")
        mine = {
            c.get("channel_id")
            for c in load.get("channels") or []
            if (c.get("spend_in_geos") or 0) > 0
        }
        theirs = set(ds.get("channels") or [])
        if mine != theirs:
            diff = sorted(mine ^ theirs)
            mismatch.append(f"its channels differ from this data's ({', '.join(diff)})")
    fit_differs = []
    origin = (rep.get("spec") or {}).get("origin")
    if load and origin != "default":
        fit_differs.append(
            "this report fitted a model spec it was given (--spec); the look-alikes were "
            "fitted with the default one"
        )
    cal = (rep.get("fit") or {}).get("calibration") or {}
    calibrated = {x.get("channel") for x in cal.get("channels") or []}
    shown = bool(load) and not mismatch and bool(doc.get("validated")) and not fit_differs
    chans = []
    for c in doc.get("channels") or []:
        lean = c.get("lean") if shown else None
        why = None
        if shown and c.get("channel") in calibrated:
            lean, why = None, "calibrated"
        elif (
            shown
            and lean == "none"
            and (c.get("twins_scored") or 0) < (doc.get("min_twins_scored") or 0)
        ):
            why = "too_few_scored"
        chans.append(
            {
                "channel": c.get("channel"),
                "type": c.get("type"),
                "type_source": c.get("type_source"),
                "twins_scored": c.get("twins_scored"),
                "lean": lean,
                "no_lean_because": why,
            }
        )
    cautions = []
    rp = rep.get("replan") or {}
    if shown and rp.get("moves") and not rp.get("withheld"):
        lean = {c["channel"]: c["lean"] for c in chans}
        for c in rp.get("channels") or []:
            mult = c.get("multiplier")
            if not (c.get("changed") or c.get("forced")) or mult is None:
                continue
            ln = lean.get(c["channel"])
            if mult < 1 and ln == "under":
                cautions.append({"channel": c["channel"], "move": "cut", "lean": "under"})
            elif mult > 1 and ln == "over":
                cautions.append({"channel": c["channel"], "move": "raise", "lean": "over"})
    return {
        "file": t.get("file"),
        "evidence": doc.get("evidence"),
        "salt": doc.get("salt"),
        "fits": doc.get("fits"),
        "lean_threshold": doc.get("lean_threshold"),
        "validated": bool(doc.get("validated")),
        "not_validated_because": list(doc.get("not_validated_because") or []),
        "checked": bool(load),
        "matches_data": bool(load) and not mismatch,
        "mismatch": mismatch,
        "fit_differs": fit_differs,
        "shown": shown,
        "described": list(doc.get("described") or []),
        "channels": chans,
        "cautions": cautions,
    }


def twin_not_shown_because(tw: dict[str, Any]) -> list[str]:
    """Why a report's look-alike leans aren't shown (empty when they are)."""
    if tw.get("shown"):
        return []
    if not tw.get("checked"):
        return ["this report stopped before loading the data, so the file couldn't be checked"]
    return [*tw["mismatch"], *tw["not_validated_because"], *tw["fit_differs"]]


def _twin_md(rep: dict[str, Any]) -> list[str]:
    """The look-alike brands section (D685)."""
    tw = rep.get("twin")
    if not tw:
        return []
    m: list[str] = []
    w = m.append
    w("## Look-alike brands (brand twin)")
    w("")
    f = tw.get("fits") or {}
    w(
        f"Caliper built {f.get('twins')} simulated brands shaped like this data (the "
        '"twins": same calendar, regions, channels, spend patterns and KPI swings, with '
        "returns it chose and so knows), fitted each with the model this report uses by "
        f"default ({f.get('fitted')} fitted, {f.get('converged')} converged) and compared each "
        "channel's estimate with the truth."
    )
    w("")
    if not tw["shown"]:
        why = twin_not_shown_because(tw)
        if tw.get("checked") and tw["mismatch"]:
            head = f"`{tw.get('file')}` was built from different data"
            fix = (
                "Rebuild it from this folder: `caliper-sim twin <folder> --salt <new salt> "
                "--n 4 --fit report --out <dir>`."
            )
        elif tw.get("checked") and tw["not_validated_because"]:
            head = "the look-alikes weren't built the way the leans were tested"
            fix = "Rebuild with `--n 4 --fit report` and no `--sampler`."
        elif tw.get("checked"):
            head = "this report's model isn't the one the look-alikes were fitted with"
            fix = "Run the report without `--spec` to see them."
        else:
            head = "the file couldn't be checked against this data"
            fix = "Fix the failed step and rerun the report with `--twin`."
        w(f"**Not shown: {head}** (" + "; ".join(why) + f"). {fix}")
        w("")
        return m
    words = {"over": "tended to **over-rate** it", "under": "tended to **under-rate** it"}
    w("| Channel | Treated as | On look-alikes the model... | Look-alikes scored |")
    w("|---|---|---|---|")
    for c in tw["channels"]:
        typ = (c.get("type") or "").replace("_", " ")
        if c.get("type_source") == "default":
            typ += " (a guess)"
        said = words.get(c.get("lean") or "", "no clear lean")
        if c.get("no_lean_because") == "calibrated":
            said = "not read: calibrated on your test, which speaks for it"
        elif c.get("no_lean_because") == "too_few_scored":
            said = "not read: too few look-alikes scored it"
        w(f"| {c['channel']} | {typ} | {said} | {c.get('twins_scored')} |")
    w("")
    w(
        f"A lean is shown when the look-alikes' typical miss on a channel is over "
        f"{_TWIN_LEAN_PCT}% one way. "
        + TWIN_LIMITS
        + " Use it as a reason for caution or for a geo test, not to correct a number."
    )
    w("")
    w("What the look-alikes copied from this data:")
    w("")
    for line in tw.get("described") or []:
        w(f"- {line}")
    w("")
    return m


def _twin_cautions_md(rep: dict[str, Any]) -> list[str]:
    tw = rep.get("twin") or {}
    out = []
    for c in tw.get("cautions") or []:
        if c["move"] == "cut":
            out.append(
                f"- Caution: this plan cuts {c['channel']}, which on look-alike brands the model "
                "tended to under-rate (see Look-alike brands); its return may be higher than "
                "estimated, so a geo test before a deep cut is worth considering."
            )
        else:
            out.append(
                f"- Caution: this plan raises {c['channel']}, which on look-alike brands the "
                "model tended to over-rate (see Look-alike brands); its return may be lower "
                "than estimated, so a geo test before a large raise is worth considering."
            )
    return out + ([""] if out else [])


def _runs(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for s in bundle.get("steps", []):
        d = s.get("data") or {}
        rid = d.get("run_id") or d.get("report_run_id")
        if s["step"] == "estimates":
            continue  # a read of the fit, not a run
        out.append(
            {"step": s["step"], "command": s.get("command"), "run_id": rid, "ok": s.get("ok")}
        )
    return out


def build(
    bundle: dict[str, Any],
    with_charts: bool = True,
    with_goals: bool = True,
    with_suggestions: bool = True,
    with_withholding: bool = True,
    with_model_checks: bool = True,
    with_refit_stability: bool = True,
    with_prior_sensitivity: bool = True,
    with_twin: bool = True,
    with_recalibrated: bool = True,
    with_predictions: bool = True,
    with_checks: bool = True,
    with_scenarios: bool = True,
) -> tuple[dict[str, Any], str]:
    """(report.json, report.md) from the collected bundle. `with_charts=False` is the
    version 1 report (D644, no charts), which runs recorded before D645 replay with;
    `with_goals=False` the version 2 report (D645, no `goals`), for runs before D646;
    `with_suggestions=False` the version 3 report (D646), for runs before D647;
    `with_withholding=False` the version 4 report (D647), for runs before D651, which
    printed an unconverged fit's plan and test values under a warning;
    `with_model_checks=False` the version 5 report (D651), for runs before D665;
    `with_refit_stability=False` the version 6 report (D665), for runs before D666;
    `with_prior_sensitivity=False` the version 7 report (D666), for runs before D667;
    `with_twin=False` the version 8 report (D667), for runs before D685;
    `with_recalibrated=False` the version 9 report (D685), for runs before D687 (the
    recalibrated checks themselves are in the trust report's data, which a version 9 run's
    bundle doesn't have); `with_predictions=False` the version 10 report, for runs before
    D693; `with_checks=False` the version 11 report, for runs before D696;
    `with_scenarios=False` the version 12 report, for runs before D700."""
    withhold = with_withholding and _unconverged(bundle)
    ds = bundle.get("dataset") or {}
    load = _data(bundle, "load")
    fit = _data(bundle, "fit")
    failed = bundle.get("failed")
    rep: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "generated_on": bundle.get("generated_on"),
        "source": bundle.get("source"),
        "workspace": bundle.get("workspace"),
        "brand": ds.get("brand"),
        "currency": ds.get("reporting_currency"),
        "kpi": ds.get("kpi"),
        "kpi_is_revenue": ds.get("kpi_is_revenue"),
        "revenue_per_kpi": ds.get("revenue_per_kpi"),
        "complete": bundle.get("failed") is None,
        "failed_step": None
        if failed is None
        else {"step": failed["step"], "errors": failed.get("errors") or []},
        "data": {
            "snapshot_id": load.get("snapshot_id"),
            "first_day": load.get("first_day"),
            "last_day": load.get("last_day"),
            "days": load.get("days"),
            "regions": load.get("geos"),
            "kpi_observed_share": load.get("kpi_observed_share"),
            "controls": load.get("controls"),
            "warnings": _data_warnings(bundle),
        },
        "spec": {
            "origin": _data(bundle, "spec").get("origin"),
            "file": _data(bundle, "spec").get("file"),
            "dropped_channels": _data(bundle, "spec").get("dropped_channels") or [],
        },
        "fit": {
            "run_id": fit.get("run_id"),
            "converged": (fit.get("diagnostics") or {}).get("converged"),
            "problems": (fit.get("diagnostics") or {}).get("problems") or [],
            "calibration": fit.get("calibration"),
            "warnings": [
                *((_step(bundle, "fit") or {}).get("warnings") or []),
                *((_step(bundle, "estimates") or {}).get("warnings") or []),
            ],
            "retried_after": ((_step(bundle, "fit_not_converged") or {}).get("data") or {}).get(
                "run_id"
            ),
        },
        "readiness": {
            "status": _data(bundle, "readiness").get("status"),
            "summary": _data(bundle, "readiness").get("summary"),
        },
        "trust": None
        if _step(bundle, "trust") is None
        else {
            "ok": (_step(bundle, "trust") or {}).get("ok"),
            "errors": (_step(bundle, "trust") or {}).get("errors") or [],
            "status": _data(bundle, "trust").get("status"),
            "summary": _data(bundle, "trust").get("summary"),
            "run_id": _data(bundle, "trust").get("report_run_id"),
        },
        "channels": _channels(bundle),
        "replan": _replan(bundle, withhold),
        "tests": _tests(bundle, withhold),
        "runs": _runs(bundle),
    }
    if with_model_checks:
        rep["model_checks"] = _model_checks(bundle, with_refit_stability, with_prior_sensitivity)
        if not with_refit_stability:
            rep["report_version"] = "6"
        elif not with_prior_sensitivity:
            rep["report_version"] = "7"
        elif not with_twin:
            rep["report_version"] = "8"
        elif not with_recalibrated:
            rep["report_version"] = "9"
        elif not with_predictions:
            rep["report_version"] = "10"
        elif not with_checks:
            rep["report_version"] = "11"
        elif not with_scenarios:
            rep["report_version"] = "12"
    else:
        rep["report_version"] = "5"
    if not with_withholding:
        for k in ("replan", "tests"):
            if rep[k] is not None:
                del rep[k]["withheld"]
        rep["report_version"] = "4"
    if with_twin:
        rep["twin"] = _twin(bundle, rep)
    if with_predictions and with_model_checks and with_recalibrated:
        rep["predictions"] = _predictions(bundle, withhold)
        if with_checks:
            rep["forecast_checks"] = _forecast_checks(bundle)
            if with_scenarios:
                rep["scenarios"] = _scenarios(bundle, withhold)
    if with_goals:
        rep["goals"] = _goals(bundle, rep)
    else:
        rep["report_version"] = "2"
    if with_suggestions:
        from caliper.brand_report.suggestions import derive, track

        rep["suggestions"], rep["since_previous"] = track(
            rep, derive(rep), bundle.get("previous"), bundle.get("actions")
        )
        if not rep["complete"] and bundle.get("previous"):
            # the next report compares with the one before this, not with a failed run
            rep["carried_previous"] = bundle["previous"]
    elif with_goals:
        rep["report_version"] = "3"
    if with_charts:
        rep["charts"] = sorted(chart_files(rep))
    else:
        rep["report_version"] = "1"
    return rep, markdown(rep)


def chart_files(rep: dict[str, Any]) -> dict[str, str]:
    """{file name: SVG}, written to `charts/` beside report.md (D645)."""
    from caliper.brand_report.charts import charts

    return charts(rep, _units(rep))


# --- Markdown ------------------------------------------------------------------------------


def _range(lo, hi, fmt) -> str:
    return f"{fmt(lo)} to {fmt(hi)}"


def _units(rep: dict[str, Any]) -> dict[str, Any]:
    """How the report states returns and contributions, which follow the KPI."""
    cur = rep.get("currency") or ""
    kpi = rep.get("kpi")
    rpk = rep.get("revenue_per_kpi")
    # a count KPI with no value per unit: break-even (1) and money gains don't apply
    unvalued = not rep.get("kpi_is_revenue") and not rpk
    if rep.get("kpi_is_revenue"):
        per, caused, cfmt = f"{cur} of {kpi} per {cur} spent", f"{kpi} caused", money_in(cur)
        valued = ""
    elif rpk:
        per, caused, cfmt = f"{cur} of value per {cur} spent", "value caused", money_in(cur)
        valued = f" Value is {kpi} counted at {ratio(rpk)} {cur} each (dataset.yaml)."
    else:
        per, caused, cfmt = f"{kpi} per {cur} spent", f"{kpi} caused", count
        valued = (
            f" {kpi} isn't revenue and has no value per unit, so returns are in {kpi} per "
            f"{cur}: below 1 does not mean a loss."
        )
    return {
        "per": per,
        "caused": caused,
        "cfmt": cfmt,
        "valued": valued,
        "unvalued": unvalued,
        "ratio": ratio,
        "cur": cur,
        "cunit": cur if (rep.get("kpi_is_revenue") or rpk) else kpi,
    }


def _chart(rep: dict[str, Any], name: str, alt: str) -> list[str]:
    if name in (rep.get("charts") or []):
        alt = alt.replace("[", "(").replace("]", ")")  # a KPI name can't break the link
        return [f"![{alt}](charts/{name})", ""]
    return []


_VERDICT_WORD = {"meets": "meets", "misses": "misses", "unclear": "can't tell yet"}


def _target_name(t: dict[str, Any], rep: dict[str, Any], u: dict[str, Any]) -> str:
    if t["kind"] == "roi":
        return f"a return of at least {ratio(t['target'])} {u['per']}"
    name = f"at most {money(t['target'], u['cur'])} per {rep.get('kpi')}"
    if t.get("roi_units") is not None:
        name += f" (that is, at least {ratio(t['roi_units'])} {u['per']})"
    return name


def _target_short(t: dict[str, Any]) -> str | None:
    """The "In short" line for one target: which channels meet it, miss it, or can't tell."""
    groups: dict[str, list[str]] = {}
    for c in t["channels"]:
        groups.setdefault(c["verdict"], []).append(c["channel"])
    parts = [
        f"{word} for {', '.join(groups[v])}" for v, word in _VERDICT_WORD.items() if groups.get(v)
    ]
    if not parts:
        return None
    what = "return target" if t["kind"] == "roi" else "cost-per-unit target"
    return f"- Your {what}: " + "; ".join(parts) + " (see Your goals)."


def _spend_limit(rep: dict[str, Any]) -> str:
    """How much the re-plan may spend in total, as the report says it."""
    lim = (rep.get("goals") or {}).get("limits") or {}
    if lim.get("all_fixed"):
        return "Every channel's spend is fixed in the intake, so it moves nothing."
    b = lim.get("monthly_budget_used")
    if b is not None:
        return (
            f"It spends at most {money(b, rep.get('currency') or '')} a month in total, the "
            "monthly budget in the intake."
        )
    if lim.get("budget_refused"):
        return (
            "It spends no more in total than today's plan: the intake's monthly budget "
            "couldn't be met (see Your goals)."
        )
    return "It spends no more in total than today's plan."


def _goals_md(rep: dict[str, Any], u: dict[str, Any]) -> list[str]:
    """The "Your goals" section (D646): each channel's ROI range against the intake's
    targets, and the budget limits the re-plan used."""
    g = rep["goals"]
    m: list[str] = ["## Your goals", ""]
    w = m.append
    w(f"From `{g.get('intake')}`.")
    w("")
    if rep["fit"].get("converged") is False and g.get("targets"):
        w("**The model did not converge, so these comparisons inherit its unreliability.**")
        w("")
    for t in g.get("targets") or []:
        w(f"Target: {_target_name(t, rep, u)}.")
        w("")
        if t.get("roi_units") is None:
            w(
                f"- Not applicable: {rep.get('kpi')} is revenue, so a cost per unit doesn't "
                "apply; set `target_roi` instead."
            )
            w("")
            continue
        for c, ch in zip(t["channels"], rep["channels"], strict=True):
            rng = _range(ch["roi_low"], ch["roi_high"], ratio)
            note = (
                ""
                if c["interval"] == "calibrated"
                else " (the model's own range, likely too narrow)"
            )
            v = c["verdict"]
            if v == "meets":
                text = f"meets it: even the low end of its 90% range ({rng}{note}) clears it."
            elif v == "misses":
                text = f"misses it: even the high end of its 90% range ({rng}{note}) falls short."
            elif v == "unclear":
                text = (
                    f"can't tell yet: its 90% range ({rng}{note}) spans the target. A geo test "
                    "is the way to narrow it (skill `design-geo-test`)."
                )
            else:
                text = "no range to compare."
            w(f"- {c['channel']}: {text}")
        w("")
    if g.get("targets"):
        w(
            "These compare each channel's average return over the data's dates with the target. "
            "Whether one more unit of spend would meet it is the next-dollar column above, "
            "whose ranges are wider."
        )
        w("")
    lim = g.get("limits")
    if lim is None or rep.get("tests") is None:
        w("The budget limits weren't applied: the report stopped before the budget shift.")
        w("")
        return m
    grow, cut = g.get("max_channel_growth"), g.get("min_channel_cut")
    w(
        "Budget limits for the budget shift (not shown until the model converges):"
        if (rep.get("replan") or {}).get("withheld")
        else "Budget limits the budget shift used:"
    )
    w("")
    if lim.get("all_fixed"):
        w(
            "- Every modelled channel's spend is fixed in the intake, so the budget shift moves "
            "nothing"
            + (" and the monthly budget isn't applied." if g.get("monthly_budget") else ".")
        )
    else:
        w(f"- Each channel between {cut:g}x and {grow:g}x today's planned spend.")
        b = lim.get("monthly_budget_used")
        if b is not None:
            w(
                f"- Total paid spend at most {money(b, u['cur'])} a month. If that is above "
                f"today's planned spend, the channels that may change can grow past {grow:g}x "
                "together to reach it."
            )
        elif lim.get("budget_refused"):
            w(
                f"- The monthly budget of {money(g.get('monthly_budget'), u['cur'])} couldn't be "
                f"met, so the shift spends no more than today's planned total instead: "
                f"{lim['budget_refused']}"
            )
        else:
            w("- Total spend no more than today's planned total.")
        if lim.get("fixed"):
            w(f"- Kept at today's level (fixed in the intake): {', '.join(lim['fixed'])}.")
    if lim.get("fixed_not_in_model"):
        w(
            f"- Fixed in the intake but not a channel of this model, so not applied: "
            f"{', '.join(lim['fixed_not_in_model'])}. The intake's channel names must match the "
            "data's channel ids."
        )
    if not (rep.get("tests") or {}).get("withheld"):
        w(
            "- The test advice uses the same limits: a test is worth something there only if "
            "its result could move the budget within them"
            + (", so with every channel fixed no test can be." if lim.get("all_fixed") else ".")
        )
    if (grow, cut) != (DEFAULT_GROWTH, DEFAULT_CUT) or lim.get("monthly_budget_used") is not None:
        w(
            f"- Caliper's confident re-plan was chosen with its default limits ({DEFAULT_CUT:g}x "
            f"to {DEFAULT_GROWTH:g}x, today's total). These limits are the brand's own choice and "
            "haven't been checked separately."
        )
    w("")
    return m


_WHO = {"agent": "an agent can do it", "person": "needs a person"}


def _acted(acts: list[dict[str, Any]]) -> str:
    if not acts:
        return ""
    return (
        " Acted on: "
        + "; ".join(f"{a.get('date')}" + (f" ({a['note']})" if a.get("note") else "") for a in acts)
        + "."
    )


def _suggestions_md(rep: dict[str, Any]) -> list[str]:
    m = ["## Suggestions", ""]
    sg = rep["suggestions"]
    if not sg:
        m += [
            "Nothing to suggest: every channel's range is on one side of break-even and of "
            "your targets, and nothing blocked the report.",
            "",
        ]
        return m
    m += [
        "What would most improve what this report can tell you, first things first. Each has "
        "a fixed id: when you act on one, record it in `context/actions.yaml` (skill "
        "`read-report`) and rerun with `--actions context/actions.yaml`; the next report says "
        "whether it was resolved and how the numbers it was about moved.",
        "",
    ]
    for i, x in enumerate(sg, 1):
        since = (
            "new in this report"
            if x.get("status") == "new"
            else f"open since {x.get('first_seen')}"
        )
        m.append(
            f"{i}. {x['text']} {x['why']} (`{x['id']}`; {_WHO.get(x['who'], x['who'])}; "
            f"{since}.){_acted(x.get('acted_on') or [])}"
        )
    m.append("")
    return m


def _rng(c: dict[str, Any] | None) -> str:
    if not c:
        return "n/a"
    return f"{_range(c.get('roi_low'), c.get('roi_high'), ratio)} ({c.get('roi_interval')})"


def _yn(x: Any) -> str:
    return "n/a" if x is None else ("yes" if x else "no")


def _fmt_input(v: Any) -> str:
    if isinstance(v, list):
        return ", ".join(map(str, v)) or "none"
    return "n/a" if v is None else str(v)


def _since_md(rep: dict[str, Any]) -> list[str]:
    sp = rep["since_previous"]
    prev = sp["previous"]
    m = ["## Since the last report", ""]
    head = (
        f"Compared with the report of {prev.get('generated_on')} (`{prev.get('file')}`"
        + (f", run `{prev['report_run_id']}`" if prev.get("report_run_id") else "")
        + ")."
    )
    if not sp.get("comparable"):
        m += [f"{head} Not compared: {sp.get('reason')}.", ""]
        return m
    m += [head, ""]
    if prev.get("carried_past"):
        cp = prev["carried_past"]
        m += [
            f"The report in that folder from {cp.get('generated_on')} stopped early, so this "
            "one is compared with the complete report before it.",
            "",
        ]
    if not sp.get("judgeable", True):
        m += [
            "**This report "
            + ("stopped early" if not rep.get("complete", True) else "didn't converge")
            + "**, so it can't say whether an earlier suggestion still applies: those it "
            "didn't make again are marked as unknown, not resolved.",
            "",
        ]
    if prev.get("derived"):
        m += [
            "That report predates tracked suggestions, so its suggestions were worked out "
            "from it with this report's rules.",
            "",
        ]
    if sp["inputs"]:
        m.append(
            "What went in changed, so read any change below in that light before putting it "
            "down to the market:"
        )
        for x in sp["inputs"]:
            m.append(f"- {x['what']}: {_fmt_input(x['before'])}, now {_fmt_input(x['now'])}")
    elif sp.get("ranges_compared", True):
        m.append(
            "The data folder, its dates and regions, the units, the model spec, the calibrated "
            "channels, the grading and the targets are as before, so a change below comes "
            "from the data's values or the sampler."
        )
    m.append("")
    if not sp.get("ranges_compared", True):
        m += [f"Channel ranges aren't compared: {sp.get('ranges_reason')}.", ""]
    unvalued = _units(rep)["unvalued"]
    if sp.get("ranges_compared", True):
        m += [
            "| Channel | Earlier ROI range | Now | Range | Estimate outside the earlier range | "
            "Decision-ready (was, now) | Trust (was, now) |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in sp["channels"]:
            b, n = c.get("before"), c.get("now")
            chg = c.get("change") or ""
            if c.get("like_for_like") is False:
                chg += " (not like for like: one range is calibrated, the other the model's own)"
            ready = (
                "n/a"
                if unvalued
                else f"{_yn((b or {}).get('decision_ready'))}, "
                f"{_yn((n or {}).get('decision_ready'))}"
            )
            m.append(
                f"| {c['channel']} | {_rng(b)} | {_rng(n)} | {chg} | "
                f"{_yn(c.get('estimate_outside_earlier_range'))} | {ready} | "
                f"{(b or {}).get('trust_grade') or 'n/a'}, "
                f"{(n or {}).get('trust_grade') or 'n/a'} |"
            )
        m += [
            "",
            "An estimate that moved but stayed inside the earlier range is noise, not news. A "
            "range narrows with more data or a test; it widens when the data adds doubt.",
            "",
        ]
    if sp["suggestions"]:
        m += [
            "The earlier report's suggestions. *No longer applies* means this report checked "
            "and didn't make it again; it doesn't show that an action caused that (more data "
            "can do it too), so read it with what went in differently, above.",
            "",
        ]
        for x in sp["suggestions"]:
            word = {
                "resolved": "**no longer applies**",
                "open": "still open",
            }.get(x["status"], f"can't tell: {x.get('status_reason')}")
            line = f"- `{x['id']}` ({word}): {x.get('text')}"
            if x.get("channel") and sp.get("ranges_compared", True):
                b, n = x.get("before") or {}, x.get("now") or {}
                line += f" ROI range then {_rng(b)}, now {_rng(n)}"
                if b.get("trust_grade") or n.get("trust_grade"):
                    line += (
                        f"; trust grade then {b.get('trust_grade') or 'none'}, "
                        f"now {n.get('trust_grade') or 'none'}"
                    )
                line += "."
            line += _acted(x.get("acted_on") or [])
            if x["status"] == "open" and not x.get("acted_on"):
                line += " Not recorded as acted on."
            m.append(line)
        m.append("")
    if sp.get("unknown_actions"):
        m += [
            "In the actions log but matching no suggestion here or in the earlier report: "
            + ", ".join(f"`{a}`" for a in sp["unknown_actions"])
            + ".",
            "",
        ]
    return m


def _num(x: Any, fmt: str) -> str:
    return "n/a" if x is None else format(x, fmt)


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _checks_md(rep: dict[str, Any]) -> list[str]:
    """The model checks section (D665): what any MMM reviewer looks at first, with what
    each check does and doesn't show."""
    mc = rep.get("model_checks")
    if not mc:
        return []
    m: list[str] = []
    w = m.append
    w("## Model checks")
    w("")
    w(
        "The checks any reviewer of a marketing mix model expects. Passing them is necessary, "
        "not sufficient: two models can fit the same weeks equally well and still split the "
        "credit between channels differently, so none of these says the channel estimates "
        "are right. That evidence is in `docs/SCORECARD.md` (planted truth on simulated "
        "brands) and in geo tests."
    )
    w("")
    sm, lim = mc["sampler"], mc["sampler"]["limits"]
    w("| Sampler check | Value | Limit | What it says |")
    w("|---|---|---|---|")
    w(
        f"| R-hat, worst parameter | {_num(sm.get('rhat_max'), '.3f')} | at most "
        f"{lim['rhat_max']:g} | whether independent chains agree on the answer |"
    )
    w(
        f"| Effective draws, centre (bulk ESS, smallest) | {_num(sm.get('ess_bulk_min'), '.0f')}"
        f" | at least {lim['ess_bulk_min']:g} | how many independent draws the estimates rest on |"
    )
    w(
        f"| Effective draws, tails (tail ESS, smallest) | {_num(sm.get('ess_tail_min'), '.0f')} "
        f"| at least {lim['ess_tail_min']:g} | the same, for the ends of each range |"
    )
    w(
        f"| Divergent steps | {_num(sm.get('divergences'), 'd')} | at most "
        f"{lim['divergences_max']} | sampler steps that went wrong; any can bias the result |"
    )
    w("")
    w("These say the sampler did its job on this model; they don't say the model is the right one.")
    w("")
    if mc.get("fit_checks_missing"):
        w(f"- Fit to the KPI: {mc['fit_checks_missing']}, so not shown.")
        w("")
        return m + _refit_md(rep) + _prior_md(rep)
    ins, held = mc.get("in_sample") or {}, mc.get("held_out") or {}
    base = held.get("baseline") or {}
    w("| Fit to the weekly KPI (all regions summed) | Weeks | MAPE | NRMSE | R-squared |")
    w("|---|---|---|---|---|")
    if ins.get("error") or ins.get("note"):
        w(f"| Weeks fitted on | n/a | {ins.get('error') or ins.get('note')} | | |")
    else:
        w(
            f"| Weeks fitted on | {ins.get('weeks')} | {_pct(ins.get('mape'))} | "
            f"{_num(ins.get('nrmse'), '.3f')} | {_num(ins.get('r_squared'), '.2f')} |"
        )
    if held.get("weeks"):
        w(
            f"| Held-out weeks: the model refitted without them | {held['weeks']} | "
            f"{_pct(held.get('mape'))} | {_num(held.get('nrmse'), '.3f')} | "
            f"{_num(held.get('r_squared'), '.2f')} |"
        )
        w(
            f"| Held-out weeks: a seasonal guess | {held['weeks']} | {_pct(base.get('mape'))} | "
            f"{_num(base.get('nrmse'), '.3f')} | {_num(base.get('r_squared'), '.2f')} |"
        )
    else:
        w(f"| Held-out weeks | 0 | {held.get('note') or 'not computed'} | | |")
    w("")
    hz = held.get("horizon_weeks")
    w(
        "MAPE is the average weekly miss as a share of the KPI; NRMSE the typical miss over the "
        "KPI's range on the weeks fitted on; R-squared the share of the week-to-week ups and "
        "downs the model follows (1 is all; on held-out weeks it is below 0 when their own "
        "average would have done better). The held-out rows refit the model without its last "
        + (f"{hz}-week blocks" if hz else "weeks")
        + " and forecast them; the seasonal guess is the same weeks a year earlier, scaled "
        "to the recent level (with under a year of history before a block, the last 8 weeks' "
        "average). A close in-sample fit shows the model can follow the history; "
        "beating the guess on held-out weeks shows it learned something that carries "
        "forward. Neither shows the split between channels is right."
    )
    w("")
    w_recal = _recal_fit_md(ins, held, mc.get("adopted"))  # version 10 (D687)
    if w_recal:
        w(w_recal)
        w("")
    for x in mc.get("warnings") or []:
        w(f"- Warning `{x.get('code')}`: {x.get('message')} {x.get('hint') or ''}".rstrip())
    if mc.get("warnings"):
        w("")
    return m + _refit_md(rep) + _prior_md(rep)


def _recal_fit_md(ins: dict, held: dict, adopted: dict | None) -> str:
    """The recalibrated fit lines' numbers (trust report version 5, D687), or "" before
    them."""
    reg, cmp_ = ins.get("regional"), held.get("comparison")
    if reg is None and cmp_ is None:
        return ""
    adopted = adopted or {}
    parts = []
    if reg is not None and reg.get("shared") is not None:
        parts.append(
            f"Across the {reg['regions']} regions, the national misses on the weeks fitted on "
            f"vary {reg['shared']:.2f}x as much as the regions' own misses add up to: about 1 "
            "when each region misses on its own, higher when they miss in the same weeks, "
            "which points to something national the data don't have (a promotion, a price "
            "change, an outage)."
            + (f" The warning is at {reg['limit']:g}." if adopted.get("in_sample") else
               " Shown for reference only: the warning on this fit is still R-squared under "
               "0.5.")
        )  # fmt: skip
    elif reg is not None:
        parts.append("Shared misses between regions: not computed (one region, under 8 "
                     "fitted weeks known in every region, or no miss at all).")  # fmt: skip
    if cmp_ is not None and cmp_.get("ratio") is not None:
        parts.append(
            f"On the held-out weeks the model's error was {cmp_['ratio']:.2f}x the seasonal "
            f"guess's ({cmp_['ratio_low']:.2f}x at the low end of an 80% range, resampling "
            "those weeks in 4-week blocks)."
            + (" The warning is for a model clearly worse than the guess: the low end at 1 "
               "or more." if adopted.get("held_out") else " Shown for reference only: the "
               "warning is still the plain ratio at 1 or more.")
        )  # fmt: skip
    elif cmp_ is not None:
        parts.append("Held-out range: not computed (no backtest could be compared with a "
                     "seasonal guess).")  # fmt: skip
    return " ".join(parts)


def _refit_md(rep: dict[str, Any]) -> list[str]:
    """Refit stability in the model checks (version 7, D666); nothing for version 6."""
    rs = (rep.get("model_checks") or {}).get("refit_stability")
    if rs is None:
        return []
    m: list[str] = []
    w = m.append
    if rs.get("missing"):
        w(f"- Refit without the last weeks: {rs['missing']}, so not shown.")
        w("")
        for x in rs.get("warnings") or []:  # version 10: recent spend needs no refit (D687)
            w(f"- Warning `{x.get('code')}`: {x.get('message')} {x.get('hint') or ''}".rstrip())
        if rs.get("warnings"):
            w("")
        return m
    k = rs.get("dropped_weeks")
    lim = rs.get("limits") or {}
    rsp = rs.get("recent_spend")  # version 10 (D687)
    shares = (rsp or {}).get("shares") or {}
    w(f"| Refit without the last {k} weeks | Return, all weeks | Without them | Moved | "
      "In SDs of its range |" + (" Share of spend in those weeks |" if rsp else "")
      + " Flagged |")  # fmt: skip
    w("|---|---|---|---|---|" + ("---|" if rsp else "") + "---|")
    recent = set((rsp or {}).get("flagged") or [])
    notes = {r.get("note") for r in rs.get("channels") or []}
    for r in rs.get("channels") or []:
        f = r.get("factor")
        moved = "n/a" if f is None else (
            f"{f:.2f}x " + ("up" if r["median_short"] > r["median_full"] else "down")
        )  # fmt: skip
        short = (
            "no spend before them"
            if r.get("note") == "no_spend"
            else _num(r.get("median_short"), ".2f")
        )
        name = r["channel"] + (" (test left out)" if r.get("note") == "calibration_dropped" else "")
        share = f" {_pct(shares.get(r['channel']))} |" if rsp else ""
        flagged = r.get("unstable") or r["channel"] in recent
        w(
            f"| {name} | {_num(r.get('median_full'), '.2f')} | {short} | {moved} | "
            f"{_num(r.get('shift_sds'), '.1f')} |{share} {'yes' if flagged else 'no'} |"
        )
    w("")
    text = (
        f"Returns are medians, in {_units(rep)['per']}. The model is refitted without its last "
        f"{k} weeks. Taking weeks away removes data, so each estimate should move by a fraction "
        "of its own range (typically a quarter to a third of a standard deviation with two "
        "years of weekly data). A channel is flagged when it moves by more than "
        f"{lim.get('shift_sds_max', 1):g} standard deviation and by at least "
        f"{lim.get('factor_min', 1.25):g}x, or when it spent nothing before those weeks: its "
        f"estimate leans on the latest weeks. Not flagged means {k} more weeks of data didn't "
        "change the answer, not that the answer is right: a model can be stably wrong."
    )
    if rs.get("rhat_max") is not None:
        text += (
            f" The refit's worst R-hat was {rs['rhat_max']:.3f}"
            + ("." if rs.get("refit_settled") else f", over {rs.get('rhat_limit'):g}: it didn't "
               "fully settle, so part of any move may be the sampler's.")
        )  # fmt: skip
    if rsp and rsp.get("adopted"):
        text += (
            f" A channel is also flagged when at least {rsp['share_min']:.0%} of its spend "
            f"fell in those {k} weeks, however far it moved: without them a refit mostly "
            "returns its starting assumption, so not moving says nothing."
        )
    if "calibration_dropped" in notes:
        text += (
            ' A channel marked "test left out" was calibrated on a geo test inside the dropped '
            "weeks, so the refit can't apply the test to its own weeks: part of its move is "
            "the test's, not the data's."
        )
    if any(r.get("shift_sds") is None and r.get("note") != "no_spend"
           for r in rs.get("channels") or []):  # fmt: skip
        text += " n/a: the move can't be put in standard deviations (a return at or below zero)."
    w(text)
    w("")
    for x in rs.get("warnings") or []:
        w(f"- Warning `{x.get('code')}`: {x.get('message')} {x.get('hint') or ''}".rstrip())
    if rs.get("warnings"):
        w("")
    return m


def _prior_md(rep: dict[str, Any]) -> list[str]:
    """Prior sensitivity in the model checks (version 8, D667); nothing for version 7."""
    ps = (rep.get("model_checks") or {}).get("prior_sensitivity")
    if ps is None:
        return []
    m: list[str] = []
    w = m.append
    if ps.get("missing"):
        w(f"- Refit under a more sceptical prior: {ps['missing']}, so not shown.")
        w("")
        return m
    rows = ps.get("channels") or []
    lims = ps.get("limits") or {}
    lim, vlim = lims.get("pull_max", 0.5), lims.get("variance_ratio_max", 0.25)
    w("| Refit under a more sceptical prior | Prior's median, fitted to sceptical | "
      "Return, fitted prior | Sceptical prior | Moved | Share of the prior's move | "
      "Range width left of the prior's | Flagged |")  # fmt: skip
    w("|---|---|---|---|---|---|---|---|")
    for r in rows:
        f = r.get("factor")
        moved = "n/a" if f is None else f"{f:.2f}x {r.get('direction')}"
        pull, vr = r.get("pull"), r.get("variance_ratio")
        share = "n/a" if pull is None else f"{abs(pull):.0%}"
        left = "n/a" if vr is None else f"{math.sqrt(vr):.0%}"
        if r.get("note") == "test_prior":
            prior = "the test's, not moved"
        else:
            prior = (f"{_num(r.get('prior_median'), '.2f')} to "
                     f"{_num(r.get('prior_median_alt'), '.2f')}")  # fmt: skip
        name = r["channel"] + (" (with its test)" if r.get("note") == "calibrated" else "")
        w(
            f"| {name} | {prior} | {_num(r.get('median_default'), '.2f')} | "
            f"{_num(r.get('median_alt'), '.2f')} | {moved} | {share} | {left} | "
            f"{'yes' if r.get('sensitive') else 'no'} |"
        )
    w("")
    k = ps.get("shift_sigmas") or 1
    text = (
        f"Returns are medians, in {_units(rep)['per']}. Every model starts from an assumption "
        "about each channel's return (its prior) and lets the data move it. Here the model is "
        "refitted with each prior's typical value moved down by "
        f"{'one' if k == 1 else f'{k:g}'} of its own standard deviations, the same width: a "
        'sceptic\'s "what if ads do less?". Where the data are informative an estimate '
        "barely moves; where they aren't it follows the prior. Because every prior moves "
        "together, this tests how much credit ads get as a whole, not how it is split between "
        "channels, so the second test is per channel: how much of the prior's width the "
        "fitted range still has (two channels that can trade credit keep wide ranges). A "
        f"channel is flagged when it moves (either way) by at least {lim:.0%} as far as its "
        f"prior did, or its range keeps at least {math.sqrt(vlim):.0%} of the prior's width "
        "(the data less than halved it): at least as much of its estimate comes from the "
        "assumption as from the data. Not flagged means the data narrowed and held the "
        "estimate against this assumption, not that it is right: the model's other "
        "assumptions (carryover, diminishing returns, the baseline) weren't changed."
    )
    if "notes" in ps:
        text += (
            " A flagged channel gets a note below, not a warning: it says where an estimate "
            "comes from, which is worth knowing before moving budget on it."
        )
    if ps.get("status") == "refused":
        text += " The sceptical refit itself was refused, so only the width part is shown."
    if ps.get("rhat_max") is not None:
        text += (
            f" The refit's worst R-hat was {ps['rhat_max']:.3f}"
            + ("." if ps.get("refit_settled") else f", over {ps.get('rhat_limit'):g}: it didn't "
               "fully settle, so part of any move may be the sampler's.")
        )  # fmt: skip
    notes = {r.get("note") for r in rows}
    if "calibrated" in notes:
        text += (
            ' A channel marked "with its test" keeps its geo test in the refit, so the test, '
            "not only the data, holds it in place; its prior is on the test's weeks, so its "
            "uncertainty isn't compared with it."
        )
    if "test_prior" in notes:
        text += (
            " A channel whose prior is its test's (\"the test's, not moved\") isn't flagged "
            "on its move: only the other channels' priors moved."
        )
    if any(r.get("factor") is None for r in rows):
        text += " n/a: the move can't be measured (a return at or below zero, or no refit value)."
    w(text)
    w("")
    for x in ps.get("warnings") or []:
        w(f"- Warning `{x.get('code')}`: {x.get('message')} {x.get('hint') or ''}".rstrip())
    if ps.get("warnings"):
        w("")
    for x in ps.get("notes") or []:  # version 10: a note per channel, not a warning (D687)
        w(f"- Note `{x.get('code')}`: {x.get('message')} {x.get('hint') or ''}".rstrip())
    if ps.get("notes"):
        w("")
    return m


#: How each plan is named in the checks table.
_CHECK_PLAN = {
    "today": "today's plan",
    "suggested": "the suggested shift",
    "as_run": "the spend that ran",
}


def _forecast_checks_md(rep: dict[str, Any], u: dict[str, Any]) -> list[str]:
    """Earlier predictions checked against this data (D696)."""
    fc = rep.get("forecast_checks")
    if not fc:
        return []
    m: list[str] = ["## Earlier forecasts, checked against this data", ""]
    w = m.append
    if not fc.get("ok"):
        errs = "; ".join(f"{e.get('code')}: {e.get('message')}" for e in fc.get("errors") or [])
        w(
            "This folder holds predictions an earlier report wrote, but checking them failed: "
            f"{errs}. Run `caliper check` on the folder by hand to see why."
        )
        w("")
        return m
    rows = fc.get("checked") or []
    fmt = money_in(u["cur"]) if rep.get("kpi_is_revenue") else count
    kpi = rep.get("kpi")
    as_run = [e for e in rows if e.get("plan") == "as_run"]
    intro = (
        f"An earlier report in this folder wrote down {fc.get('prediction_sets')} set(s) of "
        "predictions; this report's data was checked against them before this report made "
        "its own. "
    )
    if not rows:
        intro += "None of their windows is covered by this data yet."
    else:
        if as_run:
            intro += (
                "For each set whose weeks the data covers, the earlier fit also forecast the "
                "same weeks again, with the same rules, under the spend that actually ran (it "
                f"reads the later spend, never the later {kpi}); that forecast decides the set. "
            )
        intro += (
            "A forecast counts only when its spend is the spend that ran, at most one per set; "
            "a hit or miss under another plan's spend says little."
        )
    w(intro)
    w("")
    decided = {
        e["key"].rsplit("/", 1)[0] for e in as_run if e.get("status") == "scored" and e.get("key")
    }
    if rows:
        w(
            f"| Issued | Forecast under | Weeks | {kpi}, centre | 80% range | 90% range | "
            "Actual | Held (80% / 90%) | Counts |"
        )
        w("|---|---|---|---|---|---|---|---|---|")
        for e in rows:
            win, r = e.get("window") or {}, e.get("ranges") or {}
            lo8, hi8 = r.get("0.8") or [None, None]
            lo9, hi9 = r.get("0.9") or [None, None]
            st = e.get("status")
            sp = e.get("spend") or {}
            if st == "scored":
                h = e.get("held") or {}
                actual = fmt(e.get("actual"))
                held = f"{_yn(h.get('0.8'))} / {_yn(h.get('0.9'))}"
                if e.get("counted"):
                    counts = "yes"
                elif (
                    e.get("plan") != "as_run" and (e.get("key") or "").rsplit("/", 1)[0] in decided
                ):
                    counts = "no (the forecast under the spend that ran decides this set)"
                elif sp.get("total_change") is not None:
                    counts = (
                        f"no (spend {100 * sp['total_change']:+.0f}%, mix "
                        f"{sp.get('mix_distance') or 0:.2f} off"
                        + (
                            f"; {', '.join(sp['unassumed'])} spent but not in the forecast"
                            if sp.get("unassumed")
                            else ""
                        )
                        + ")"
                    )
                else:
                    counts = "no"
            elif st == "pending":
                actual, held, counts = f"data ends {e.get('data_end')}", "waiting", "not yet"
            else:  # incomplete
                actual, held, counts = "KPI missing on some days", "can't say", "not yet"
            issued = e.get("issued_on")
            if e.get("plan") == "as_run" and e.get("checked_on"):
                issued = f"{issued} (re-made {e['checked_on']})"
            w(
                f"| {issued} | {_CHECK_PLAN.get(e.get('plan'), e.get('plan'))} | "
                f"{win.get('first_day')} to {win.get('last_day')} | {fmt(e.get('median'))} | "
                f"{fmt(lo8)} to {fmt(hi8)} | {fmt(lo9)} to {fmt(hi9)} | {actual} | {held} | "
                f"{counts} |"
            )
        w("")
    if fc.get("not_covered"):
        w(
            f"{fc['not_covered']} forecast(s) cover weeks that began before this data starts, "
            "so it can't check them."
        )
        w("")
    summ = fc.get("summary") or {}
    if summ.get("sentence"):
        w(
            "All checks kept so far (`checks.json`): " + summ["sentence"]
            if fc.get("ledger")
            else summ["sentence"]
        )
        w("")
    if any(e.get("status") == "scored" for e in as_run):
        w(
            "A forecast under the spend that ran is made after the fact: the fit and the "
            "forecast rules are the ones the predictions were issued with, and only the spend "
            "is filled in. One window is one outcome; whether the ranges are right for this "
            "brand takes ten or more separate windows."
        )
        w("")
    if any(e.get("status") == "scored" and e.get("fit_converged") is False for e in rows):
        w("Some of these forecasts came from a fit that didn't converge.")
        w("")
    shown = [
        x
        for x in fc.get("warnings") or []
        if x.get("code") in ("W_CHECK_AS_RUN", "W_CHECK_INCOMPLETE", "W_CHECK_SKIPPED")
    ]
    for x in shown:
        w(f"- `{x.get('code')}`: {x.get('message')}")
    if shown:
        w("")
    return m


def _pct0(x: float | None) -> str:
    return "n/a" if x is None else f"{round(100 * x)}%"


def _scenarios_md(rep: dict[str, Any], u: dict[str, Any]) -> list[str]:
    """Budget what-ifs (D700): each standard scenario's profit change, recalibrated per
    direction, its chance of a gain, and how such statements held on simulated brands."""
    sc = rep.get("scenarios")
    if not sc:
        return []
    m: list[str] = ["## What if (budget scenarios)", ""]
    w = m.append
    if sc.get("withheld"):
        w("**Not shown: the model did not converge**, so it states no what-ifs.")
        w("")
        return m
    if not sc.get("ok"):
        errs = "; ".join(e.get("message") or e.get("code") or "" for e in sc.get("errors") or [])
        w(f"The scenario step failed, so no what-ifs are shown: {errs}")
        w("")
        return m
    cur, kpi = u["cur"], rep.get("kpi")
    kfmt = money_in(cur) if rep.get("kpi_is_revenue") else count
    win = sc.get("window") or {}
    adv = next((r["run_id"] for r in rep.get("runs") or [] if r.get("step") == "advice"), None)
    w(
        f"What the model expects if today's plan changed over its {sc.get('plan_weeks')} weeks "
        f"({win.get('first_day')} onward, counting the {sc.get('carryover_weeks')} weeks of "
        "carryover after). These are what-ifs, not advice (the budget shift above is the "
        f"advice). Ask for others with `caliper scenario {adv or '<advice run>'} -w "
        f"{rep.get('workspace')} --token <token> --total 0.85 --pause <channel> --shift "
        "<from>:<to>` (skill `budget-scenarios`)."
    )
    w("")
    rows = sc.get("scenarios") or []
    if sc.get("valued"):
        w(
            f"| Scenario | Spend change | {kpi} change (centre, raw) | Profit change (centre) | "
            "80% range | Chance of a gain | 80% ranges held on simulated brands |"
        )
        w("|---|---|---|---|---|---|---|")
        for x in rows:
            p = x.get("profit_change") or {}
            rc = p.get("recalibrated") or {}
            r8 = (rc.get("ranges") or {}).get("0.8")
            rng = (
                "past the model's range"
                if r8 is None
                else f"{money(r8[0], cur)} to {money(r8[1], cur)}"
            )
            h = x.get("holdout") or {}
            held = _pct0((h.get("recalibrated_cover") or {}).get("0.8"))
            if h.get("measured_on") == "direction":
                held += " (direction; size untested)"
            w(
                f"| {x.get('name')} | {money(x.get('spend_change'), cur)} "
                f"({x.get('spend_change_pct'):+.0f}%) | {kfmt((x.get('kpi_change') or {}).get('median'))} | "
                f"{money(rc.get('median', p.get('median')), cur)} | {rng} | "
                f"{_pct0(rc.get('chance_gain'))} | {held} |"
            )
        w("")
        w(
            "Profit is the value the change adds less the spend it adds. Its centre, range and "
            "chance are recalibrated: on simulated brands the model under-rated what spend changes "
            "do at the margin, so each direction (cuts and pauses, raises, shifts) has its own "
            "correction, which held on 74 fresh simulated brands under rules published first "
            "(D699; the last column is how often such 80% ranges held there, by kind, reported "
            "rather than judged). The raw numbers are in report.json."
        )
    else:
        w(f"| Scenario | Spend change | {kpi} change (centre) | 80% range (raw) |")
        w("|---|---|---|---|")
        for x in rows:
            k = x.get("kpi_change") or {}
            lo, hi = (k.get("ranges") or {}).get("0.8") or [None, None]
            w(
                f"| {x.get('name')} | {money(x.get('spend_change'), cur)} "
                f"({x.get('spend_change_pct'):+.0f}%) | {kfmt(k.get('median'))} | "
                f"{kfmt(lo)} to {kfmt(hi)} |"
            )
        w("")
    w("")
    for c in sc.get("caveats") or []:
        w(f"- {c}")
    if sc.get("caveats"):
        w("")
    return m


def _predictions_md(rep: dict[str, Any], u: dict[str, Any]) -> list[str]:
    """What Caliper predicts, dated (D693): the KPI over the plan's weeks and the shift's
    numbers, with how such numbers held on simulated brands."""
    pr = rep.get("predictions")
    if not pr:
        return []
    m: list[str] = ["## What Caliper predicts (check it later)", ""]
    w = m.append
    if pr.get("withheld"):
        w(
            "**Not made: the model did not converge**, so it writes down no forecast. Rerun "
            "the report once it converges."
        )
        w("")
        return m
    if not pr.get("ok"):
        errs = "; ".join(e.get("message") or e.get("code") or "" for e in pr.get("errors") or [])
        w(f"The forecast step failed, so no predictions were written: {errs}")
        w("")
        return m
    cur, kpi = u["cur"], rep.get("kpi")
    fmt = money_in(cur) if rep.get("kpi_is_revenue") else count
    w(
        f"Written to `predictions.json` on {pr.get('issued_on')}, from data to "
        f"{pr.get('data_end')}. These are stated in advance so later data can prove them "
        "wrong: keep the file, and when the weeks below have passed compare what happened."
    )
    w("")
    fc = pr.get("kpi_forecasts") or []
    if fc:
        w(f"| If you run | Weeks | {kpi}, total (centre) | 80% range | 90% range |")
        w("|---|---|---|---|---|")
        names = {"today": "today's plan", "suggested": "the suggested shift"}
        for f in fc:
            win, r = f.get("window") or {}, f.get("ranges") or {}
            lo8, hi8 = r.get("0.8") or [None, None]
            lo9, hi9 = r.get("0.9") or [None, None]
            w(
                f"| {names.get(f.get('plan'), f.get('plan'))} | {win.get('first_day')} to "
                f"{win.get('last_day')} | {fmt(f.get('median'))} | {fmt(lo8)} to {fmt(hi8)} | "
                f"{fmt(lo9)} to {fmt(hi9)} |"
            )
        w("")
        w(
            "On 78 simulated brands these ranges held the truth 77% (80% range) and 84% (90% "
            "range) of the time (D692). The forecast is mostly the sales the brand makes "
            "without paid media, so two plans' forecasts usually differ by much less than "
            "their ranges."
        )
        w("")
    sh = pr.get("shift")
    if sh and not u["unvalued"]:
        r = sh.get("ranges") or {}
        lo, hi = r.get("0.8") or [None, None]
        rel = sh.get("reliability")
        held = (
            f"On {rel.get('plans')} simulated brands, shifts this rule suggested were stated "
            f"to gain about {round(100 * (rel.get('stated_chance_gain') or 0))}% of the time "
            f"and gained {round(100 * (rel.get('came_true') or 0))}%, and their 80% ranges "
            f"held the true result {round(100 * (rel.get('raw_cover80') or 0))}% of the time "
            "(D692). "
            if rel
            else "This re-plan ran with settings other than the shipped ones, so how its "
            "numbers hold is not measured. "
        )
        w(
            f"If you make the suggested shift, the model expects it to add "
            f"{money(sh.get('gain_mean'), cur)} in profit over its {sh.get('plan_weeks')} "
            f"weeks and the {sh.get('carryover_weeks')} after (80% range "
            f"{money(lo, cur)} to {money(hi, cur)}; a gain in "
            f"{round(100 * (sh.get('chance_gain') or 0))}% of its scenarios). "
            + held
            + "Later data can't check the shift on its own: you only see the weeks with it, "
            "not without."
        )
        w("")
    for c in pr.get("caveats") or []:
        w(f"- {c}")
    if pr.get("caveats"):
        w("")
    return m


def markdown(rep: dict[str, Any]) -> str:
    cur = rep.get("currency") or ""
    kpi = rep.get("kpi")
    u = _units(rep)
    per, caused, cfmt, valued, unvalued = (
        u["per"],
        u["caused"],
        u["cfmt"],
        u["valued"],
        u["unvalued"],
    )
    m: list[str] = []
    w = m.append
    w(f"# Caliper report: {rep.get('brand') or rep.get('source')}")
    w("")
    d = rep["data"]
    w(
        f"Made on {rep.get('generated_on')} from `{rep.get('source')}` ("
        + (f"snapshot `{d['snapshot_id']}`, " if d.get("snapshot_id") else "")
        + f"workspace `{rep.get('workspace')}`)."
        + (
            f" Data from {d['first_day']} to {d['last_day']}, {d.get('regions')} regions."
            if d.get("first_day")
            else ""
        )
    )
    w("")
    if not rep["complete"]:
        f = rep["failed_step"]
        w(f"**This report is incomplete: the `{f['step']}` step failed.** Nothing after it ran.")
        w("")
        for e in f["errors"]:
            w(
                f"- `{e.get('code')}`: {e.get('message')}"
                + (f" Fix: {e['hint']}" if e.get("hint") else "")
            )
        w("")
    chans = rep["channels"]
    if chans:
        w("## In short")
        w("")
        fit = rep["fit"]
        if fit.get("converged") is False:
            from caliper.brand_report.suggestions import data_fixes_before_refit

            fixes = data_fixes_before_refit(rep)
            w(
                "- **The model did not converge, so none of its numbers should be acted on yet.** "
                + (
                    "Fix the data first: "
                    + ", ".join(f"{f['control'] or 'a control'} has outlying values" for f in fixes)
                    + " (see Suggestions); then rerun."
                    if fixes
                    else "Refit with more draws (see the fit's problems below)."
                )
            )
        for c in chans:
            line = (
                f"- **{c['channel']}** returned about {ratio(c['roi'])} {per} "
                f"(90% range {_range(c['roi_low'], c['roi_high'], ratio)})"
            )
            if c.get("trust_grade"):
                line += f"; trust grade {c['trust_grade']}"
            if unvalued:
                line += "."
            else:
                line += "; decision-ready." if c.get("decision_ready") else "; not decision-ready."
            w(line)
        for t in (rep.get("goals") or {}).get("targets") or []:
            line = _target_short(t)
            if line:
                w(line)
        rp = rep.get("replan")
        if rp and rp.get("withheld"):
            w("- Budget: no shift offered until the model converges; keep today's plan.")
        elif rp:
            w(
                f"- Budget: {rp['sentence']}"
                if rp.get("sentence")
                else "- Budget: no confident change."
            )
        t = rep.get("tests")
        if t and t.get("headline"):
            w(f"- Testing (advice): {t['headline']}")
        sg = rep.get("suggestions")
        if sg:
            w(
                f"- Suggestion: {sg[0]['text']}"
                if len(sg) == 1
                else f"- Top suggestion (1 of {len(sg)}): {sg[0]['text']}"
            )
        sp_ = rep.get("since_previous")
        if sp_ and sp_.get("comparable") and sp_["suggestions"]:
            done = sum(x["status"] == "resolved" for x in sp_["suggestions"])
            unk = sum(x["status"] == "unknown" for x in sp_["suggestions"])
            w(
                f"- Since the report of {sp_['previous'].get('generated_on')}: {done} of its "
                f"{len(sp_['suggestions'])} suggestions no longer apply"
                + (f"; this report can't tell for {unk}." if unk else ".")
            )
        w("")
        w("## What each channel returns")
        w("")
        w(
            "ROI is what the channel returned per unit spent over the data's dates; the next "
            "dollar (mROI) is what one more unit of spend would return now; caused is "
            "the channel's contribution over those dates."
            + valued
            + " Ranges are 90% ranges, labelled: *calibrated* where "
            "Caliper has a calibration (the model's own range widened by what its studies on "
            "simulated brands showed it misses), *model* (the model's own, likely too narrow) "
            "otherwise."
        )
        w("")
        m.extend(_chart(rep, "roi.svg", "Return per unit spent by channel, with 90% ranges"))
        m.extend(_chart(rep, "contribution.svg", f"{caused} by channel, with 90% ranges"))
        w(
            "| Channel | ROI | 90% range | Next dollar | 90% range | "
            f"{caused[0].upper() + caused[1:]} | 90% range | Trust | Decision-ready |"
        )
        w("|---|---|---|---|---|---|---|---|---|")
        for c in chans:
            w(
                f"| {c['channel']} | {ratio(c['roi'])} | {_range(c['roi_low'], c['roi_high'], ratio)}"
                f" ({c['roi_interval']}) | {ratio(c['mroi'])} | "
                f"{_range(c['mroi_low'], c['mroi_high'], ratio)} ({c['mroi_interval']}) | "
                f"{cfmt(c['contribution'])} | "
                f"{_range(c['contribution_low'], c['contribution_high'], cfmt)}"
                f" ({c['contribution_interval']}) | "
                f"{c.get('trust_grade') or 'not graded'} | "
                + ("n/a" if unvalued else ("yes" if c.get("decision_ready") else "no"))
                + " |"
            )
        w("")
        if unvalued:
            w(
                f"- Decision-ready: not applicable. It asks whether a range clears break-even "
                f"(1), which needs {kpi} in money: add `revenue_per_kpi` to dataset.yaml."
            )
        for c in chans:
            if c.get("decision_ready_reason") and not unvalued:
                w(f"- {c['channel']}: {c['decision_ready_reason']}")
        w("")
        w("## How sure, and whether to trust it")
        w("")
        if fit.get("retried_after"):
            w(
                f"- The first fit (`{fit['retried_after']}`) missed a sampler check, so it was "
                "refitted once with the next seed, as the `first-fit` skill advises; this report "
                "uses the refit."
            )
        sp = rep.get("spec") or {}
        if sp.get("origin") == "default":
            w(
                f"- Model: Caliper's default spec (`{sp.get('file')}`), the configuration its "
                "calibrated ranges were learned on (D644). `--spec` fits another."
            )
        if sp.get("dropped_channels"):
            w(
                f"- Left out, with no spend in the data: {', '.join(sp['dropped_channels'])}. "
                "Nothing can be estimated for a channel that never spent."
            )
        if fit.get("converged"):
            w("- The model converged (every sampler check passed).")
        elif fit.get("converged") is False:
            w("- The model did **not** converge: " + "; ".join(fit.get("problems") or []) + ".")
        rd = rep.get("readiness") or {}
        if rd.get("summary"):
            w(f"- Data readiness ({rd.get('status')}): {rd['summary']}")
        for c in chans:
            if c.get("readiness") and c["readiness"] != "green" and c.get("readiness_action"):
                w(f"  - {c['channel']} ({c['readiness']}): {c['readiness_action']}")
        tr = rep.get("trust")
        if tr is not None and not tr.get("ok"):
            errs = "; ".join(
                f"`{e.get('code')}` {e.get('message')}" for e in tr.get("errors") or []
            )
            w(
                f"- Trust grades: **the trust report failed** ({errs}). The estimates above "
                f"stand without grades; `caliper trust run {fit.get('run_id')}` retries it."
            )
        elif tr is None:
            w(
                "- Trust grades: not run (`--no-trust`). `caliper trust run "
                f"{fit.get('run_id')}` grades every ROI claim."
            )
        else:
            if tr.get("summary"):
                w(f"- Trust report: {tr['summary']}")
            for c in chans:
                if c.get("trust_reason"):
                    w(f"  - {c['channel']} ({c.get('trust_grade')}): {c['trust_reason']}")
        cal = fit.get("calibration")
        if cal:
            used = [x.get("channel") for x in cal.get("channels") or []]
            if not used:
                w(
                    "- Experiments: the folder has an experiments table, but no test in it could "
                    "calibrate a channel (see the warnings below), so every range keeps Caliper's "
                    "widest widening. `--calibrate off` fits without the table."
                )
            else:
                w(
                    f"- Experiments: the model was calibrated on tests of {', '.join(used)}"
                    + (
                        ", each taken as the channel's return over the whole history "
                        "(`--calibrate-scope window`, D640). If a channel's return changed over "
                        "the history, that assumption is wrong. A calibrated fit's next-dollar "
                        "ranges keep the widest widening (D639)."
                        if cal.get("scope") == "window"
                        else ", each dated to its own days."
                    )
                )
        for p in fit.get("warnings") or []:
            w(f"- Warning `{p.get('code')}`: {p.get('message')}")
        w("")
        m.extend(_checks_md(rep))
    if rep.get("goals"):
        m.extend(_goals_md(rep, u))
    m.extend(_twin_md(rep))
    rp = rep.get("replan")
    unconverged = rep["fit"].get("converged") is False
    if rp and rp.get("withheld"):
        w("## Budget shift")
        w("")
        w(
            "**Not shown: the model did not converge, so it offers no budget shift.** A plan "
            "from a model whose sampler failed could point the wrong way, so keep today's "
            "plan, act on the suggestions below (fix the data, refit) and rerun the report."
        )
        w("")
    elif rp:
        w("## Budget shift")
        w("")
        if unconverged:
            w("**The model did not converge: don't act on this plan.**")
            w("")
        h = rp.get("horizon_weeks")
        gate = rp.get("gate") or 0.8
        bad = round((1 - gate) * 100)
        w(
            f"The confident re-plan (Caliper's shipped rule, D624) moves money only on channels "
            f"the data has informed, and picks the plan whose bad case (the worst {bad}% of the "
            f"scenarios the model finds plausible) is best, over the next {h} weeks. "
            + _spend_limit(rep)
        )
        w("")
        fixed = set(((rep.get("goals") or {}).get("limits") or {}).get("fixed") or [])
        if rp.get("moves"):
            m.extend(_chart(rep, "budget.svg", "Planned spend today and proposed, by channel"))
            w("| Channel | Planned spend today | Proposed | Change |")
            w("|---|---|---|---|")
            for c in rp["channels"]:
                mult = c.get("multiplier")
                moved = c["changed"] or c["forced"]
                chg = (
                    "no change"
                    if not moved
                    else (f"x{mult:.2f}" if mult is not None else "changed")
                )
                if c["forced"]:
                    chg += " (a cut the spending cap forces)"
                if c["channel"] in fixed:
                    chg += " (fixed in the intake)"
                elif c["not_informed"]:
                    chg += " (held: the data hasn't informed it)"
                w(
                    f"| {c['channel']} | {money(c['planned_spend_today'], cur)} | "
                    f"{money(c['planned_spend_new'], cur)} | {chg} |"
                )
            w("")
        if rp.get("moves") and unvalued:
            w(
                f"{kpi} has no value per unit, so the plan's gains aren't money; read only "
                "its direction, and add `revenue_per_kpi` to dataset.yaml for a costed plan."
            )
        elif rp.get("moves"):
            w(
                f"In {round(gate * 100)}% of the model's scenarios it gains at least "
                f"{money(rp.get('gain_bad_case'), cur)} over today's plan "
                f"({money(rp.get('gain_mean'), cur)} on average; it gains in "
                f"{round((rp.get('chance_gain') or 0) * 100)}% of them), counting the revenue "
                "it adds less the spend it adds. These are the model's own projections, from "
                "its posterior widened by a fixed allowance for model error, not from the "
                "calibrated ranges above: treat them as direction, not a promise."
            )
        else:
            w("No change is confident enough to recommend: " + (rp.get("sentence") or ""))
        if rp.get("moves"):
            cau = _twin_cautions_md(rep)
            if cau:
                w("")
                m.extend(cau[:-1])
        gd = rp.get("guard") or {}
        if rp.get("moves") and gd.get("action") == "shrunk":
            w("")
            w(
                f"This plan is scaled back from the model's first choice, which could lose "
                f"more than {100 * gd['max_loss_share']:g}% of planned spend in the worst 1 "
                f"in {round(100 / gd['percentile'])} of the model's scenarios: its changes were "
                "moved toward today's plan (raises rounded down, cuts up) until that bad case "
                "stayed within the limit (Caliper's loss guard, D678)."
            )
        if rp.get("width_unknown"):
            w("")
            w(
                f"Kept as today, because how much the data has informed them is unknown: "
                f"{', '.join(rp['width_unknown'])}."
            )
        w("")
        w(
            "Caliper never changes budgets. To act, an agent writes a proposal within the "
            "workspace's caps and a person approves it (skill `prepare-budget-proposal`)."
        )
        w("")
    m.extend(_scenarios_md(rep, u))
    m.extend(_forecast_checks_md(rep, u))
    m.extend(_predictions_md(rep, u))
    t = rep.get("tests")
    if t and t.get("withheld"):
        w("## What to test next (advice)")
        w("")
        geo = [s for s in rep.get("suggestions") or [] if s["id"].startswith("geo_test:")]
        w(
            "**Not ranked: the model did not converge, so its estimate of what each test is "
            "worth isn't shown.** "
            + (
                "The suggestions below name the channels a geo test would help, from their "
                "ranges alone; rerun"
                if geo
                else "Rerun"
            )
            + " the report once the model converges for a ranking."
        )
        w("")
        w("To design one: skill `design-geo-test` (`caliper design`).")
        w("")
    elif t:
        w("## What to test next (advice)")
        w("")
        if unconverged:
            w("**The model did not converge, so this ranking inherits its unreliability.**")
            w("")
        w(t["advice_note"])
        w("")
        if ((rep.get("goals") or {}).get("limits") or {}).get("all_fixed"):
            w(
                "Every channel's spend is fixed in the intake, so no test result could move the "
                "budget and the ranking below finds no test worth its cost for that reason, not "
                "because of the data."
            )
            w("")
        for p in t.get("warnings") or []:
            if p.get("message"):
                w(f"- Note `{p.get('code')}`: {p['message']}")
        for c in t["candidates"][:3]:
            if c.get("sentence"):
                w(f"- {c['sentence']}")
        w("")
        w("To design one: skill `design-geo-test` (`caliper design`).")
        w("")
    if rep.get("suggestions") is not None:
        m.extend(_suggestions_md(rep))
    if rep.get("since_previous"):
        m.extend(_since_md(rep))
    if d.get("warnings"):
        w("## Data notes")
        w("")
        for p in d["warnings"]:
            w(f"- `{p.get('code')}`: {p.get('message')}")
        w("")
    w("## Reproduce")
    w("")
    w(
        "The numbers above come from these recorded runs (the estimates are a read of the fit, "
        "`caliper runs show <fit run> --estimates`). `caliper replay <run_id>` reruns one from "
        "its manifest and checks it gives the identical result."
    )
    w("")
    w("| Step | Run | Command |")
    w("|---|---|---|")
    for r in rep["runs"]:
        cmd = f"`{r['command']}`" if r.get("command") else ""
        w(f"| {r['step']} | {r.get('run_id') or ''} | {cmd} |")
    w("")
    w("## What this report does not tell you")
    w("")
    w(
        "- How well these methods work is measured on simulated brands, whose data is cleaner "
        "than a real brand's; what is proven and what failed is in `docs/SCORECARD.md`."
    )
    w(
        "- A channel's range can't capture what the data never saw: a spend level it never "
        "reached, or a change in how the channel works."
    )
    w("- A geo test is the best check on any channel whose range is wide or whose grade is low.")
    w("")
    return "\n".join(m)

"""`caliper report` (D644): the default spec, the pipeline's step order and failure
handling (with a fake runner), and the renderer as a pure function of the bundle."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from caliper.brand_report import pipeline
from caliper.brand_report.render import ADVICE_FALLBACK, build
from caliper.brand_report.spec import default_spec
from caliper.cli.main import app
from caliper.contracts.data import DataManifest
from caliper.interval_calibration import unsupported_config

MANIFEST = {
    "brand": "Test Goods",
    "reporting_currency": "USD",
    "timezone": "America/New_York",
    "kpi": {"name": "revenue", "is_revenue": True},
    "geo_unit": "region",
    "complete": {"start": "2025-01-01", "end": "2025-12-31"},
}
LOAD = {
    "snapshot_id": "snap_x",
    "run_id": "analysis_load",
    "first_day": "2025-01-01",
    "last_day": "2025-12-31",
    "days": 365,
    "geos": 20,
    "channels": [
        {"channel_id": "meta", "spend_in_geos": 100.0},
        {"channel_id": "search", "spend_in_geos": 50.0},
    ],
    "controls": ["holiday"],
    "kpi_observed_share": 1.0,
    "validation": {"huge": "x" * 1000},
}


def _est(lo, hi, est, cal=None):
    b = {"estimate": est, "ci_low": lo, "ci_high": hi, "ci_level": 0.9}
    if cal:
        b["calibrated_interval"] = {"ci_low": cal[0], "ci_high": cal[1]}
        b["decision_interval"] = "calibrated"
        b["decision_ready"] = cal[0] > 1
        b["decision_ready_reason"] = "reason"
    else:
        b["decision_interval"] = "raw"
    return b


ESTIMATES = {
    "run_id": "fit_1",
    "converged": True,
    "channels": {
        "meta": {
            "roi": _est(1.6, 2.2, 1.9, (1.2, 3.1)),
            "mroi": _est(0.9, 1.3, 1.1, (0.6, 2.0)),
            "contribution": _est(2.4e7, 3.2e7, 2.8e7),
        },
        "search": {
            "roi": _est(2.3, 5.7, 3.7, (0.5, 20.0)),
            "mroi": _est(0.8, 1.3, 1.0, (0.3, 4.0)),
            "contribution": _est(3e7, 5e7, 4e7),
        },
    },
}
ADVICE = {
    "run_id": "analysis_adv",
    "decision": {"horizon_weeks": 26},
    "today": {"planned_spend": {"meta": 100.0, "search": 200.0}, "evpi": 5},
    "headline": "Highest estimated value (advice, not a proven pick): test meta.",
    "advice_note": "Advice only: not better than random (D643).",
    "candidates": [
        {
            "candidate": {"key": "go_dark:meta", "weeks": 4},
            "sentence": "Go dark.",
            "worth_it": True,
            "evsi": 1.0,
        }
    ],
    "gated": {
        "threshold": 0.8,
        "multipliers": {"meta": 1.2, "search": 0.9},
        "spend": {"meta": 120.0, "search": 180.0},
        "changed": ["meta", "search"],
        "not_informed": [],
        "gain_bad_case": 10.0,
        "gain_mean": 30.0,
        "chance_gain": 0.9,
        "moves": True,
        "sentence": "Confident re-plan at 80%: change meta (x1.20), search (x0.90).",
    },
    "settings": {"big": list(range(100))},
}
FORECAST = {
    "run_id": "analysis_fc",
    "file": None,
    "predictions_version": "1",
    "issued_on": "2026-01-01",
    "data_end": "2025-12-30",
    "brand": None,
    "kpi": "revenue",
    "kpi_is_revenue": True,
    "currency": None,
    "fit_run_id": "fit_1",
    "advice_run_id": "analysis_adv",
    "forecast_run_id": "analysis_fc",
    "fit_converged": True,
    "kpi_forecasts": [
        {
            "id": f"kpi.{p}",
            "plan": p,
            "window": {"first_day": "2026-03-16", "last_day": "2026-09-13", "weeks": 26},
            "kpi": "revenue",
            "median": 1.0e6 + i,
            "ranges": {"0.8": [8.0e5, 1.3e6], "0.9": [7.0e5, 1.5e6]},
            "band": "naive_shrunk",
            "centre": "seasonal",
            "brand_scale": 0.1,
            "spend": {"meta": 100.0, "search": 200.0},
            "media_share": 0.2,
        }
        for i, p in enumerate(("today", "suggested"))
    ],
    "shift": {
        "id": "shift.suggested",
        "window": {"first_day": "2026-03-16", "last_day": "2026-11-08", "weeks": 34},
        "plan_weeks": 26,
        "carryover_weeks": 8,
        "multipliers": {"meta": 1.2, "search": 0.9},
        "spend_change": 0.0,
        "currency": None,
        "gain_mean": 30.0,
        "gain_median": 28.0,
        "ranges": {"0.8": [5.0, 55.0], "0.9": [-2.0, 60.0]},
        "chance_gain": 0.9,
        "recalibrated": False,
        "reliability": {
            "plans": 19,
            "stated_chance_gain": 0.94,
            "came_true": 0.84,
            "raw_cover80": 0.79,
        },
        "checkable": False,
    },
    "method": {"kpi_centre": "seasonal"},
    "caveats": ["Ranges come from simulated brands."],
}
CHECK = {
    "ledger": "out/checks.json",
    "prediction_sets": 1,
    "checked": [
        {
            "key": f"analysis_fc0/kpi.{p}",
            "prediction_id": f"kpi.{p}",
            "plan": p,
            "forecast_run_id": "analysis_fc0",
            "advice_run_id": "analysis_adv0",
            "issued_on": "2025-06-01",
            "window": {"first_day": "2025-08-01", "last_day": "2026-01-29", "weeks": 26},
            "kpi": "revenue",
            "median": med,
            "ranges": {"0.8": [med * 0.8, med * 1.3], "0.9": [med * 0.7, med * 1.5]},
            "status": "scored",
            "data_end": "2026-02-10",
            "observed_share": 1.0,
            "actual": 1.1e6,
            "held": {"0.8": True, "0.9": True},
            "side": "inside",
            "log_error": 0.05,
            "spend": {
                "actual": {"meta": 90.0},
                "assumed": {"meta": 120.0},
                "unassumed": [],
                "total_change": tc,
                "mix_distance": 0.0,
                "close": abs(tc) <= 0.15,
            },
            "plan_ran": abs(tc) <= 0.15,
            "fit_converged": True,
            "checked_on": "2026-02-11",
        }
        for p, med, tc in (("today", 1.2e6, -0.25), ("as_run", 1.05e6, 0.0))
    ]
    + [
        {
            "key": "analysis_fc1/kpi.today",
            "plan": "today",
            "issued_on": "2025-12-01",
            "window": {"first_day": "2026-02-01", "last_day": "2026-07-31", "weeks": 26},
            "median": 1.3e6,
            "ranges": {"0.8": [1.0e6, 1.6e6], "0.9": [0.9e6, 1.8e6]},
            "status": "pending",
            "data_end": "2026-02-10",
            "actual": None,
            "held": None,
            "spend": None,
            "plan_ran": None,
            "fit_converged": True,
        },
        {"key": "x/kpi.today", "plan": "today", "status": "not_covered"},
    ],
    "counted": ["analysis_fc0/kpi.as_run"],
    "summary": {
        "scored": 2,
        "plan_ran": 1,
        "separate_windows": 1,
        "held": {"0.8": 1, "0.9": 1},
        "pending": 1,
        "incomplete": 0,
        "not_covered": 1,
        "sentence": "1 forecast of the spend that ran checked (1 separate window).",
    },
}
TRUST = {
    "report_run_id": "report_t",
    "status": "ok",
    "summary": "2 claims graded.",
    "claims": [
        {"channel": "meta", "grade": "B", "grade_reason": "Graded B: fine."},
        {"channel": "search", "grade": "C", "grade_reason": "Graded C: demand."},
    ],
}


def _scen(id_, name, kind, direction, size, pct, med, lo, hi, chance, held, on="kind"):
    return {
        "id": id_, "name": name, "kind": kind, "request": {}, "direction": direction,
        "size": size, "multipliers": {"meta": 0.8}, "spend_change": pct * 10.0,
        "spend_change_pct": pct, "kpi_change": {"median": med + pct * 10,
                                                "ranges": {"0.8": [lo, hi], "0.9": [lo, hi]}},
        "profit_change": {
            "mean": med, "median": med,
            "raw": {"ranges": {"0.5": [lo, hi], "0.8": [lo, hi], "0.9": [lo, hi]},
                    "chance_gain": chance},
            "recalibrated": {"median": med - 1, "ranges": {"0.5": [lo, hi], "0.8": [lo - 5, hi + 5],
                                        "0.9": None}, "chance_gain": chance - 0.1},
        },
        "holdout": {"measured_on": on, "rows": 74, "recalibrated_cover": {"0.5": 0.5,
                    "0.8": held, "0.9": 0.9}, "raw_cover": {"0.5": 0.4, "0.8": 0.6, "0.9": 0.8},
                    "kpi_raw_cover90": 0.8},
        "notes": [],
    }  # fmt: skip


SCENARIO = {
    "run_id": "analysis_sc",
    "scenarios_version": "1",
    "valued": True,
    "window": {"first_day": "2026-03-16", "last_day": "2026-11-01", "weeks": 34},
    "plan_weeks": 26,
    "carryover_weeks": 8,
    "scenarios": [
        _scen(
            "total.x0.8",
            "cut the total by 20%, mix kept",
            "total",
            "down",
            "tested",
            -20.0,
            -3.0,
            -9.0,
            4.0,
            0.3,
            0.743,
        ),
        _scen(
            "total.x0.7",
            "cut the total by 30%, mix kept",
            "total",
            "down",
            "untested",
            -30.0,
            -6.0,
            -12.0,
            1.0,
            0.2,
            0.79,
            on="direction",
        ),
    ],  # fmt: skip
    "caveats": ["Recalibrated numbers use maps learned on simulated brands (D699)."],
}


OUTPUTS = {
    ("data", "validate"): {
        "ok": True,
        "data": {},
        "warnings": [{"code": "W_DATA_X", "message": "a note"}],
    },
    ("data", "load"): {"ok": True, "data": LOAD},
    ("readiness",): {
        "ok": True,
        "data": {"run_id": "analysis_r", "status": "amber", "summary": "caveats", "channels": []},
    },
    ("fit",): {"ok": True, "data": {"run_id": "fit_1", "diagnostics": {"converged": True}}},
    ("trust", "run"): {"ok": True, "data": TRUST},
    ("runs", "show"): {
        "ok": True,
        "data": ESTIMATES,
        "warnings": [{"code": "W_INTERVAL_OPTIMISTIC", "message": "too narrow"}],
    },
    ("recommend-test",): {"ok": True, "data": ADVICE},
    ("forecast",): {"ok": True, "data": FORECAST},
    ("scenario",): {"ok": True, "data": SCENARIO},
    ("check",): {
        "ok": True,
        "data": CHECK,
        "warnings": [
            {"code": "W_CHECK_PENDING", "message": "1 forecast(s) cover days..."},
            {"code": "W_CHECK_DATA", "message": "The later data has 1 warning(s)."},
        ],
    },
}


@pytest.fixture
def folder(tmp_path):
    import yaml

    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump(MANIFEST))
    return tmp_path


def _fake(calls, fail=None, tokens=None):
    def run(args, token=None):
        calls.append(args)
        if tokens is not None:
            tokens.append((args[0], token))
        for key, out in OUTPUTS.items():
            if tuple(args[: len(key)]) == key:
                if fail == key:
                    return {
                        "ok": False,
                        "errors": [{"code": "E_FAKE", "message": "boom", "hint": "fix it"}],
                    }
                return json.loads(json.dumps(out))
        raise AssertionError(args)

    return run


def test_default_spec_is_the_calibrated_configuration():
    spec = default_spec(DataManifest.model_validate(MANIFEST), LOAD, seed=3)
    assert [c.name for c in spec.channels] == ["meta", "search"]
    assert spec.controls == ["holiday"] and spec.knots == 13 and spec.sampler.seed == 3
    # nothing about it puts the fit outside what the interval calibration measured
    assert unsupported_config(spec.model_dump(mode="json"), {}, n_weeks=52) == []


def test_pipeline_runs_every_step_in_order(folder):
    calls = []
    got = pipeline.run(
        pipeline.Settings(source=folder, workspace="w", token="SECRET9"),
        _fake(calls),
        log=lambda m: None,
    )
    assert got.failed is None
    assert [s["step"] for s in got.steps] == [
        "validate",
        "load",
        "readiness",
        "spec",
        "fit",
        "estimates",
        "advice",
        "forecast",
        "scenario",
        "trust",
    ]
    assert next(a for a in calls if a[0] == "forecast")[1] == "analysis_adv"
    assert next(a for a in calls if a[0] == "scenario")[1] == "analysis_adv"
    fit_args = next(a for a in calls if a[0] == "fit")
    assert "--calibrate" not in fit_args  # no experiments table in the folder
    assert "--snapshot" in fit_args and "snap_x" in fit_args
    # the token never lands in the recorded commands
    assert all("SECRET9" not in (s["command"] or "") for s in got.steps)
    b = got.bundle(pipeline.Settings(source=folder, workspace="w", token="SECRET9"), "2026-01-01")
    load = next(s for s in b["steps"] if s["step"] == "load")
    assert "validation" not in load["data"]  # slimmed
    adv = next(s for s in b["steps"] if s["step"] == "advice")
    assert "settings" not in adv["data"] and "evsi" not in adv["data"]["candidates"][0]


def test_pipeline_calibrates_on_an_experiments_table(folder):
    (folder / "experiments.csv").write_text("experiment_id\n")
    calls = []
    pipeline.run(
        pipeline.Settings(source=folder, workspace="w", token="t"), _fake(calls), log=lambda m: None
    )
    fit_args = next(a for a in calls if a[0] == "fit")
    i = fit_args.index("--calibrate-scope")
    assert "--calibrate" in fit_args and fit_args[i + 1] == "window"


def test_pipeline_stops_at_a_failed_step(folder):
    calls = []
    got = pipeline.run(
        pipeline.Settings(source=folder, workspace="w", token="t", trust=False),
        _fake(calls, fail=("fit",)),
        log=lambda m: None,
    )
    assert got.failed["step"] == "fit"
    assert [a[0] for a in calls] == ["data", "data", "readiness", "fit"]
    rep, md = build(got.bundle(pipeline.Settings(source=folder, workspace="w", token="t"), "d"))
    assert rep["complete"] is False and rep["failed_step"]["step"] == "fit"
    assert "incomplete" in md and "E_FAKE" in md and "fix it" in md


def _bundle(folder):
    got = pipeline.run(
        pipeline.Settings(source=folder, workspace="w", token="t"), _fake([]), log=lambda m: None
    )
    return got.bundle(pipeline.Settings(source=folder, workspace="w", token="t"), "2026-01-01")


def test_report_uses_the_decision_interval_and_the_advice_wording(folder):
    rep, md = build(_bundle(folder))
    meta = next(c for c in rep["channels"] if c["channel"] == "meta")
    assert (meta["roi_low"], meta["roi_high"], meta["roi_interval"]) == (1.2, 3.1, "calibrated")
    assert meta["trust_grade"] == "B" and meta["decision_ready"] is True
    assert rep["replan"]["moves"] and rep["replan"]["gain_bad_case"] == 10.0
    assert rep["tests"]["advice_note"] == ADVICE["advice_note"]
    assert "Recommended:" not in md  # D643: no recommendation headline
    assert ADVICE["advice_note"] in md and "What to test next (advice)" in md
    assert "1.20 to 3.10" in md and "W_DATA_X" in md and "W_INTERVAL_OPTIMISTIC" in md
    assert "fit_1" in md and "caliper replay" in md


def test_report_states_the_dated_predictions(folder):
    """D693: the forecast step's numbers in report.json and report.md, the version 10
    report without them, and nothing from an unconverged fit."""
    b = _bundle(folder)
    rep, md = build(b)
    assert rep["report_version"] == "13"
    pr = rep["predictions"]
    assert pr["ok"] and pr["run_id"] == "analysis_fc" and pr["issued_on"] == "2026-01-01"
    assert [f["plan"] for f in pr["kpi_forecasts"]] == ["today", "suggested"]
    assert pr["shift"]["chance_gain"] == 0.9 and pr["shift"]["reliability"]["plans"] == 19
    assert "What Caliper predicts (check it later)" in md and "predictions.json" in md
    assert (
        "2026-03-16 to 2026-09-13" in md and "gained 84%" in md and "held the true result 79%" in md
    )
    old, old_md = build(b, with_predictions=False)
    assert old["report_version"] == "10" and "predictions" not in old
    assert "What Caliper predicts" not in old_md
    # a failed forecast step is said, not hidden
    for st in b["steps"]:
        if st["step"] == "forecast":
            st.update(ok=False, data=None, errors=[{"code": "E_X", "message": "boom"}])
    rep, md = build(b)
    assert rep["predictions"]["ok"] is False and "boom" in md
    # an unconverged fit: no forecast step runs, and the report says why
    calls = []
    (folder / "s.json").write_text("{}")
    outs = dict(OUTPUTS)
    OUTPUTS[("fit",)] = {
        "ok": True,
        "data": {"run_id": "fit_1", "diagnostics": {"converged": False}},
    }
    try:
        got = pipeline.run(
            pipeline.Settings(source=folder, workspace="w", token="t", spec_file=folder / "s.json"),
            _fake(calls),
            log=lambda m: None,
        )
    finally:
        OUTPUTS.clear()
        OUTPUTS.update(outs)
    assert "forecast" not in [a[0] for a in calls]
    rep, md = build(got.bundle(pipeline.Settings(source=folder, workspace="w", token="t"), "d"))
    assert rep["predictions"]["withheld"] == "not_converged" and "Not made" in md


def test_report_states_the_scenarios(folder):
    """D700: the standard what-ifs, recalibrated, with what the holdout measured; the
    version 12 report without them; nothing from an unconverged fit."""
    b = _bundle(folder)
    rep, md = build(b)
    sc = rep["scenarios"]
    assert sc["ok"] and sc["run_id"] == "analysis_sc" and len(sc["scenarios"]) == 2
    assert "What if (budget scenarios)" in md and "cut the total by 20%, mix kept" in md
    assert "74%" in md  # the holdout's coverage for the kind
    from caliper.brand_report.render import money

    row = next(ln for ln in md.splitlines() if ln.startswith("| cut the total by 20%"))
    assert f"| {money(-4.0, rep['currency'])} |" in row  # the recalibrated centre, not raw -3
    assert "(direction; size untested)" in md
    assert "caliper scenario analysis_adv" in md and "maps learned on simulated" in md
    assert md.index("## Budget shift") < md.index("## What if") < md.index("## What Caliper")
    old, old_md = build(b, with_scenarios=False)
    assert old["report_version"] == "12" and "scenarios" not in old
    assert "What if (budget scenarios)" not in old_md
    assert old_md == build(b, with_scenarios=False)[1]
    for st in b["steps"]:
        if st["step"] == "scenario":
            st.update(ok=False, data=None, errors=[{"code": "E_X", "message": "kaboom"}])
    rep, md = build(b)
    assert rep["scenarios"]["ok"] is False and "kaboom" in md
    # a count KPI with no value: the KPI change only
    b = _bundle(folder)
    for st in b["steps"]:
        if st["step"] == "scenario":
            st["data"]["valued"] = False
    rep, md = build(b)
    assert "Profit change" not in md.split("## What if")[1].split("##")[0]
    # an unconverged fit: withheld
    b = _bundle(folder)
    b["steps"] = [s for s in b["steps"] if s["step"] != "scenario"]
    for st in b["steps"]:
        if st["step"] == "fit":
            st["data"]["diagnostics"] = {"converged": False}
    rep, md = build(b)
    assert rep["scenarios"]["withheld"] == "not_converged"
    assert "it states no what-ifs" in md


def test_report_is_a_pure_function_of_the_bundle(folder):
    b = _bundle(folder)
    assert build(json.loads(json.dumps(b))) == build(b)


def test_report_without_advice_note_falls_back_to_the_advice_wording(folder):
    b = _bundle(folder)
    for s in b["steps"]:
        if s["step"] == "advice":
            s["data"].pop("advice_note")
    rep, md = build(b)
    assert rep["tests"]["advice_note"] == ADVICE_FALLBACK and ADVICE_FALLBACK in md


def test_cli_report_needs_a_token(folder):
    res = CliRunner().invoke(app, ["report", str(folder), "--json"], env={"CALIPER_TOKEN": ""})
    env = json.loads(res.stdout)
    assert res.exit_code == 1 and env["errors"][0]["code"] == "E_UNAUTHENTICATED"


def test_cli_report_needs_a_data_folder(tmp_path):
    res = CliRunner().invoke(app, ["report", str(tmp_path), "--token", "x", "--json"])
    env = json.loads(res.stdout)
    assert res.exit_code == 1 and env["errors"][0]["code"] == "E_SOURCE"


def test_ignored_output_folder():
    root = Path(__file__).resolve().parents[2]
    assert "caliper-report/" in (root / ".gitignore").read_text().splitlines()


def test_an_unconverged_default_fit_is_refitted_once_with_the_next_seed(folder, tmp_path):
    calls, fits = [], iter([False, True])
    base = _fake(calls)

    def run(args, token=None):
        out = base(args, token)
        if args[0] == "fit":
            out["data"]["diagnostics"]["converged"] = next(fits)
            out["data"]["run_id"] = f"fit_{len([a for a in calls if a[0] == 'fit'])}"
        return out

    st = pipeline.Settings(source=folder, workspace="w", token="t", out=tmp_path / "o")
    got = pipeline.run(st, run, log=lambda m: None)
    fit_calls = [a for a in calls if a[0] == "fit"]
    assert len(fit_calls) == 2
    seeds = [
        json.loads(Path(a[a.index("--spec") + 1]).read_text())["sampler"]["seed"] for a in fit_calls
    ]
    assert seeds == [1, 2]
    assert next(a for a in calls if a[0] == "trust")[2] == "fit_2"  # the refit is graded
    assert next(x for x in got.steps if x["step"] == "spec")["data"]["spec"]["sampler"]["seed"] == 2
    rep, md = build(got.bundle(st, "d"))
    assert rep["fit"]["retried_after"] == "fit_1" and "`fit_1`" in md
    assert (tmp_path / "o" / "spec.json").is_file()


def test_a_given_spec_is_not_refitted(folder, tmp_path):
    calls = []
    base = _fake(calls)

    def run(args, token=None):
        out = base(args, token)
        if args[0] == "fit":
            out["data"]["diagnostics"]["converged"] = False
        return out

    spec = tmp_path / "s.json"
    spec.write_text("{}")
    pipeline.run(
        pipeline.Settings(source=folder, workspace="w", token="t", spec_file=spec),
        run,
        log=lambda m: None,
    )
    assert len([a for a in calls if a[0] == "fit"]) == 1


def _reverse_keys(x):
    if isinstance(x, dict):
        return {k: _reverse_keys(x[k]) for k in reversed(list(x))}
    if isinstance(x, list):
        return [_reverse_keys(v) for v in x]
    return x


def test_report_does_not_depend_on_key_order(folder):
    # Postgres JSONB stores the bundle with its keys reordered; replay must still match
    b = _bundle(folder)
    assert build(_reverse_keys(b)) == build(b)


@pytest.mark.db
def test_a_recorded_report_replays(folder, session, workspace):
    """Through Postgres JSONB (which reorders keys) and back, the runner gives the hash
    that was recorded."""
    from datetime import UTC, datetime

    from caliper.analyses import VERSIONS, output_hash
    from caliper.contracts import Actor, Diagnostics, EngineInfo, RunKind, RunResult, RunStatus
    from caliper.manifest import build_manifest
    from caliper.runs import execute
    from caliper.runs.store import load_manifest, save_result

    b = _bundle(folder)
    rep, md = build(b)
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version=VERSIONS["brand_report"]),
        Actor(kind="system", id="cli"),
        params={"bundle": b},
    )
    m = m.model_copy(update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)})
    from caliper.brand_report.render import chart_files

    h = output_hash({"report": rep, "markdown": md, "charts": chart_files(rep)})
    save_result(
        session,
        RunResult(manifest=m, diagnostics=Diagnostics(converged=True), estimates=[], result_hash=h),
        workspace_id=workspace,
    )
    session.flush()
    session.expire_all()
    stored, stored_hash = load_manifest(session, m.run_id)
    assert stored_hash == h
    assert execute(stored).result_hash == h


def test_the_token_goes_to_the_runner_not_the_command_line(folder):
    calls, tokens = [], []
    got = pipeline.run(
        pipeline.Settings(source=folder, workspace="w", token="SECRET9"),
        _fake(calls, tokens=tokens),
        log=lambda m: None,
    )
    assert all("SECRET9" not in a for args in calls for a in args)
    assert dict(tokens)["fit"] == "SECRET9" and dict(tokens)["readiness"] is None
    fit = next(x for x in got.steps if x["step"] == "fit")
    assert fit["command"].endswith("--token <token>")


def test_cli_runner_passes_the_token_in_the_environment(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]

        class P:
            stdout = '{"ok": true, "data": {}}'
            returncode = 0

        return P()

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    monkeypatch.setenv("CALIPER_TOKEN", "OUTER")
    pipeline.cli(["version"], "SECRET9")
    assert "SECRET9" not in " ".join(seen["cmd"]) and seen["env"]["CALIPER_TOKEN"] == "SECRET9"
    pipeline.cli(["version"], None)
    assert "CALIPER_TOKEN" not in seen["env"]  # a step that needs no token gets none


def test_a_channel_with_no_spend_is_left_out_and_named(folder):
    load = {**LOAD, "channels": [*LOAD["channels"], {"channel_id": "tv", "spend_in_geos": 0.0}]}
    spec = default_spec(DataManifest.model_validate(MANIFEST), load)
    assert [c.name for c in spec.channels] == ["meta", "search"]
    OUT = dict(OUTPUTS)
    OUT[("data", "load")] = {"ok": True, "data": load}
    calls = []

    def run(args, token=None):
        calls.append(args)
        for key, out in OUT.items():
            if tuple(args[: len(key)]) == key:
                return json.loads(json.dumps(out))
        raise AssertionError(args)

    st = pipeline.Settings(source=folder, workspace="w", token="t")
    got = pipeline.run(st, run, log=lambda m: None)
    rep, md = build(got.bundle(st, "d"))
    assert rep["spec"]["dropped_channels"] == ["tv"] and "no spend in the data: tv" in md


def test_only_the_loaders_experiment_files_turn_calibration_on(folder):
    (folder / "experiments.md").write_text("notes")
    assert not pipeline.has_experiments(folder)
    (folder / "experiments.parquet").write_bytes(b"")
    assert pipeline.has_experiments(folder)


def test_a_failed_trust_report_still_gives_a_report(folder):
    calls = []
    st = pipeline.Settings(source=folder, workspace="w", token="t")
    got = pipeline.run(st, _fake(calls, fail=("trust", "run")), log=lambda m: None)
    assert got.failed is None
    rep, md = build(got.bundle(st, "d"))
    assert rep["complete"] and rep["channels"] and rep["replan"]
    assert "the trust report failed" in md and "E_FAKE" in md


def _with(bundle, step, **data):
    for x in bundle["steps"]:
        if x["step"] == step:
            x["data"].update(data)
    return bundle


@pytest.mark.parametrize(
    "kpi, unit, caused",
    [
        ({"name": "orders", "is_revenue": False}, "orders per USD spent", "Orders caused"),
        (
            {"name": "orders", "is_revenue": False, "revenue_per_kpi": 40.0},
            "USD of value per USD spent",
            "Value caused",
        ),
    ],
)
def test_units_follow_the_kpi(tmp_path, kpi, unit, caused):
    import yaml

    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({**MANIFEST, "kpi": kpi}))
    rep, md = build(_bundle(tmp_path))
    assert unit in md and caused in md
    if not kpi.get("revenue_per_kpi"):
        assert "USD 28.00m" not in md and "28.00m" in md  # a count, not money
        assert "below 1 does not mean a loss" in md


def test_an_experiments_table_that_calibrates_nothing_is_said_plainly(folder):
    b = _with(
        _bundle(folder), "fit", calibration={"channels": [], "skipped": [], "scope": "window"}
    )
    _, md = build(b)
    assert "no test in it could calibrate a channel" in md and "no channel" not in md


def test_budget_table_handles_forced_cuts_and_missing_multipliers(folder):
    b = _bundle(folder)
    g = next(x for x in b["steps"] if x["step"] == "advice")["data"]["gated"]
    g.update(changed=["meta"], forced=["search"], multipliers={"meta": None}, width_unknown=["tv"])
    _, md = build(b)
    assert "| meta |" in md and "changed |" in md
    assert "a cut the spending cap forces" in md and "unknown: tv" in md


def test_an_unconverged_report_withholds_the_plan_and_the_test_values(folder):
    """D651: the messy-data dry run's unconverged report scaled TikTok x1.5 (true next
    dollar 0.55) under a "don't act" banner. Now no plan, gain or test value is shown."""
    from caliper.brand_report.render import chart_files

    b = _with(_bundle(folder), "fit", diagnostics={"converged": False, "problems": ["R-hat"]})
    rep, md = build(b)
    rp, t = rep["replan"], rep["tests"]
    assert rp["withheld"] == t["withheld"] == "not_converged"
    assert rp["moves"] is False and rp["sentence"] is None
    assert rp["gain_bad_case"] is None and rp["gain_mean"] is None and rp["chance_gain"] is None
    assert rp["channels"] == [
        {"channel": "meta", "planned_spend_today": 100.0},
        {"channel": "search", "planned_spend_today": 200.0},
    ]
    assert t["candidates"] == [] and t["headline"] is None
    for leak in ("x1.20", "USD 120", "USD 180", "Go dark", "test meta.", "gains at least"):
        assert leak not in md, leak
    assert "Not shown: the model did not converge" in md and "Not ranked" in md
    assert "Budget: no shift offered until the model converges" in md
    assert "budget.svg" not in chart_files(rep)
    ids = [x["id"] for x in rep["suggestions"]]
    assert ids[0] == "refit_more_draws" and "geo_test:search" in ids
    assert "propose_budget" not in ids
    assert "The suggestions below name the channels" in md
    # every channel decision-ready: no geo-test suggestion for the sentence to point at
    for ch in ("meta", "search"):
        roi = _step_data(b, "estimates")["channels"][ch]["roi"]
        roi.update(calibrated_interval={"ci_low": 1.5, "ci_high": 3.0}, decision_ready=True)
    _step_data(b, "trust")["claims"] = []
    rep, md = build(b)
    assert not [s for s in rep["suggestions"] if s["id"].startswith("geo_test:")]
    assert "The suggestions below name" not in md and "Rerun the report once" in md
    # a converged report is unchanged: plan, gains and ranking all there
    rep, md = build(_bundle(folder))
    assert rep["replan"]["withheld"] is None and rep["tests"]["withheld"] is None
    assert "x1.20" in md and "Go dark." in md and "Not shown" not in md


def test_a_version_4_report_replays_with_the_plan_it_printed():
    """A run recorded before D651 replays to the hash the D650 renderer gave it (frozen in
    the fixture): an unconverged fit's plan and test values, under the warning."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v4.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="4"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert out["report"]["report_version"] == "4" and "withheld" not in out["report"]["replan"]
    assert "don't act on this plan" in out["markdown"]
    assert output_hash(out) == fx["result_hash"]


def test_cli_report_checks_the_spec_and_business_model_first(folder, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    res = CliRunner().invoke(
        app, ["report", str(folder), "--spec", str(bad), "--token", "x", "--json"]
    )
    assert json.loads(res.stdout)["errors"][0]["code"] == "E_BAD_SPEC"
    res = CliRunner().invoke(
        app,
        ["report", str(folder), "--spec", str(tmp_path / "nope.json"), "--token", "x", "--json"],
    )
    assert json.loads(res.stdout)["errors"][0]["code"] == "E_FILE"
    res = CliRunner().invoke(
        app, ["report", str(folder), "--business-model", "zoo", "--token", "x", "--json"]
    )
    assert json.loads(res.stdout)["errors"][0]["code"] == "E_BAD_OPTION"


def test_no_channel_with_spend_ends_with_an_error_not_a_crash(folder):
    load = {**LOAD, "channels": [{"channel_id": "meta", "spend_in_geos": 0.0}]}
    OUT = {**OUTPUTS, ("data", "load"): {"ok": True, "data": load}}

    def run(args, token=None):
        for key, out in OUT.items():
            if tuple(args[: len(key)]) == key:
                return json.loads(json.dumps(out))
        raise AssertionError(args)

    st = pipeline.Settings(source=folder, workspace="w", token="t")
    got = pipeline.run(st, run, log=lambda m: None)
    assert got.failed["step"] == "spec"
    assert got.failed["errors"][0]["code"] == "E_CHANNEL_NO_SPEND"
    rep, md = build(got.bundle(st, "d"))
    assert not rep["complete"] and "E_CHANNEL_NO_SPEND" in md


def test_a_count_kpi_has_no_break_even_verdict_or_money_gains(tmp_path):
    import yaml

    kpi = {"name": "orders", "is_revenue": False}
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({**MANIFEST, "kpi": kpi}))
    _, md = build(_bundle(tmp_path))
    assert "Decision-ready: not applicable" in md and "not decision-ready" not in md
    assert "gains aren't money" in md and "revenue it adds" not in md


def test_a_failed_trust_report_is_a_warning_and_warnings_are_not_repeated(folder):
    st = pipeline.Settings(source=folder, workspace="w", token="t")
    got = pipeline.run(st, _fake([], fail=("trust", "run")), log=lambda m: None)
    for x in got.steps:
        if x["step"] == "load":
            x["warnings"] = [{"code": "W_DATA_X", "message": "a note"}]  # as validate's
    ws = pipeline.step_warnings(got)
    codes = [w["code"] for w in ws]
    assert "W_TRUST_FAILED" in codes and codes.count("W_DATA_X") == 1
    assert "boom" in next(w for w in ws if w["code"] == "W_TRUST_FAILED")["message"]


# --- charts (D645) -----------------------------------------------------------------------


def test_report_has_charts_beside_its_tables(folder):
    import xml.etree.ElementTree as ET

    from caliper.brand_report.render import chart_files

    rep, md = build(_bundle(folder))
    files = chart_files(rep)
    assert rep["charts"] == sorted(files) == ["budget.svg", "contribution.svg", "roi.svg"]
    for name, svg in files.items():
        ET.fromstring(svg)  # well-formed
        assert f"](charts/{name})" in md
    roi = files["roi.svg"]
    assert "break-even" in roi and ">meta<" in roi and "1.90 (1.20 to 3.10)" in roi
    assert "today" in files["budget.svg"] and "proposed" in files["budget.svg"]
    # the images sit before the tables they picture
    assert md.index("charts/roi.svg") < md.index("| Channel | ROI")
    assert md.index("charts/budget.svg") < md.index("| Channel | Planned spend today")


def test_charts_are_a_pure_function_of_the_report(folder):
    from caliper.brand_report.render import chart_files

    rep, _ = build(_bundle(folder))
    assert chart_files(json.loads(json.dumps(rep))) == chart_files(rep)


def test_no_budget_chart_without_a_move_and_no_break_even_for_a_count_kpi(folder):
    from caliper.brand_report.render import chart_files

    b = _bundle(folder)
    for s in b["steps"]:
        if s["step"] == "advice":
            s["data"]["gated"]["moves"] = False
    rep, md = build(b)
    assert "budget.svg" not in chart_files(rep) and "charts/budget.svg" not in md
    rep["kpi_is_revenue"], rep["revenue_per_kpi"] = False, None
    assert "break-even" not in chart_files(rep)["roi.svg"]


def test_charts_survive_missing_numbers(folder):
    import xml.etree.ElementTree as ET

    from caliper.brand_report.render import chart_files

    rep, _ = build(_bundle(folder))
    rep["channels"][0].update(roi=None, roi_low=None, roi_high=float("nan"))
    rep["channels"][1].update(contribution_low=None)
    rep["replan"]["channels"][0]["planned_spend_new"] = None
    for svg in chart_files(rep).values():
        ET.fromstring(svg)
        assert "nan" not in svg and "None" not in svg


def test_a_version_1_report_replays_without_charts():
    """A run recorded before the charts (D644) replays to the hash origin/master's renderer
    gave it (frozen in the fixture), so D645 didn't change what a v1 replay checks."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v1.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="1"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert "charts" not in out and "charts" not in out["report"]
    assert output_hash(out) == fx["result_hash"]


def _rep(folder, **fit):
    rep, _ = build(_bundle(folder))
    rep["fit"].update(fit)
    return rep


def test_charts_mark_model_ranges_and_an_unconverged_fit(folder):
    from caliper.brand_report.charts import MODEL_RANGE, UNCONVERGED
    from caliper.brand_report.render import chart_files

    files = chart_files(_rep(folder))
    # meta and search ROI are calibrated; their contributions are the model's own
    assert 'class="range model"' not in files["roi.svg"] and MODEL_RANGE not in files["roi.svg"]
    assert 'class="range model"' in files["contribution.svg"]
    assert MODEL_RANGE in files["contribution.svg"]
    assert all(UNCONVERGED not in f for f in files.values())
    bad = chart_files(_rep(folder, converged=False))
    assert set(bad) == set(files)
    assert all(UNCONVERGED in f for f in bad.values())


def test_charts_take_odd_input(folder):
    import re
    import xml.etree.ElementTree as ET

    from caliper.brand_report.render import chart_files

    rep, _ = build(_bundle(folder))
    long = "a_very_long_channel_name_" * 4
    rep["channels"][0]["channel"] = long
    rep["channels"][1]["channel"] = "x\x01<b>&"
    rep["channels"][1].update(roi=1e300, roi_high=float("inf"))
    rep["replan"]["channels"][0]["planned_spend_new"] = -5.0
    rep["kpi"] = "orders]x"
    for name, svg in chart_files(rep).items():
        ET.fromstring(svg)
        xs = [float(v) for v in re.findall(r' (?:x|x1|x2|cx)="(-?[0-9.]+)"', svg)]
        assert min(xs) >= 0 and max(xs) <= 720, name
        if name != "budget.svg":  # the plan names its own channels
            assert f"<title>{long}:" in svg and f">{long[:27]}…</text>" in svg, name


def test_a_kpi_name_cannot_break_an_image_link(folder):
    from caliper.brand_report.render import _chart

    line = _chart({"charts": ["roi.svg"]}, "roi.svg", "orders] caused [x")[0]
    assert line == "![orders) caused (x](charts/roi.svg)"


def test_nice_ticks():
    from caliper.brand_report.charts import nice_ticks

    assert nice_ticks(0, 10) == [0, 2, 4, 6, 8, 10]
    assert nice_ticks(0.5, 20.0) == [0, 5, 10, 15, 20]
    assert nice_ticks(1.2, 3.1) == [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    t = nice_ticks(-0.3, 3.1)
    assert t == sorted(t) and len(t) >= 2


@pytest.fixture
def demo_ws(db_engine):
    import uuid

    from caliper.auth import issue
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.demo_seed import APPROVER, reset, seed

    wid = f"ws_report_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        seed(s, wid)
        token = issue(s, Actor(kind="user", id=APPROVER), "test")
    yield wid, token
    with session_scope(db_engine) as s:
        reset(s, wid)


def test_cli_report_writes_the_charts_and_drops_stale_ones(folder, tmp_path, monkeypatch, demo_ws):
    wid, token = demo_ws
    orig = pipeline.run
    monkeypatch.setattr(pipeline, "run", lambda st: orig(st, _fake([]), log=lambda m: None))
    from caliper import analyses

    monkeypatch.setattr(analyses, "record", lambda *a, **k: ("report_x", {}))  # no snapshot
    out = tmp_path / "out"
    (out / "charts").mkdir(parents=True)
    (out / "charts" / "budget.svg").write_text("old")
    ADVICE["gated"]["moves"] = False
    try:
        res = CliRunner().invoke(
            app,
            ["report", str(folder), "-w", wid, "--token", token, "--out", str(out), "--json"],
        )
    finally:
        ADVICE["gated"]["moves"] = True
    assert res.exception is None or isinstance(res.exception, SystemExit), repr(res.exception)
    env = json.loads(res.stdout)
    assert env["ok"], env
    assert sorted(p.name for p in (out / "charts").iterdir()) == ["contribution.svg", "roi.svg"]
    assert [Path(p).name for p in env["data"]["charts"]] == ["contribution.svg", "roi.svg"]
    md = (out / "report.md").read_text()
    assert "](charts/roi.svg)" in md and "charts/budget.svg" not in md


def test_chart_amounts_keep_three_figures():
    from caliper.brand_report.charts import short, short_tick

    got = [short(v) for v in (7e6, 6.4e6, 2.12e6, 999_960, 12_345, 1_234, 9.996, 0.5, -2.5e6)]
    assert got == ["7.00m", "6.40m", "2.12m", "1.00m", "12.3k", "1,234", "10", "0.500", "-2.50m"]
    assert [short_tick(v) for v in (0, 1e7, 2.5e7, 0.5)] == ["0", "10m", "25m", "0.5"]


# --- goals and budget limits from the intake (D646) ------------------------------------

INTAKE = {
    "brand": "Test Goods",
    "business_model": "DTC ecommerce",
    "kpis": [{"name": "revenue", "is_revenue": True, "source": "shopify"}],
    "channels": [
        {"name": "meta"},
        {"name": "search", "fixed_budget": True},
        {"name": "tv", "fixed_budget": True},
    ],
    "regions": "US states",
    "goals": {"target_roi": 1.0, "monthly_budget": 50000, "max_channel_growth": 2.0},
}


def _goals(**over):
    from caliper.contracts.intake import Intake

    raw = json.loads(json.dumps(INTAKE))
    raw["goals"].update(over)
    return pipeline.goals_from_intake(Intake.model_validate(raw), Path("context/intake.yaml"))


def test_plan_limits_pass_the_intakes_limits_to_the_re_plan():
    lim = pipeline.plan_limits(_goals(), ["meta", "search"])
    assert lim["fixed"] == ["search"] and lim["fixed_not_in_model"] == ["tv"]
    a = lim["args"]
    assert a[a.index("--max-multiplier") + 1] == "2" and a[a.index("--min-multiplier") + 1] == "0.5"
    assert a[a.index("--adjustable") + 1] == "meta" and a[a.index("--cap-monthly") + 1] == "50000"
    # every channel fixed: nothing moves, and the budget (unreachable by moving nothing) is dropped
    allfix = pipeline.plan_limits(_goals(), ["search"])
    assert allfix["all_fixed"] and allfix["monthly_budget_used"] is None
    assert allfix["args"] == ["--max-multiplier", "1", "--min-multiplier", "1"]
    # no fixed channel in the model: no --adjustable (an empty one would mean every channel)
    assert "--adjustable" not in pipeline.plan_limits(_goals(), ["meta", "radio"])["args"]


def test_pipeline_gives_the_limits_to_the_advice_step_and_records_them(folder):
    calls = []
    st = pipeline.Settings(source=folder, workspace="w", token="t", goals=_goals())
    got = pipeline.run(st, _fake(calls), log=lambda m: None)
    adv = next(a for a in calls if a[0] == "recommend-test")
    assert "--cap-monthly" in adv and adv[adv.index("--adjustable") + 1] == "meta"
    b = got.bundle(st, "2026-01-01")
    assert b["goals"]["limits"]["fixed"] == ["search"] and b["goals"]["target_roi"] == 1.0
    # without an intake the bundle (and so a replay's hash) is as before
    assert "goals" not in _bundle(folder)


def test_report_compares_each_range_with_the_target(folder):
    st = pipeline.Settings(source=folder, workspace="w", token="t", goals=_goals())
    b = pipeline.run(st, _fake([]), log=lambda m: None).bundle(st, "2026-01-01")
    rep, md = build(b)
    assert rep["report_version"] == "13"
    (t,) = rep["goals"]["targets"]
    verdicts = {c["channel"]: c["verdict"] for c in t["channels"]}
    assert verdicts == {"meta": "meets", "search": "unclear"}  # 1.2-3.1 and 0.5-20 vs 1.0
    assert "## Your goals" in md and "meets for meta; can't tell yet for search" in md
    assert "Kept at today's level (fixed in the intake): search" in md
    assert "not a channel of this model, so not applied: tv" in md
    assert "at most USD 50k a month in total" in md
    assert "haven't been checked separately" in md  # 2.0x isn't the default limit
    assert "It spends no more in total than today's plan" not in md


def test_a_cost_per_kpi_target_is_compared_in_value_per_unit_spent(tmp_path):
    import yaml

    kpi = {"name": "orders", "is_revenue": False, "revenue_per_kpi": 40.0}
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({**MANIFEST, "kpi": kpi}))
    g = _goals(target_roi=None, target_cost_per_kpi=10.0)  # 40 / 10 = 4 of value per USD
    st = pipeline.Settings(source=tmp_path, workspace="w", token="t", goals=g)
    rep, md = build(pipeline.run(st, _fake([]), log=lambda m: None).bundle(st, "d"))
    (t,) = rep["goals"]["targets"]
    assert t["roi_units"] == 4.0
    assert {c["channel"]: c["verdict"] for c in t["channels"]} == {
        "meta": "misses",
        "search": "unclear",
    }
    assert "at most USD 10 per orders (that is, at least 4.00 USD of value per USD spent)" in md


def test_a_cost_per_kpi_target_on_a_revenue_kpi_is_not_applicable(folder):
    g = _goals(target_roi=None, target_cost_per_kpi=10.0)
    st = pipeline.Settings(source=folder, workspace="w", token="t", goals=g)
    rep, md = build(pipeline.run(st, _fake([]), log=lambda m: None).bundle(st, "d"))
    (t,) = rep["goals"]["targets"]
    assert t["roi_units"] is None and {c["verdict"] for c in t["channels"]} == {"not_applicable"}
    assert "a cost per unit doesn't apply" in md and "Your cost-per-unit target" not in md


def test_goals_are_shown_when_the_report_stops_early(folder):
    st = pipeline.Settings(source=folder, workspace="w", token="t", goals=_goals())
    got = pipeline.run(st, _fake([], fail=("fit",)), log=lambda m: None)
    rep, md = build(got.bundle(st, "d"))
    assert rep["goals"]["limits"] is None and "weren't applied" in md


def test_without_goals_the_report_reads_as_version_2(folder):
    b = _bundle(folder)
    rep3, md3 = build(b)
    rep2, md2 = build(b, with_goals=False, with_suggestions=False)
    assert rep3["goals"] is None and "goals" not in rep2 and rep2["report_version"] == "2"
    rep3, md3 = build(b, with_suggestions=False)
    assert md3 == md2 and rep3["report_version"] == "3"


def test_a_version_2_report_replays_without_goals():
    """A run recorded before the goals (D645) replays to the hash the D645 renderer gave it
    (frozen in the fixture), so D646 didn't change what a v2 replay checks."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v2.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="2"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert "goals" not in out["report"] and out["report"]["report_version"] == "2"
    assert output_hash(out) == fx["result_hash"]


def test_cli_report_checks_the_intake_first(folder, tmp_path):
    res = CliRunner().invoke(
        app,
        ["report", str(folder), "--intake", str(tmp_path / "no.yaml"), "--token", "x", "--json"],
    )
    assert json.loads(res.stdout)["errors"][0]["code"] == "H_INTAKE_MISSING"
    bad = tmp_path / "intake.yaml"
    bad.write_text("brand: x\ngoals: {min_channel_cut: 2}\n")
    res = CliRunner().invoke(
        app, ["report", str(folder), "--intake", str(bad), "--token", "x", "--json"]
    )
    assert json.loads(res.stdout)["errors"][0]["code"] == "E_INTAKE_INVALID"


def test_a_budget_the_plan_cant_meet_falls_back_to_todays_total(folder):
    """Review (D646): a monthly budget below fixed spend plus every cut at its limit is
    refused by the re-plan; the report plans within today's total and says why, instead
    of stopping."""
    calls = []
    base = _fake(calls)

    def run(args, token=None):
        if args[0] == "recommend-test" and "--cap-monthly" in args:
            calls.append(args)
            return {
                "ok": False,
                "errors": [{"code": "E_VOI_SETUP", "message": "the cap is below the least"}],
            }
        return base(args, token)

    st = pipeline.Settings(source=folder, workspace="w", token="t", goals=_goals())
    got = pipeline.run(st, run, log=lambda m: None)
    assert got.failed is None and [s["step"] for s in got.steps][-5:] == [
        "advice_budget",
        "advice",
        "forecast",
        "scenario",
        "trust",
    ]
    advice = [a for a in calls if a[0] == "recommend-test"]
    assert "--cap-monthly" in advice[0] and "--cap-monthly" not in advice[1]
    assert "--adjustable" in advice[1]  # the other limits stay
    codes = {w["code"] for w in pipeline.step_warnings(got)}
    assert "W_ADVICE_BUDGET_FAILED" in codes
    rep, md = build(got.bundle(st, "d"))
    lim = rep["goals"]["limits"]
    assert (
        lim["budget_refused"] == "the cap is below the least" and lim["monthly_budget_used"] is None
    )
    assert "couldn't be met" in md and "the cap is below the least" in md
    assert rep["replan"] is not None and "Budget limits the budget shift used" in md


def test_fixed_channels_are_labelled_as_fixed_and_unconverged_goals_flagged(folder):
    st = pipeline.Settings(source=folder, workspace="w", token="t", goals=_goals())
    b = pipeline.run(st, _fake([]), log=lambda m: None).bundle(st, "d")
    for s in b["steps"]:
        if s["step"] == "advice":
            s["data"]["gated"]["changed"] = ["meta"]
            s["data"]["gated"]["not_informed"] = ["search"]
            s["data"]["gated"]["spend"]["search"] = 200.0
    _, md = build(b)
    row = next(x for x in md.splitlines() if x.startswith("| search | USD 200"))
    assert "fixed in the intake" in row and "hasn't informed" not in row
    for s in b["steps"]:
        if s["step"] == "fit":
            s["data"]["diagnostics"]["converged"] = False
    _, md = build(b)
    goals = md[md.index("## Your goals") : md.index("## Budget shift")]
    assert "did not converge" in goals
    assert "Budget limits for the budget shift (not shown until the model converges)" in goals
    assert "The test advice uses the same limits" not in goals  # there's no ranking to use them


def test_with_every_channel_fixed_the_test_advice_says_why_nothing_is_worth_testing(folder):
    raw = json.loads(json.dumps(INTAKE))
    for c in raw["channels"]:
        c["fixed_budget"] = True
    from caliper.contracts.intake import Intake

    g = pipeline.goals_from_intake(Intake.model_validate(raw), Path("i.yaml"))
    st = pipeline.Settings(source=folder, workspace="w", token="t", goals=g)
    calls = []
    rep, md = build(pipeline.run(st, _fake(calls), log=lambda m: None).bundle(st, "d"))
    adv = next(a for a in calls if a[0] == "recommend-test")
    assert "--cap-monthly" not in adv and adv[adv.index("--max-multiplier") + 1] == "1"
    assert "Every channel's spend is fixed in the intake, so no test result" in md
    assert "Every channel's spend is fixed in the intake, so it moves nothing" in md


# --- suggestions tracked across reports (D647) ----------------------------------------------


def _step_data(bundle, name):
    return next(s for s in bundle["steps"] if s["step"] == name)["data"]


def test_a_report_ranks_suggestions_with_fixed_ids(folder):
    rep, md = build(_bundle(folder))
    ids = [x["id"] for x in rep["suggestions"]]
    # meta is decision-ready with grade B; search spans break-even and is graded C
    assert ids == ["geo_test:search", "propose_budget"]
    s = rep["suggestions"][0]
    assert s["who"] == "person" and s["status"] == "new" and s["first_seen"] == "2026-01-01"
    assert "spans break-even" in s["why"] and "trust grade is C" in s["why"]
    assert s["measure"]["roi_low"] == 0.5 and s["measure"]["roi_interval"] == "calibrated"
    assert rep["since_previous"] is None
    assert "## Suggestions" in md and "`geo_test:search`" in md
    assert "## Since the last report" not in md


def test_geo_tests_are_ordered_by_planned_spend(folder):
    b = _bundle(folder)
    _step_data(b, "trust")["claims"][0]["grade"] = "D"  # meta now calls for a test too
    rep, _ = build(b)
    # search plans 200 today, meta 100
    assert [x["id"] for x in rep["suggestions"]][:2] == ["geo_test:search", "geo_test:meta"]


def test_an_unconverged_fit_leads_and_blocks_the_budget_suggestion(folder):
    b = _bundle(folder)
    _step_data(b, "fit")["diagnostics"] = {"converged": False, "problems": ["rhat 1.2"]}
    rep, _ = build(b)
    ids = [x["id"] for x in rep["suggestions"]]
    assert ids[0] == "refit_more_draws" and "propose_budget" not in ids
    assert "rhat 1.2" in rep["suggestions"][0]["why"]


def test_an_unconverged_fit_with_control_outliers_asks_for_the_data_fix_first(folder):
    # the messy-data dry run (D650): a few percentage values in price_index stopped the fit
    b = _bundle(folder)
    _step_data(b, "fit")["diagnostics"] = {
        "converged": False,
        "problems": ["R-hat 1.75 >= 1.01", "xi_c[price_index] R-hat 1.75"],
    }
    next(s for s in b["steps"] if s["step"] == "validate").setdefault("warnings", []).append(
        {
            "code": "W_DATA_CONTROL_OUTLIER",
            "message": "[controls_daily] price_index: 8 value(s) far from its usual level",
            "hint": "fix it",
        }
    )
    rep, md = build(b)
    ids = [x["id"] for x in rep["suggestions"]]
    assert ids[:2] == ["fix_data:W_DATA_CONTROL_OUTLIER:price_index", "refit_more_draws"]
    assert "failing checks include price_index" in rep["suggestions"][0]["why"]
    assert "Fix the data first: price_index has outlying values" in md
    # converged: no data-fix suggestion, the warning stays a data note
    _step_data(b, "fit")["diagnostics"] = {"converged": True, "problems": []}
    rep, _ = build(b)
    assert not any(x["id"].startswith("fix_data:") for x in rep["suggestions"])


def test_a_failed_step_is_the_first_suggestion(folder):
    st = pipeline.Settings(source=folder, workspace="w", token="t")
    got = pipeline.run(st, _fake([], fail=("fit",)), log=lambda m: None)
    rep, _ = build(got.bundle(st, "d"))
    assert [x["id"] for x in rep["suggestions"]] == ["fix_step:fit"]
    assert "fix it" in rep["suggestions"][0]["text"]


def test_a_count_kpi_without_value_asks_for_one(tmp_path):
    import yaml

    kpi = {"name": "orders", "is_revenue": False}
    (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({**MANIFEST, "kpi": kpi}))
    st = pipeline.Settings(source=tmp_path, workspace="w", token="t")
    rep, _ = build(pipeline.run(st, _fake([]), log=lambda m: None).bundle(st, "d"))
    ids = [x["id"] for x in rep["suggestions"]]
    assert ids[0] == "add_revenue_per_kpi"
    # no break-even to read a count against, so only the low grade calls for a test
    assert (
        "spans break-even"
        not in next(x for x in rep["suggestions"] if x["channel"] == "search")["why"]
    )


def _rerun(folder, previous, actions=None, day="2026-02-01"):
    from caliper.brand_report.suggestions import previous_entry

    b = _bundle(folder)
    b["generated_on"] = day
    srch = _step_data(b, "estimates")["channels"]["search"]["roi"]
    srch["calibrated_interval"] = {"ci_low": 1.4, "ci_high": 4.0}  # a test narrowed it
    srch["decision_ready"] = True
    _step_data(b, "trust")["claims"][1]["grade"] = "B"
    _step_data(b, "load")["last_day"] = "2026-01-31"
    b["previous"] = previous_entry(json.loads(json.dumps(previous)), "out/report.json")
    if actions is not None:
        b["actions"] = actions
    return build(b)


def test_the_next_report_says_what_was_resolved_and_how_the_range_moved(folder):
    first, _ = build(_bundle(folder))
    acts = [
        {"suggestion": "geo_test:search", "date": "2026-01-10", "note": "4-week geo test"},
        {"suggestion": "nonsense", "date": "2026-01-11", "note": None},
    ]
    rep, md = _rerun(folder, first, acts)
    sp = rep["since_previous"]
    assert sp["comparable"] and sp["previous"]["generated_on"] == "2026-01-01"
    tracked = {x["id"]: x for x in sp["suggestions"]}
    assert tracked["geo_test:search"]["status"] == "resolved"
    assert tracked["geo_test:search"]["acted_on"][0]["note"] == "4-week geo test"
    assert tracked["geo_test:search"]["now"]["roi_low"] == 1.4
    assert tracked["propose_budget"]["status"] == "open"
    # still open: keeps the date it was first made
    pb = next(x for x in rep["suggestions"] if x["id"] == "propose_budget")
    assert pb["status"] == "open" and pb["first_seen"] == "2026-01-01"
    search = next(c for c in sp["channels"] if c["channel"] == "search")
    assert search["change"] == "narrower" and search["like_for_like"]
    assert search["width_ratio"] == round(2.6 / 19.5, 3)
    assert search["estimate_outside_earlier_range"] is False
    assert sp["inputs"] == [{"what": "data ends", "before": "2025-12-31", "now": "2026-01-31"}]
    assert sp["unknown_actions"] == ["nonsense"]
    assert "## Since the last report" in md and "**no longer applies**" in md
    assert "4-week geo test" in md and "1 of its 2 suggestions no longer apply" in md
    assert "trust grade then C, now B" in md
    assert "data ends: 2025-12-31, now 2026-01-31" in md


def test_another_brands_report_is_not_compared(folder):
    first, _ = build(_bundle(folder))
    first["brand"] = "Other Co"
    rep, md = _rerun(folder, first)
    sp = rep["since_previous"]
    assert sp["comparable"] is False and sp["channels"] == [] and "Other Co" in sp["reason"]
    assert all(x["status"] == "new" for x in rep["suggestions"])
    assert "Not compared" in md


def test_a_report_from_before_suggestions_is_tracked_with_todays_rules(folder):
    v3, _ = build(_bundle(folder), with_suggestions=False)
    assert "suggestions" not in v3
    rep, md = _rerun(folder, v3)
    sp = rep["since_previous"]
    assert sp["previous"]["derived"] is True
    assert {x["id"]: x["status"] for x in sp["suggestions"]} == {
        "geo_test:search": "resolved",
        "propose_budget": "open",
    }
    assert "predates tracked suggestions" in md


def test_previous_entry_refuses_what_isnt_a_report():
    from caliper.brand_report.suggestions import previous_entry

    for bad in ([], {}, {"channels": []}, {"channels": "x", "report_version": "4", "fit": {}}):
        with pytest.raises(ValueError):
            previous_entry(bad, "x")


def test_a_rerun_with_the_previous_report_replays(folder):
    """The earlier report and the actions are in the bundle, so replay re-derives the
    comparison (the run's params are all it reads)."""
    from caliper.analyses import VERSIONS, _brand_report_output, output_hash
    from caliper.brand_report.suggestions import previous_entry
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    first, _ = build(_bundle(folder))
    b = _bundle(folder)
    b["previous"] = previous_entry(first, "out/report.json")
    b["actions"] = [
        {"suggestion": "geo_test:search", "date": "2026-01-10", "note": None, "by": None}
    ]
    rep, md = build(b)
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version=VERSIONS["brand_report"]),
        Actor(kind="system", id="cli"),
        params={"bundle": json.loads(json.dumps(b))},
    )
    out = _brand_report_output(m)
    assert out["report"] == json.loads(json.dumps(rep)) and out["markdown"] == md
    assert output_hash(out) == output_hash(_brand_report_output(m))


def test_a_version_3_report_replays_without_suggestions():
    """A run recorded before the suggestions (D646) replays to the hash the D646 renderer
    gave it (frozen in the fixture)."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v3.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="3"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert "suggestions" not in out["report"] and out["report"]["report_version"] == "3"
    assert out["report"]["goals"] is not None
    assert output_hash(out) == fx["result_hash"]


def test_cli_report_checks_previous_and_actions_first(folder, tmp_path):
    def env(*extra):
        res = CliRunner().invoke(app, ["report", str(folder), "--token", "x", *extra, "--json"])
        return json.loads(res.stdout)

    junk = tmp_path / "junk.json"
    junk.write_text('{"not": "a report"}')
    assert env("--previous", str(junk))["errors"][0]["code"] == "E_PREVIOUS_INVALID"
    assert env("--previous", str(tmp_path / "none.json"))["errors"][0]["code"] == (
        "E_PREVIOUS_INVALID"
    )
    assert env("--previous", str(junk), "--no-compare")["errors"][0]["code"] == "E_BAD_OPTION"
    assert env("--actions", str(tmp_path / "none.yaml"))["errors"][0]["code"] == (
        "E_ACTIONS_MISSING"
    )
    bad = tmp_path / "actions.yaml"
    bad.write_text("actions:\n  - suggestion: geo_test:meta\n    when: yesterday\n")
    assert env("--actions", str(bad))["errors"][0]["code"] == "E_ACTIONS_INVALID"


def test_a_failed_report_resolves_nothing_and_passes_the_history_on(folder):
    """Review (D647): a run that stops early can't say a suggestion no longer applies, and
    the next report compares with the complete one before it, keeping first_seen."""
    from caliper.brand_report.suggestions import previous_entry

    first, _ = build(_bundle(folder))
    st = pipeline.Settings(source=folder, workspace="w", token="t")
    b = pipeline.run(st, _fake([], fail=("fit",)), log=lambda m: None).bundle(st, "2026-01-15")
    b["previous"] = previous_entry(json.loads(json.dumps(first)), "out/report.json")
    failed, md = build(b)
    sp = failed["since_previous"]
    assert {x["status"] for x in sp["suggestions"]} == {"unknown"}
    assert "stopped early" in md and "no longer applies" not in md.split("## Since")[1]
    assert failed["carried_previous"]["generated_on"] == "2026-01-01"
    rep, md = _rerun(folder, json.loads(json.dumps(failed)))
    sp = rep["since_previous"]
    assert sp["previous"]["generated_on"] == "2026-01-01"
    assert sp["previous"]["carried_past"]["generated_on"] == "2026-01-15"
    pb = next(x for x in rep["suggestions"] if x["id"] == "propose_budget")
    assert pb["first_seen"] == "2026-01-01" and "stopped early" in md


def test_an_unconverged_report_doesnt_resolve_the_budget_suggestion(folder):
    first, _ = build(_bundle(folder))
    b = _bundle(folder)
    _step_data(b, "fit")["diagnostics"] = {"converged": False, "problems": ["rhat"]}
    from caliper.brand_report.suggestions import previous_entry

    b["previous"] = previous_entry(json.loads(json.dumps(first)), "x")
    rep, _ = build(b)
    st = {x["id"]: x["status"] for x in rep["since_previous"]["suggestions"]}
    assert st == {"geo_test:search": "open", "propose_budget": "unknown"}


def test_no_grades_now_is_unknown_not_resolved(folder):
    """A test suggested for a low grade can't be judged by a report with no grades."""
    from caliper.brand_report.suggestions import previous_entry

    first, _ = build(_bundle(folder))
    b = _bundle(folder)
    srch = _step_data(b, "estimates")["channels"]["search"]["roi"]
    srch["calibrated_interval"] = {"ci_low": 1.4, "ci_high": 4.0}
    srch["decision_ready"] = True
    b["steps"] = [x for x in b["steps"] if x["step"] != "trust"]
    b["previous"] = previous_entry(json.loads(json.dumps(first)), "x")
    rep, _ = build(b)
    t = next(x for x in rep["since_previous"]["suggestions"] if x["id"] == "geo_test:search")
    assert t["status"] == "unknown" and "no trust grade" in t["status_reason"]
    assert {"what": "trust grades", "before": "graded", "now": "not graded"} in rep[
        "since_previous"
    ]["inputs"]


def test_a_change_of_units_tracks_suggestions_but_not_ranges(tmp_path):
    import yaml

    from caliper.brand_report.suggestions import previous_entry

    def report(kpi, day):
        d = tmp_path / day
        d.mkdir()
        (d / "dataset.yaml").write_text(yaml.safe_dump({**MANIFEST, "kpi": kpi}))
        st = pipeline.Settings(source=d, workspace="w", token="t")
        return pipeline.run(st, _fake([]), log=lambda m: None).bundle(st, day)

    first, _ = build(report({"name": "orders", "is_revenue": False}, "2026-01-01"))
    assert first["suggestions"][0]["id"] == "add_revenue_per_kpi"
    b = report({"name": "orders", "is_revenue": False, "revenue_per_kpi": 40.0}, "2026-02-01")
    b["previous"] = previous_entry(json.loads(json.dumps(first)), "x")
    rep, md = build(b)
    sp = rep["since_previous"]
    assert sp["ranges_compared"] is False and sp["channels"] == []
    assert "units changed" in sp["ranges_reason"] and "Channel ranges aren't compared" in md
    st = {x["id"]: x["status"] for x in sp["suggestions"]}
    assert st["add_revenue_per_kpi"] == "resolved"
    assert {"what": "value per KPI unit", "before": None, "now": 40.0} in sp["inputs"]


def test_spans_break_even_is_said_only_when_it_does(folder):
    b = _bundle(folder)
    _step_data(b, "fit")["diagnostics"] = {"converged": False, "problems": ["rhat"]}
    for ch in ("meta", "search"):
        _step_data(b, "estimates")["channels"][ch]["roi"]["decision_ready"] = False
    rep, _ = build(b)
    meta = [x for x in rep["suggestions"] if x.get("channel") == "meta"]
    assert meta == []  # 1.2 to 3.1 clears break-even; not ready only for convergence


def test_actions_count_only_since_the_suggestion_was_made(folder):
    first, _ = build(_bundle(folder))
    acts = [
        {"suggestion": "propose_budget", "date": "2025-06-01", "note": "long ago"},
        {"suggestion": "propose_budget", "date": "2026-01-20", "note": "drafted"},
    ]
    rep, md = _rerun(folder, first, acts)
    pb = next(x for x in rep["suggestions"] if x["id"] == "propose_budget")
    assert [a["note"] for a in pb["acted_on"]] == ["drafted"] and "long ago" not in md


def test_no_earlier_suggestions_means_no_count_line(folder):
    from caliper.brand_report.suggestions import previous_entry

    first, _ = build(_bundle(folder))
    first["suggestions"] = []
    b = _bundle(folder)
    b["previous"] = previous_entry(first, "x")
    _, md = build(b)
    assert "no longer apply" not in md.split("## What each")[0]


def test_another_brand_reason_is_plain_text(folder):
    first, _ = build(_bundle(folder))
    first["brand"] = "Other Co"
    rep, _ = _rerun(folder, first)
    assert "'" not in rep["since_previous"]["reason"]


def test_read_previous_skips_what_it_cant_use(tmp_path):
    from caliper.cli.main import _read_previous

    assert _read_previous(tmp_path)[1] == "it doesn't exist or isn't a file"
    nan = tmp_path / "nan.json"
    nan.write_text('{"channels": [], "report_version": "4", "fit": {"x": NaN}}')
    assert "non-finite" in _read_previous(nan)[1]
    broken = tmp_path / "broken.json"
    broken.write_text("{")
    assert _read_previous(broken)[0] is None


def test_turning_trust_off_doesnt_resolve_a_failed_trust_report(folder):
    from caliper.brand_report.suggestions import previous_entry

    b = _bundle(folder)
    t = next(x for x in b["steps"] if x["step"] == "trust")
    t.update(ok=False, data=None, errors=[{"code": "E_X", "message": "boom"}])
    first, _ = build(b)
    assert "rerun_trust" in [x["id"] for x in first["suggestions"]]
    b2 = _bundle(folder)
    b2["steps"] = [x for x in b2["steps"] if x["step"] != "trust"]
    b2["previous"] = previous_entry(json.loads(json.dumps(first)), "x")
    rep, md = build(b2)
    t = next(x for x in rep["since_previous"]["suggestions"] if x["id"] == "rerun_trust")
    assert t["status"] == "unknown" and "can't tell for" in md


# --- model checks (D665) ---------------------------------------------------------------------

FIT_CHECKS = {
    "in_sample": {"weeks": 52, "mape": 0.042, "nrmse": 0.061, "r_squared": 0.91},
    "held_out": {
        "weeks": 26,
        "origins": 2,
        "horizon_weeks": 13,
        "mape": 0.12,
        "nrmse": 0.2,
        "r_squared": -0.3,
        "baseline": {"mape": 0.09, "nrmse": 0.15, "r_squared": 0.1},
        "mae_ratio": 1.3,
    },
    "warnings": [
        {
            "code": "W_FIT_HELD_OUT_WORSE_THAN_BASELINE",
            "message": "no better than a simple seasonal guess.",
            "hint": "Check the held-out weeks.",
        }
    ],
}


def test_the_report_shows_sampler_health_and_the_fit_checks(folder):
    b = _bundle(folder)
    _step_data(b, "fit")["diagnostics"] = {
        "converged": True,
        "rhat_max": 1.004,
        "ess_bulk_min": 812.0,
        "ess_tail_min": 655.0,
        "divergences": 0,
    }
    _step_data(b, "trust")["fit_checks"] = FIT_CHECKS
    rep, md = build(b)
    mc = rep["model_checks"]
    assert mc["sampler"]["rhat_max"] == 1.004 and mc["sampler"]["limits"]["ess_bulk_min"] == 400
    assert mc["in_sample"]["r_squared"] == 0.91 and mc["fit_checks_missing"] is None
    assert [x["code"] for x in mc["warnings"]] == ["W_FIT_HELD_OUT_WORSE_THAN_BASELINE"]
    assert "## Model checks" in md and "| R-hat, worst parameter | 1.004 | at most 1.01 |" in md
    assert "| Weeks fitted on | 52 | 4.2% | 0.061 | 0.91 |" in md
    assert "| Held-out weeks: a seasonal guess | 26 | 9.0% | 0.150 | 0.10 |" in md
    assert "Warning `W_FIT_HELD_OUT_WORSE_THAN_BASELINE`" in md
    assert "Neither shows the split between channels is right." in md


def test_without_fit_checks_the_report_says_why(folder):
    b = _bundle(folder)  # TRUST has no fit_checks: a version 1 trust report
    rep, md = build(b)
    assert rep["model_checks"]["in_sample"] is None
    assert "made before they existed" in rep["model_checks"]["fit_checks_missing"]
    assert "## Model checks" in md and "R-hat" in md
    b["steps"] = [x for x in b["steps"] if x["step"] != "trust"]
    rep, md = build(b)
    assert rep["model_checks"]["fit_checks_missing"] == "not run (--no-trust)"


def test_a_version_5_report_replays_without_the_model_checks():
    """A run recorded before D665 replays to the hash master 0f399978's renderer gave it."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v5.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="5"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert out["report"]["report_version"] == "5" and "model_checks" not in out["report"]
    assert "## Model checks" not in out["markdown"]
    assert output_hash(out) == fx["result_hash"]


def test_the_fit_checks_reach_the_report_through_trust_runs_output(folder):
    """The pipeline stores `caliper trust run`'s output, `trust.service.summary` of the
    report: the fit checks must survive it (the D665 review found they didn't)."""
    from caliper.trust.service import summary

    full = {**TRUST, "trust_report_version": "2", "fit_checks": FIT_CHECKS, "ensemble": {}}
    st = pipeline.Settings(source=folder, workspace="w", token="t")
    fake = _fake([])

    def runner(args, tok):
        if args[:2] == ["trust", "run"]:
            return {"ok": True, "data": summary(full), "warnings": [], "errors": []}
        return fake(args, tok)

    b = pipeline.run(st, runner, log=lambda m: None).bundle(st, "2026-01-01")
    rep, md = build(b)
    assert rep["model_checks"]["held_out"]["mae_ratio"] == 1.3
    assert "| Weeks fitted on | 52 | 4.2% | 0.061 | 0.91 |" in md
    assert "fit_checks" not in summary(TRUST)  # a version 1 report's summary is unchanged


REFIT = {
    "dropped_weeks": 8,
    "status": "ok",
    "channels": [
        {"channel": "meta", "median_full": 2.0, "median_short": 2.2, "factor": 1.1,
         "shift_sds": 0.3, "crosses_break_even": False, "unstable": False},
        {"channel": "google", "median_full": 1.5, "median_short": 0.6, "factor": 2.5,
         "shift_sds": 1.8, "crosses_break_even": True, "unstable": True},
    ],
    "limits": {"shift_sds_max": 1.0, "factor_min": 1.25},
    "warnings": [{"code": "W_REFIT_UNSTABLE", "message": "google moved.", "hint": "Look."}],
}  # fmt: skip


def test_the_report_shows_refit_stability(folder):
    """D666: version 7 shows the refit without the last 8 weeks and its warning."""
    b = _bundle(folder)
    _step_data(b, "trust")["fit_checks"] = FIT_CHECKS
    _step_data(b, "trust")["refit_stability"] = REFIT
    rep, md = build(b)
    assert rep["report_version"] == "13"
    rs = rep["model_checks"]["refit_stability"]
    assert rs["missing"] is None and [r["unstable"] for r in rs["channels"]] == [False, True]
    assert "| Refit without the last 8 weeks |" in md
    assert "| google | 1.50 | 0.60 | 2.50x down | 1.8 | yes |" in md
    assert "| meta | 2.00 | 2.20 | 1.10x up | 0.3 | no |" in md
    assert "Warning `W_REFIT_UNSTABLE`: google moved. Look." in md
    assert "a model can be stably wrong" in md


def test_without_refit_stability_the_report_says_why(folder):
    b = _bundle(folder)
    _step_data(b, "trust")["fit_checks"] = FIT_CHECKS  # a version 2 trust report
    rep, md = build(b)
    assert "made before it existed" in rep["model_checks"]["refit_stability"]["missing"]
    assert "- Refit without the last weeks: the trust report has no refit" in md
    _step_data(b, "trust")["refit_stability"] = {
        "dropped_weeks": 8, "status": "skipped", "reason": "30 weeks of history", "channels": []
    }  # fmt: skip
    rep, md = build(b)
    assert "the refit was skipped: 30 weeks of history" in md
    b["steps"] = [x for x in b["steps"] if x["step"] != "trust"]
    rep, md = build(b)
    assert rep["model_checks"]["refit_stability"]["missing"] == "not run (--no-trust)"
    assert md.count("not run (--no-trust)") == 3  # and the prior refit (D667)


def test_a_version_6_report_replays_without_refit_stability():
    """A run recorded before D666 replays to the hash master bcf8f187's renderer gave it."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v6.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="6"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    rep = out["report"]
    assert rep["report_version"] == "6" and "refit_stability" not in rep["model_checks"]
    assert "Refit without" not in out["markdown"]
    assert output_hash(out) == fx["result_hash"]


def test_refit_stability_reaches_the_report_through_trust_runs_output(folder):
    from caliper.trust.service import summary

    full = {**TRUST, "trust_report_version": "3", "fit_checks": FIT_CHECKS,
            "refit_stability": REFIT}  # fmt: skip
    st = pipeline.Settings(source=folder, workspace="w", token="t")
    fake = _fake([])

    def runner(args, tok):
        if args[:2] == ["trust", "run"]:
            return {"ok": True, "data": summary(full), "warnings": [], "errors": []}
        return fake(args, tok)

    b = pipeline.run(st, runner, log=lambda m: None).bundle(st, "2026-01-01")
    rep, md = build(b)
    assert rep["model_checks"]["refit_stability"]["channels"][1]["unstable"] is True
    assert "refit_stability" not in summary({**TRUST, "fit_checks": FIT_CHECKS})


def test_a_late_channel_and_an_unsettled_refit_are_said_plainly(folder):
    b = _bundle(folder)
    _step_data(b, "trust")["fit_checks"] = FIT_CHECKS
    late = {
        "channel": "tiktok",
        "median_full": 3.0,
        "median_short": None,
        "factor": None,
        "shift_sds": None,
        "crosses_break_even": None,
        "unstable": True,
        "note": "no_spend",
    }
    cal = {**REFIT["channels"][0], "note": "calibration_dropped"}
    _step_data(b, "trust")["refit_stability"] = {
        **REFIT, "channels": [cal, late], "rhat_max": 1.08, "refit_settled": False,
        "rhat_limit": 1.01,
    }  # fmt: skip
    _rep, md = build(b)
    assert "| tiktok | 3.00 | no spend before them | n/a | n/a | yes |" in md
    assert "| meta (test left out) | 2.00 | 2.20 | 1.10x up | 0.3 | no |" in md
    assert "worst R-hat was 1.080, over 1.01: it didn't fully settle" in md
    assert "part of its move is the test's, not the data's" in md
    assert "a return at or below zero" not in md


PRIOR = {
    "status": "ok",
    "shift_sigmas": 1.0,
    "channels": [
        {"channel": "meta", "median_default": 2.0, "median_alt": 1.8, "factor": 1.11,
         "direction": "down", "shift_sds": 0.4, "pull": 0.12, "variance_ratio": 0.04,
         "reasons": [], "prior_median": 1.22,
         "prior_median_alt": 0.5, "crosses_break_even": False, "sensitive": False,
         "note": None},
        {"channel": "google", "median_default": 1.5, "median_alt": 0.75, "factor": 2.0,
         "direction": "down", "shift_sds": 1.6, "pull": 0.77, "variance_ratio": 0.36,
         "reasons": ["followed_prior", "little_learned"], "prior_median": 1.22,
         "prior_median_alt": 0.5, "crosses_break_even": True, "sensitive": True,
         "note": None},
    ],
    "limits": {"pull_max": 0.5, "variance_ratio_max": 0.25},
    "rhat_max": 1.003, "refit_settled": True, "rhat_limit": 1.01,
    "warnings": [{"code": "W_PRIOR_SENSITIVE", "message": "google followed.", "hint": "Test."}],
}  # fmt: skip


def test_the_report_shows_prior_sensitivity(folder):
    """D667: version 8 shows the refit under a more sceptical prior and its warning."""
    b = _bundle(folder)
    _step_data(b, "trust")["fit_checks"] = FIT_CHECKS
    _step_data(b, "trust")["refit_stability"] = REFIT
    _step_data(b, "trust")["prior_sensitivity"] = PRIOR
    rep, md = build(b)
    assert rep["report_version"] == "13"
    ps = rep["model_checks"]["prior_sensitivity"]
    assert ps["missing"] is None and [r["sensitive"] for r in ps["channels"]] == [False, True]
    assert "| Refit under a more sceptical prior |" in md
    assert "| google | 1.22 to 0.50 | 1.50 | 0.75 | 2.00x down | 77% | 60% | yes |" in md
    assert "| meta | 1.22 to 0.50 | 2.00 | 1.80 | 1.11x down | 12% | 20% | no |" in md
    assert "keeps at least 50% of the prior's width" in md
    assert "not how it is split between channels" in md
    assert "Warning `W_PRIOR_SENSITIVE`: google followed. Test." in md
    assert "worst R-hat was 1.003." in md and "assumption, not that it is right" in md
    assert md.index("Refit without the last") < md.index("Refit under a more sceptical")


def test_without_prior_sensitivity_the_report_says_why(folder):
    b = _bundle(folder)
    _step_data(b, "trust")["fit_checks"] = FIT_CHECKS
    _step_data(b, "trust")["refit_stability"] = REFIT  # a version 3 trust report
    rep, md = build(b)
    assert "made before it existed" in rep["model_checks"]["prior_sensitivity"]["missing"]
    assert "- Refit under a more sceptical prior: the trust report has no prior" in md
    _step_data(b, "trust")["prior_sensitivity"] = {
        "status": "refused", "reason": "ValueError: no", "channels": [], "warnings": []
    }  # fmt: skip
    _rep, md = build(b)
    assert "the refit was refused: ValueError: no" in md
    # refused, but the width part (no refit needed) is there: shown, the refusal said
    _step_data(b, "trust")["prior_sensitivity"] = {
        **PRIOR, "status": "refused", "reason": "ValueError: no", "rhat_max": None,
        "channels": [{**PRIOR["channels"][1], "median_alt": None, "factor": None,
                      "direction": None, "pull": None}],
    }  # fmt: skip
    _rep, md = build(b)
    assert "| google | 1.22 to 0.50 | 1.50 | n/a | n/a | n/a | 60% | yes |" in md
    assert "The sceptical refit itself was refused, so only the width part is shown." in md
    b["steps"] = [x for x in b["steps"] if x["step"] != "trust"]
    rep, md = build(b)
    assert rep["model_checks"]["prior_sensitivity"]["missing"] == "not run (--no-trust)"
    assert md.count("not run (--no-trust)") == 3


def test_calibrated_and_test_prior_channels_are_said_plainly(folder):
    b = _bundle(folder)
    _step_data(b, "trust")["fit_checks"] = FIT_CHECKS
    _step_data(b, "trust")["refit_stability"] = REFIT
    cal = {**PRIOR["channels"][0], "note": "calibrated"}
    tp = {**PRIOR["channels"][1], "note": "test_prior", "pull": None, "sensitive": False,
          "prior_median_alt": 1.22, "variance_ratio": None}  # fmt: skip
    nope = {**PRIOR["channels"][0], "channel": "tiktok", "median_alt": None, "factor": None,
            "direction": None, "pull": None, "shift_sds": None}  # fmt: skip
    _step_data(b, "trust")["prior_sensitivity"] = {
        **PRIOR, "channels": [cal, tp, nope], "warnings": [], "refit_settled": False,
        "rhat_max": 1.05,
    }  # fmt: skip
    _rep, md = build(b)
    assert "| meta (with its test) | 1.22 to 0.50 |" in md
    assert "| google | the test's, not moved | 1.50 | 0.75 | 2.00x down | n/a | n/a | no |" in md
    assert "| tiktok | 1.22 to 0.50 | 2.00 | n/a | n/a | n/a | 20% | no |" in md
    assert "the test, not only the data, holds it in place" in md
    assert "only the other channels' priors moved" in md
    assert "a return at or below zero" in md and "over 1.01: it didn't fully settle" in md


def test_a_version_7_report_replays_without_prior_sensitivity():
    """A run recorded before D667 replays to the hash master 157f0aa7's renderer gave it."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v7.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="7"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    rep = out["report"]
    assert rep["report_version"] == "7" and "prior_sensitivity" not in rep["model_checks"]
    assert "sceptical prior" not in out["markdown"]
    assert output_hash(out) == fx["result_hash"]


def test_prior_sensitivity_reaches_the_report_through_trust_runs_output(folder):
    from caliper.trust.service import summary

    full = {**TRUST, "trust_report_version": "4", "fit_checks": FIT_CHECKS,
            "refit_stability": REFIT, "prior_sensitivity": PRIOR}  # fmt: skip
    st = pipeline.Settings(source=folder, workspace="w", token="t")
    fake = _fake([])

    def runner(args, tok):
        if args[:2] == ["trust", "run"]:
            return {"ok": True, "data": summary(full), "warnings": [], "errors": []}
        return fake(args, tok)

    b = pipeline.run(st, runner, log=lambda m: None).bundle(st, "2026-01-01")
    rep, _md = build(b)
    assert rep["model_checks"]["prior_sensitivity"]["channels"][1]["sensitive"] is True


def _twin_entry(lean_meta="under", lean_search="over", validated=True, **ds):
    dataset = {
        "start": "2025-01-01",
        "n_days": 365,
        "n_geos": 20,
        "channels": ["meta", "search"],
        "kpi_name": "revenue",
        "kpi_is_revenue": True,
        **ds,
    }
    from caliper.contracts.twin import TwinLeans

    med = {"over": 0.4, "under": -0.4, "none": 0.1}
    doc = TwinLeans.model_validate(
        {
            "salt": "brand/v1",
            "setup": "report",
            "sampler": "calibrated" if validated else "override",
            "dataset": dataset,
            "described": ["365 days of data from 2025-01-01, in 20 regions."],
            "fits": {"twins": 4, "fitted": 4, "converged": 2, "errors": 0},
            "channels": [
                {
                    "channel": "meta",
                    "type": "paid_social",
                    "type_source": "name",
                    "twins_scored": 4,
                    "median_signed_log_err": med[lean_meta],
                    "lean": lean_meta,
                },
                {
                    "channel": "search",
                    "type": "generic_search",
                    "type_source": "default",
                    "twins_scored": 4,
                    "median_signed_log_err": med[lean_search],
                    "lean": lean_search,
                },
            ],  # fmt: skip
            "validated": validated,
            "not_validated_because": [] if validated else ["a quick sampler"],
        }
    )
    return {"file": "twin/twin_leans.json", "leans": doc.model_dump(mode="json")}


def test_without_a_twin_the_report_has_none(folder):
    rep, md = build(_bundle(folder))
    assert rep["report_version"] == "13" and rep["twin"] is None
    assert "Look-alike" not in md


def test_the_twin_leans_are_shown_with_their_limits(folder):
    b = _bundle(folder)
    b["twin"] = _twin_entry(lean_meta="none", lean_search="over")
    rep, md = build(b)
    tw = rep["twin"]
    assert tw["shown"] and tw["matches_data"] and tw["validated"]
    assert {c["channel"]: c["lean"] for c in tw["channels"]} == {"meta": "none", "search": "over"}
    assert "## Look-alike brands (brand twin)" in md
    assert "tended to **over-rate** it" in md and "no clear lean" in md
    assert "generic search (a guess)" in md
    assert "41 of 55" in md and "15 of 22" in md and "not a size" in md  # D684 and its limits
    assert "365 days of data from 2025-01-01" in md
    # the ADVICE plan cuts search (x0.90) and raises meta: no move against a lean here
    assert tw["cautions"] == [] and "Caution:" not in md
    assert build(json.loads(json.dumps(b))) == build(b)
    assert build(_reverse_keys(b)) == build(b)


def test_a_budget_move_against_a_lean_gets_a_caution(folder):
    b = _bundle(folder)
    # meta is raised (x1.2) and over-rated on look-alikes; search cut (x0.9) and under-rated
    b["twin"] = _twin_entry(lean_meta="over", lean_search="under")
    rep, md = build(b)
    assert rep["twin"]["cautions"] == [
        {"channel": "meta", "move": "raise", "lean": "over"},
        {"channel": "search", "move": "cut", "lean": "under"},
    ]
    assert "Caution: this plan raises meta" in md and "Caution: this plan cuts search" in md
    budget = md.split("## Budget shift")[1].split("\n## ")[0]
    assert "Caution: this plan cuts search" in budget


def test_an_unconverged_report_has_no_cautions(folder):
    b = _bundle(folder)
    for s in b["steps"]:
        if s["step"] == "fit":
            s["data"]["diagnostics"]["converged"] = False
    b["twin"] = _twin_entry(lean_meta="over", lean_search="under")
    rep, md = build(b)
    assert rep["replan"]["withheld"] and rep["twin"]["shown"]
    assert rep["twin"]["cautions"] == [] and "Caution:" not in md


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"start": "2024-06-01"}, "starts on 2024-06-01"),
        ({"n_days": 300}, "300 days"),
        ({"n_geos": 5}, "5 regions"),
        ({"channels": ["meta", "tv"]}, "search, tv"),
        ({"kpi_name": "orders"}, "its KPI is orders"),
    ],
)
def test_a_twin_from_other_data_is_not_shown(folder, change, said):
    b = _bundle(folder)
    b["twin"] = _twin_entry(lean_meta="over", lean_search="under", **change)
    rep, md = build(b)
    tw = rep["twin"]
    assert not tw["shown"] and not tw["matches_data"] and said in "; ".join(tw["mismatch"])
    assert "built from different data" in md
    assert all(c["lean"] is None for c in tw["channels"]) and tw["cautions"] == []
    assert "Not shown" in md and "over-rate" not in md


def test_a_twin_not_built_as_tested_is_not_shown(folder):
    from caliper.cli.main import _twin_warnings

    b = _bundle(folder)
    b["twin"] = _twin_entry(lean_meta="over", lean_search="under", validated=False)
    rep, md = build(b)
    assert not rep["twin"]["shown"] and "weren't built the way" in md and "a quick sampler" in md
    assert [w.code for w in _twin_warnings(rep)] == ["W_TWIN_NOT_SHOWN"]
    b["twin"] = _twin_entry()
    assert _twin_warnings(build(b)[0]) == []


def test_cli_report_checks_the_twin_file_first(folder, tmp_path):
    def env(*extra):
        res = CliRunner().invoke(app, ["report", str(folder), "--token", "x", *extra, "--json"])
        return json.loads(res.stdout)

    assert env("--twin", str(tmp_path / "none.json"))["errors"][0]["code"] == "E_TWIN_MISSING"
    bad = tmp_path / "twin_leans.json"
    bad.write_text('{"salt": "x"}')
    assert env("--twin", str(bad))["errors"][0]["code"] == "E_TWIN_INVALID"


def test_a_version_8_report_replays_without_the_twin():
    """A run recorded before D685 replays to the hash master 45822b97's renderer gave it."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v8.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="8"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert out["report"]["report_version"] == "8" and "twin" not in out["report"]
    assert output_hash(out) == fx["result_hash"]


def test_a_report_on_a_given_spec_shows_no_leans(folder, tmp_path):
    spec = tmp_path / "s.json"
    spec.write_text("{}")
    st = pipeline.Settings(source=folder, workspace="w", token="t", spec_file=spec)
    b = pipeline.run(st, _fake([]), log=lambda m: None).bundle(st, "d")
    b["twin"] = _twin_entry(lean_meta="over", lean_search="under")
    rep, md = build(b)
    assert not rep["twin"]["shown"] and rep["twin"]["fit_differs"] and rep["twin"]["cautions"] == []
    assert "isn't the one the look-alikes were fitted with" in md and "over-rate" not in md


def test_a_channel_calibrated_on_a_test_shows_no_lean(folder):
    b = _bundle(folder)
    for x in b["steps"]:
        if x["step"] == "fit":
            x["data"]["calibration"] = {"scope": "window", "channels": [{"channel": "search"}]}
    b["twin"] = _twin_entry(lean_meta="over", lean_search="under")
    rep, md = build(b)
    by = {c["channel"]: c for c in rep["twin"]["channels"]}
    assert rep["twin"]["shown"] and by["meta"]["lean"] == "over"
    assert by["search"]["lean"] is None and by["search"]["no_lean_because"] == "calibrated"
    assert rep["twin"]["cautions"] == [{"channel": "meta", "move": "raise", "lean": "over"}]
    assert "calibrated on your test" in md


def test_a_failed_report_says_the_twin_couldnt_be_checked(folder):
    from caliper.cli.main import _twin_warnings

    st = pipeline.Settings(source=folder, workspace="w", token="t", trust=False)
    got = pipeline.run(st, _fake([], fail=("data", "load")), log=lambda m: None)
    b = got.bundle(st, "d")
    b["twin"] = _twin_entry()
    rep, md = build(b)
    assert not rep["twin"]["shown"] and not rep["twin"]["checked"]
    assert "couldn't be checked" in md and "different data" not in md
    assert "couldn't be checked" in _twin_warnings(rep)[0].message


def test_a_lean_on_too_few_twins_is_said_so(folder):
    b = _bundle(folder)
    b["twin"] = _twin_entry()
    ch = b["twin"]["leans"]["channels"][0]
    ch.update(twins_scored=2, median_signed_log_err=-0.9, lean="none")
    rep, md = build(b)
    assert rep["twin"]["channels"][0]["no_lean_because"] == "too_few_scored"
    assert "too few look-alikes scored it" in md


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["channels"][0].update(lean="none"),  # median -0.4 leans under
        lambda d: d.update(lean_threshold=0.05),
        lambda d: d.update(validated=True, sampler="override"),
        lambda d: d["fits"].update(fitted=2),  # validated, but 2 of 4 fitted
        lambda d: d.update(validated=False),  # built as tested, yet says it wasn't
    ],
)
def test_a_twin_file_that_claims_more_than_its_numbers_is_refused(edit):
    from caliper.contracts.twin import TwinLeans

    d = _twin_entry(lean_meta="under")["leans"]
    TwinLeans.model_validate(d)
    edit(d)
    with pytest.raises(ValueError):
        TwinLeans.model_validate(d)


def test_a_report_with_a_twin_replays(folder):
    """A version-9 run with a twin: the replay runner renders it to the recorded hash."""
    from caliper.analyses import VERSIONS, _brand_report_output, output_hash
    from caliper.brand_report.render import chart_files
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    b = _bundle(folder)
    b["twin"] = _twin_entry(lean_meta="over", lean_search="under")
    rep, md = build(b)
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version=VERSIONS["brand_report"]),
        Actor(kind="system", id="cli"),
        params={"bundle": _reverse_keys(json.loads(json.dumps(b)))},
    )
    out = _brand_report_output(m)
    assert out["report"]["twin"]["cautions"] and VERSIONS["brand_report"] == "13"
    assert output_hash(out) == output_hash(
        {"report": rep, "markdown": md, "charts": chart_files(rep)}
    )


def test_a_version_9_report_replays_without_the_recalibrated_checks():
    """A run recorded before D687 (its trust report version 4, with a prior warning)
    replays to the hash master 18c50631's renderer gave it."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v9.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="9"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert out["report"]["report_version"] == "9"
    assert "Warning `W_PRIOR_SENSITIVE`" in out["markdown"]
    assert output_hash(out) == fx["result_hash"]


RECAL_FIT = {
    **FIT_CHECKS,
    "in_sample": {
        **FIT_CHECKS["in_sample"],
        "regional": {
            "regions": 6,
            "weeks": 52,
            "shared": 3.4,
            "limit": 2.0,
            "fires": True,
            "weeks_most_missed": ["2025-03-03", "2025-06-02", "2025-09-01"],
        },
    },  # fmt: skip
    "held_out": {
        **FIT_CHECKS["held_out"],
        "comparison": {"origins": 2, "weeks": 26, "ratio": 1.3, "ratio_low": 0.92, "fires": False},
    },  # fmt: skip
    "adopted": {
        "in_sample": True,
        "held_out": True,
        "refit_recent": True,
        "prior_validity": True,
    },  # fmt: skip
    "warnings": [{"code": "W_FIT_IN_SAMPLE_MISSES", "message": "regions missed.", "hint": "Look."}],
}


def test_the_report_shows_the_recalibrated_checks(folder):
    """D687: version 10 shows the regions' shared misses, the held-out bootstrap, each
    channel's recent spend and the prior check as notes (trust report version 5)."""
    b = _bundle(folder)
    td = _step_data(b, "trust")
    td["fit_checks"] = RECAL_FIT
    rsp = {"share_min": 0.5, "shares": {"meta": 0.1, "google": 0.62}, "adopted": True,
           "flagged": ["google"]}  # fmt: skip
    td["refit_stability"] = {**REFIT, "channels": [{**REFIT["channels"][0]},
                             {**REFIT["channels"][1], "unstable": False}],
                             "recent_spend": rsp}  # fmt: skip
    note = {"code": "N_PRIOR_MOSTLY_ASSUMPTION", "channel": "google",
            "message": "google: mostly assumption.", "hint": "Test it."}  # fmt: skip
    td["prior_sensitivity"] = {**PRIOR, "warnings": [], "notes": [note]}
    rep, md = build(b)
    assert rep["report_version"] == "13"
    mc = rep["model_checks"]
    assert mc["adopted"]["in_sample"] and mc["in_sample"]["regional"]["shared"] == 3.4
    assert mc["refit_stability"]["recent_spend"] == rsp
    assert mc["prior_sensitivity"]["notes"] == [note]
    assert "vary 3.40x as much as the regions' own misses" in md
    assert "The warning is at 2." in md and "0.92x at the low end of an 80% range" in md
    assert "Warning `W_FIT_IN_SAMPLE_MISSES`: regions missed. Look." in md
    assert "| Share of spend in those weeks |" in md
    assert "| google | 1.50 | 0.60 | 2.50x down | 1.8 | 62.0% | yes |" in md
    assert "| meta | 2.00 | 2.20 | 1.10x up | 0.3 | 10.0% | no |" in md
    assert "at least 50% of its spend fell in those 8 weeks" in md
    assert "Note `N_PRIOR_MOSTLY_ASSUMPTION`: google: mostly assumption. Test it." in md
    assert "Warning `W_PRIOR_SENSITIVE`" not in md and "gets a note below" in md
    # lines not adopted: their numbers shown for reference, the old warnings named
    td["fit_checks"] = {**RECAL_FIT, "adopted": dict.fromkeys(RECAL_FIT["adopted"], False)}
    _rep, md2 = build(b)
    assert "the warning on this fit is still R-squared under 0.5" in md2
    assert "the warning is still the plain ratio at 1 or more" in md2
    td["fit_checks"] = RECAL_FIT
    # a refit that was refused still shows the recent-spend warning
    td["refit_stability"] = {"dropped_weeks": 8, "status": "refused", "reason": "no",
                             "channels": [], "recent_spend": rsp,
                             "warnings": [{"code": "W_REFIT_UNSTABLE", "message": "google recent.",
                                           "hint": "Wait."}]}  # fmt: skip
    _rep, md = build(b)
    assert "the refit was refused: no" in md and "Warning `W_REFIT_UNSTABLE`: google recent." in md


def test_a_version_10_report_replays_without_the_predictions():
    """A run recorded before D693 replays to the hash master 3fc2dc2d's renderer gave it."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v10.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="10"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert out["report"]["report_version"] == "10" and "predictions" not in out["report"]
    assert output_hash(out) == fx["result_hash"]


def test_cli_report_keeps_every_set_of_predictions(tmp_path):
    """predictions.json is the latest set; each set is also kept under predictions/, and a
    report that made none doesn't leave an older one looking current."""
    from caliper.cli.main import _write_predictions

    d = {k: v for k, v in FORECAST.items() if k not in ("run_id", "file")}
    step = {"ok": True, "data": FORECAST}
    assert _write_predictions(tmp_path, step, {"predictions": {"ok": True}}) == (
        tmp_path / "predictions.json"
    )
    kept = tmp_path / "predictions" / "2026-01-01-analysis_fc.json"
    assert json.loads((tmp_path / "predictions.json").read_text()) == d
    assert json.loads(kept.read_text()) == d
    assert _write_predictions(tmp_path, None, {"predictions": None}) is None
    assert not (tmp_path / "predictions.json").exists() and kept.exists()


def test_a_version_11_report_replays_without_the_checks():
    """A run recorded before D696 replays to the hash master's renderer gave it."""
    from caliper.analyses import _brand_report_output, output_hash
    from caliper.contracts import Actor, EngineInfo, RunKind
    from caliper.manifest import build_manifest

    fx = json.loads((Path(__file__).parent / "fixtures" / "brand_report_v11.json").read_text())
    m = build_manifest(
        RunKind.REPORT,
        EngineInfo(name="brand_report", version="11"),
        Actor(kind="system", id="cli"),
        params={"bundle": fx["bundle"]},
    )
    out = _brand_report_output(m)
    assert out["report"]["report_version"] == "11" and "forecast_checks" not in out["report"]
    assert output_hash(out) == fx["result_hash"]


def test_pipeline_checks_the_folders_earlier_predictions_first(folder, tmp_path):
    """D696: with predictions in --out, `caliper check --as-run` runs on this data right
    after validation (before this report's own forecast is written); none without them or
    with --no-check; a failed check doesn't stop the report."""
    out = tmp_path / "out"
    out.mkdir()

    def steps(**kw):
        calls, toks = [], []
        got = pipeline.run(
            pipeline.Settings(source=folder, workspace="w", token="t", out=out, **kw),
            _fake(calls, tokens=toks),
            log=lambda m: None,
        )
        return got, calls, toks

    got, calls, _ = steps()
    assert "check" not in [s["step"] for s in got.steps]  # nothing to check yet
    (out / "predictions").mkdir()
    (out / "predictions" / "notes.json").write_text("{}")  # JSON, but not predictions
    got, calls, _ = steps()
    assert "check" not in [s["step"] for s in got.steps]
    d = {k: v for k, v in FORECAST.items() if k not in ("run_id", "file")}
    (out / "predictions" / "2025-06-01-analysis_fc0.json").write_text(json.dumps(d))
    got, calls, toks = steps()
    assert [s["step"] for s in got.steps][:2] == ["validate", "check"]
    assert calls[1] == ["check", str(out), str(folder), "--as-run", "-w", "w"]
    assert ("check", "t") in toks
    b = got.bundle(pipeline.Settings(source=folder, workspace="w", token="t"), "2026-02-11")
    chk = next(s for s in b["steps"] if s["step"] == "check")["data"]
    assert set(chk) == {"ledger", "prediction_sets", "checked", "counted", "summary"}
    assert "actual" not in (chk["checked"][0]["spend"] or {})  # slimmed
    got, _, _ = steps(check=False)
    assert "check" not in [s["step"] for s in got.steps]
    calls = []
    got = pipeline.run(
        pipeline.Settings(source=folder, workspace="w", token="t", out=out),
        _fake(calls, fail=("check",)),
        log=lambda m: None,
    )
    assert got.failed is None and got.get("check")["ok"] is False
    assert any(w["code"] == "W_CHECK_FAILED" for w in pipeline.step_warnings(got))
    # the check's own copy of the data's warnings isn't listed twice
    got, _, _ = steps()
    codes = [w["code"] for w in pipeline.step_warnings(got)]
    assert "W_CHECK_PENDING" in codes and "W_CHECK_DATA" not in codes


def test_report_shows_the_earlier_forecasts_checked(folder, tmp_path):
    """D696: report version 12 shows each checked forecast, which one counts, the ledger's
    sentence; pending ones wait; not-covered ones are left out; a failed check is said."""
    out = tmp_path / "out"
    (out / "predictions").mkdir(parents=True)
    d = {k: v for k, v in FORECAST.items() if k not in ("run_id", "file")}
    (out / "predictions.json").write_text(json.dumps(d))
    st = pipeline.Settings(source=folder, workspace="w", token="t", out=out)
    got = pipeline.run(st, _fake([]), log=lambda m: None)
    b = got.bundle(st, "2026-02-11")
    rep, md = build(b)
    assert rep["report_version"] == "13"
    fc = rep["forecast_checks"]
    assert fc["ok"] and fc["prediction_sets"] == 1
    assert [(e["plan"], e["counted"]) for e in fc["checked"]] == [
        ("today", False),
        ("as_run", True),
        ("today", False),
    ]
    assert [w["code"] for w in fc["warnings"]] == ["W_CHECK_PENDING"]
    assert "## Earlier forecasts, checked against this data" in md
    i, j = md.index("Earlier forecasts, checked"), md.index("What Caliper predicts")
    assert i < j
    sec = md[i:j]
    assert "the spend that ran" in sec and "never the later revenue" in sec
    assert "no (the forecast under the spend that ran decides this set)" in sec
    assert "| yes |" in sec and "2025-06-01 (re-made 2026-02-11)" in sec
    assert "data ends 2026-02-10" in sec and "waiting" in sec and "not yet" in sec
    assert "1 forecast of the spend that ran checked" in sec and "made after the fact" in sec
    assert "1 forecast(s) cover weeks that began before this data starts" in sec
    # no as-run re-forecast: say why each doesn't count, and don't claim one was made
    chk = next(x for x in b["steps"] if x["step"] == "check")
    saved = json.loads(json.dumps(chk))
    chk["data"]["checked"] = [e for e in chk["data"]["checked"] if e["plan"] != "as_run"]
    chk["data"]["checked"][0]["spend"]["unassumed"] = ["tiktok"]
    chk["data"]["counted"] = []
    _r, md2 = build(b)
    assert "no (spend -25%, mix 0.00 off; tiktok spent but not in the forecast)" in md2
    assert "forecast the same weeks again" not in md2 and "made after the fact" not in md2
    # nothing covered yet
    chk["data"]["checked"] = [e for e in chk["data"]["checked"] if e["status"] == "pending"]
    chk["data"]["checked"][0]["status"] = "not_covered"
    _r, md3 = build(b)
    assert "None of their windows is covered by this data yet." in md3 and "| Issued |" not in md3
    chk.clear()
    chk.update(saved)
    old, old_md = build(b, with_checks=False)
    assert old["report_version"] == "11" and "forecast_checks" not in old
    assert "Earlier forecasts" not in old_md
    # an unconverged fit doesn't withhold the earlier fits' checks
    for x in b["steps"]:
        if x["step"] == "fit":
            x["data"]["diagnostics"]["converged"] = False
    rep, md = build(b)
    assert rep["forecast_checks"]["ok"] and "Earlier forecasts, checked" in md
    for x in b["steps"]:
        if x["step"] == "check":
            x.update(ok=False, data=None, errors=[{"code": "E_CHECK_X", "message": "boom"}])
    rep, md = build(b)
    assert rep["forecast_checks"]["ok"] is False and "E_CHECK_X: boom" in md
    # no check step (none to check, or --no-check): no section
    b["steps"] = [x for x in b["steps"] if x["step"] != "check"]
    rep, md = build(b)
    assert rep["forecast_checks"] is None and "Earlier forecasts" not in md


def test_a_report_never_loses_an_earlier_predictions_file(tmp_path):
    """D696: a predictions.json with no dated copy (from `caliper forecast --out`) is kept
    under predictions/ before a new report replaces it."""
    from caliper.cli.main import _write_predictions

    old = {k: v for k, v in FORECAST.items() if k not in ("run_id", "file")}
    old = {**old, "forecast_run_id": "analysis_old", "issued_on": "2025-06-01"}
    (tmp_path / "predictions.json").write_text(json.dumps(old))
    _write_predictions(tmp_path, {"ok": True, "data": FORECAST}, {"predictions": {"ok": True}})
    kept = tmp_path / "predictions" / "2025-06-01-analysis_old.json"
    assert json.loads(kept.read_text())["forecast_run_id"] == "analysis_old"
    assert json.loads((tmp_path / "predictions.json").read_text())["forecast_run_id"] == (
        "analysis_fc"
    )

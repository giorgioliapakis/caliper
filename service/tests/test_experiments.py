"""Geo tests as a product (package 6, D400-D407): `caliper design` -> launch proposal ->
apply (the change list, no platform writes) -> `caliper experiments end` (the reversal)
-> `caliper readout` -> `caliper fit --calibrate --readout`, each recorded run replaying
to the same result, and the MCP tools and API routes that read them."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import date, timedelta

import pytest
from typer.testing import CliRunner

pytestmark = pytest.mark.db

runner = CliRunner()
N_DAYS = 150


def _cli(*args: str, env: dict | None = None) -> tuple[int, dict]:
    from caliper.cli.main import app

    res = runner.invoke(app, [*args, "--json"], env={"CALIPER_TOKEN": "", **(env or {})})
    try:
        return res.exit_code, json.loads(res.stdout)
    except json.JSONDecodeError:
        raise AssertionError(f"no envelope: {res.stdout!r} {res.exception!r}") from None


@pytest.fixture(scope="module")
def demo(tmp_path_factory):  # noqa: ANN001, ANN201
    pytest.importorskip("_caliper_engine")
    from caliper_sim.serve import main as sim

    out = tmp_path_factory.mktemp("exp") / "us_dtc"
    assert sim(["export", "--world", "us_dtc", "--n-days", str(N_DAYS), "--out", str(out)]) == 0
    return out


@pytest.fixture
def ws(db_engine, demo, tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    """A workspace with the demo loaded, a 10% holdout cap, an approver and an agent."""
    from service_testkit import agent_token

    from caliper.auth import issue
    from caliper.config import SafetyCaps
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace, grant

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    wid = f"ws_exp_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, wid, "Experiments", SafetyCaps(max_holdout_revenue_pct=10))
        grant(s, wid, "boss@example.com", "approver")
        boss = issue(s, Actor(kind="user", id="boss@example.com"), "test", workspace_id=wid)
    code, env = _cli("data", "load", "-w", wid, str(demo))
    assert code == 0 and env["ok"], env["errors"]
    return {
        "id": wid,
        "demo": demo,
        "snapshot": env["data"]["snapshot_id"],
        "agent": agent_token(wid),
        "boss": boss,
    }


def _last_day(ws) -> date:  # noqa: ANN001
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope

    with session_scope() as s:
        return load_snapshot(s, ws["snapshot"]).dates[-1]


def _design(ws, start: date, days: int = 14, *extra: str) -> dict:  # noqa: ANN001
    code, env = _cli(
        "design",
        "-w",
        ws["id"],
        "--channel",
        "meta",
        "--start",
        start.isoformat(),
        "--end",
        (start + timedelta(days=days - 1)).isoformat(),
        "--candidates",
        "5000",
        *extra,
    )
    assert code == 0 and env["ok"], env["errors"]
    return env


def test_design_records_its_inputs_and_replays(ws) -> None:  # noqa: ANN001
    from sqlalchemy import select

    from caliper.contracts.proposal import DesignInputs
    from caliper.db import session_scope
    from caliper.db.models import Experiment, ExperimentGeo, Run, RunOutput

    start = _last_day(ws) + timedelta(days=3)
    dry = _design(ws, start, 14, "--dry-run")
    assert dry["data"]["run_id"] is None and "launch_proposal" not in dry["data"]
    with session_scope() as s:
        assert s.get(Experiment, dry["data"]["experiment_id"]) is None  # nothing recorded

    env = _design(ws, start)
    d, rid = env["data"], env["data"]["run_id"]
    # the test is the same as the dry run's: a design is a pure function of its inputs
    assert d["treatment_geos"] == dry["data"]["treatment_geos"]
    assert d["treatment_geos"] and set(d["treatment_geos"]).isdisjoint(d["control_geos"])
    assert 0 < d["mde_pct"] < 1 and d["revenue_at_risk_pct"] > 0
    # no fit in the workspace: risk at the assumed ROI, power unknown, both said plainly
    assert {"W_DESIGN_RISK_ASSUMED", "W_DESIGN_POWER_UNKNOWN"} <= {
        w["code"] for w in env["warnings"]
    }
    cl = d["change_list"]
    assert cl["purpose"] == "launch" and cl["changes"][0]["action"] == "exclude_geos"
    assert cl["changes"][0]["geos"] == d["treatment_geos"]
    assert cl["changes"][0]["campaigns"] is None  # every campaign, automated types included
    with session_scope() as s:
        run = s.get(Run, rid)
        params = run.manifest["params"]
        inputs = DesignInputs(
            channel="meta",
            treatment_geos=d["treatment_geos"],
            start_date=start,
            end_date=start + timedelta(days=13),
            treatment_type="geo_holdout",
        )
        # what the holdout cap trusts (D101): the design run's own inputs hash
        assert params["design_inputs_hash"] == inputs.inputs_hash() == d["design_inputs_hash"]
        assert params["design_inputs"]["treatment_geos"] == d["treatment_geos"]
        risk = s.scalar(
            select(RunOutput).where(
                RunOutput.run_id == rid, RunOutput.metric == "revenue_at_risk_pct"
            )
        )
        assert risk.estimate == pytest.approx(d["revenue_at_risk_pct"])
        exp = s.get(Experiment, d["experiment_id"])
        assert exp.status == "designed" and exp.design_run_id == rid
        arms = {
            g.arm
            for g in s.scalars(select(ExperimentGeo).where(ExperimentGeo.experiment_id == exp.id))
        }
        assert arms >= {"treatment", "control"}
    code, rep = _cli("replay", rid)
    assert code == 0 and rep["data"]["match"], rep


def test_design_reads_the_latest_fit(ws) -> None:  # noqa: ANN001
    from fit_kit import record_fit

    from caliper.db import session_scope

    with session_scope() as s:
        fit = record_fit(s, ws["id"])  # meta ROI 1.5 (1.1 to 2.0)
    env = _design(ws, _last_day(ws) + timedelta(days=1))
    risk = env["data"]["risk"]
    # a holdout's risk is read at the interval's upper bound: the most revenue it could cost
    assert risk["roi_source"] == fit and risk["roi_bound"] == pytest.approx(2.0)
    assert env["data"]["power"] is not None and env["data"]["expected_effect"] > 0


def test_design_says_what_is_wrong(ws) -> None:  # noqa: ANN001
    last = _last_day(ws)
    code, env = _cli(
        "design", "-w", ws["id"], "--channel", "radio", "--start", str(last), "--end",
        str(last + timedelta(days=13)),
    )  # fmt: skip
    assert code != 0 and env["errors"][0]["code"] == "E_DESIGN_CHANNEL"
    code, env = _cli(
        "design", "-w", ws["id"], "--channel", "meta", "--start", str(last), "--end",
        str(last + timedelta(days=99)),
    )  # fmt: skip
    assert env["errors"][0]["code"] == "E_DESIGN_HISTORY"
    code, env = _cli(
        "design", "-w", ws["id"], "--channel", "meta", "--start", str(last), "--end",
        str(last + timedelta(days=13)), "--treatment", "geo_scale_up", "--scale", "0.5",
    )  # fmt: skip
    assert env["errors"][0]["code"] == "E_DESIGN_OPTION"


def _launch(ws, env: dict) -> str:  # noqa: ANN001
    """Agent proposes the design's launch; a person approves and applies it."""
    from caliper.auth import resolve
    from caliper.contracts import Actor
    from caliper.contracts.proposal import ProposalIn
    from caliper.db import session_scope
    from caliper.decisions import apply, approve, create

    boss = Actor(kind="user", id="boss@example.com")
    with session_scope() as s:
        p = create(
            s,
            ws["id"],
            resolve(s, ws["agent"]),
            ProposalIn.model_validate(env["data"]["launch_proposal"]),
        )
        approve(s, p.id, boss)
        dry = apply(s, p.id, boss, dry_run=True)
        assert dry["platform_writes"] == 0
        rec = apply(s, p.id, boss)
    assert rec["change_list"] == env["data"]["change_list"]
    assert rec["platform_writes"] == 0  # Caliper writes nothing to ad accounts
    return p.id


def test_launch_end_readout_and_calibrate(ws, monkeypatch, tmp_path) -> None:  # noqa: ANN001
    """The lifecycle on data that already covers the test (a past test, read out)."""
    from caliper.db import session_scope
    from caliper.db.models import Calibration, Experiment

    last = _last_day(ws)
    start = last - timedelta(days=13 + 14 - 1 + 7)  # a 2-week test with its post-period inside
    env = _design(ws, start, 14, "--post-days", "14")
    eid = env["data"]["experiment_id"]
    _launch(ws, env)
    code, show = _cli("experiments", "show", eid, "-w", ws["id"])
    assert show["data"]["status"] == "launched" and show["data"]["approved_by"]

    # ending before the last day is refused (stopping early is a stop_test proposal)
    monkeypatch.setenv("CALIPER_TODAY", (start + timedelta(days=3)).isoformat())
    code, early = _cli("experiments", "end", eid, "-w", ws["id"])
    assert early["errors"][0]["code"] == "E_TEST_RUNNING"
    monkeypatch.setenv("CALIPER_TODAY", (start + timedelta(days=14)).isoformat())
    code, end = _cli("experiments", "end", eid, "-w", ws["id"])
    assert code == 0 and end["ok"], end["errors"]
    rev = end["data"]["change_list"]
    assert rev["purpose"] == "reversal" and rev["changes"][0]["action"] == "remove_geo_exclusions"
    assert rev["changes"][0]["effective_from"] == (start + timedelta(days=14)).isoformat()
    assert end["data"]["readout_due"] == (start + timedelta(days=27)).isoformat()
    monkeypatch.delenv("CALIPER_TODAY")

    code, ro = _cli("readout", eid, "-w", ws["id"])
    assert code == 0 and ro["ok"], ro["errors"]
    r = ro["data"]
    assert r["primary_method"] == "ratio"  # the first of the lab's order with an interval
    assert {m["method"] for m in r["methods"]} == {"ratio", "tbr", "classic_tbr", "trimmed_match"}
    assert r["analysis_end"] == (start + timedelta(days=27)).isoformat()  # with the post-period
    # nothing was actually held out in the data: the interval covers zero
    lo, hi = r["lift_ci"]
    assert lo < 0 < hi
    row = r["calibration_row"]
    assert row["unit"] == "roi" and row["kind"] == "geo_holdout" and row["channel_id"] == "meta"
    code, rep = _cli("replay", r["run_id"])
    assert rep["data"]["match"], rep
    with session_scope() as s:
        assert s.get(Experiment, eid).status == "read_out"

    # the readout as the channel's ROI prior: a small local fit (no Modal)
    spec = {
        "kpi": "revenue",
        "time_grain": "week",
        "channels": [
            {"name": c, "spend_column": c} for c in ("google_search", "meta", "pinterest", "tiktok")
        ],
        "controls": [],
        "seasonality": "knots",
        "knots": 6,
        "sampler": {"chains": 1, "warmup": 100, "draws": 100, "seed": 1},
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    code, fit = _cli(
        "fit", "--spec", str(path), "--calibrate", "--readout", r["run_id"], "-w", ws["id"],
        env={"CALIPER_TOKEN": ws["boss"]},
    )  # fmt: skip
    assert code == 0 and fit["ok"], fit["errors"]
    used = {c["channel"]: c for c in fit["data"]["calibration"]["channels"]}
    assert "meta" in used
    assert eid in json.dumps(used["meta"])
    with session_scope() as s:
        cal = s.query(Calibration).filter_by(source_experiment_id=eid).one()
        assert cal.channel == "meta" and cal.metric == "roi" and cal.sd > 0
        assert cal.estimate == pytest.approx(row["estimate"])
        assert cal.notes == f"used by fit {fit['data']['run_id']}"
        assert s.get(Experiment, eid).status == "calibrated"
    code, show = _cli("experiments", "show", eid, "-w", ws["id"])
    assert show["data"]["calibrated_by"] == fit["data"]["run_id"]
    # the default dates the test to its own days, which the interval studies didn't cover
    assert fit["data"]["calibration"]["scope"] == "test"
    assert "W_CALIBRATION_TEST_SCOPE" in {w["code"] for w in fit["warnings"]}
    assert any("--calibrate-scope window" in n for n in ro["next_steps"])

    # D640: the same readout taken as the fitted window's ROI, the validated reading (D639)
    code, bad = _cli("fit", "--spec", str(path), "--calibrate-scope", "window", "-w", ws["id"],
                     env={"CALIPER_TOKEN": ws["boss"]})  # fmt: skip
    assert code == 1 and bad["errors"][0]["code"] == "E_BAD_OPTION"
    code, wfit = _cli(
        "fit", "--spec", str(path), "--calibrate", "--calibrate-scope", "window",
        "--readout", r["run_id"], "-w", ws["id"], env={"CALIPER_TOKEN": ws["boss"]},
    )  # fmt: skip
    assert code == 0 and wfit["ok"], wfit["errors"]
    wcal = wfit["data"]["calibration"]
    assert wcal["scope"] == "window" and any("D640" in n for n in wcal["notes"])
    assert not {"W_CALIBRATION_TEST_SCOPE", "W_CALIBRATION_NOT_VALIDATED"} & {
        w["code"] for w in wfit["warnings"]
    }
    from caliper import interval_calibration as ic
    from caliper.db.models import Run

    with session_scope() as s:
        m = s.get(Run, wfit["data"]["run_id"]).manifest
    days = ic.window_days(m["spec"], m["params"], None)
    assert ic.tested_channels(m["spec"], days) == ["meta"]
    code, show = _cli("experiments", "show", eid, "-w", ws["id"])
    assert show["data"]["calibrated_by"] == wfit["data"]["run_id"]
    fit = wfit

    # read again: the model was calibrated on the old readout, so the test isn't any more
    code, again = _cli("readout", eid, "-w", ws["id"])
    assert code == 0 and again["data"]["run_id"] != r["run_id"]
    code, show = _cli("experiments", "show", eid, "-w", ws["id"])
    assert show["data"]["status"] == "read_out" and show["data"]["calibrated_by"] is None
    with session_scope() as s:
        cals = s.query(Calibration).filter_by(source_experiment_id=eid).all()
        assert len(cals) == 2 and not any(c.active for c in cals)  # both fits' calibrations

    # a scale-up's risk reads this fit's response curve for the extra spend, never the
    # average ROI (past saturation the extra spend returns far less)
    up = _design(ws, last + timedelta(days=1), 14, "--dry-run", "--treatment", "geo_scale_up",
                 "--scale", "3")["data"]  # fmt: skip
    risk = up["risk"]
    assert risk["roi_source"] == f"{fit['data']['run_id']} (response curve)", up["flags"]
    with session_scope() as s:
        from caliper.experiments.store import latest_roi

        avg = latest_roi(s, ws["id"], "meta")
    assert risk["roi_bound"] < avg["ci_low"]
    small = _design(ws, last + timedelta(days=1), 14, "--dry-run", "--treatment",
                    "geo_scale_up", "--scale", "1.1")["data"]["risk"]  # fmt: skip
    assert small["roi_bound"] > risk["roi_bound"]  # the first extra dollars return more


def test_launch_needs_the_experiments_own_design(ws) -> None:  # noqa: ANN001
    from caliper.auth import resolve
    from caliper.contracts import Actor
    from caliper.contracts.proposal import ProposalIn
    from caliper.db import session_scope
    from caliper.decisions import DecisionError, apply, approve, create

    last = _last_day(ws)
    a = _design(ws, last + timedelta(days=2))
    body = json.loads(json.dumps(a["data"]["launch_proposal"]))
    body["payload"]["experiment_id"] = "exp_someone_else"
    boss = Actor(kind="user", id="boss@example.com")
    with session_scope() as s:
        p = create(s, ws["id"], resolve(s, ws["agent"]), ProposalIn.model_validate(body))
        approve(s, p.id, boss)
        with pytest.raises(DecisionError) as exc:
            apply(s, p.id, boss)
    assert exc.value.problems[0].code == "E_EXPERIMENT_NOT_FOUND"


def test_readout_waits_for_the_end_and_the_data(ws, monkeypatch) -> None:  # noqa: ANN001
    env = _design(ws, _last_day(ws) + timedelta(days=1))
    eid = env["data"]["experiment_id"]
    # a test is read out once it has run and its reversal is issued, never before launch
    code, ro = _cli("readout", eid, "-w", ws["id"])
    assert code != 0 and ro["errors"][0]["code"] == "E_EXPERIMENT_STATE"
    _launch(ws, env)
    code, ro = _cli("readout", eid, "-w", ws["id"])
    assert ro["errors"][0]["code"] == "E_EXPERIMENT_STATE"  # still running: end it first
    monkeypatch.setenv("CALIPER_TODAY", (_last_day(ws) + timedelta(days=15)).isoformat())
    code, end = _cli("experiments", "end", eid, "-w", ws["id"])
    assert end["ok"], end["errors"]
    # ended, but the loaded data stops before the test does
    code, ro = _cli("readout", eid, "-w", ws["id"])
    assert code != 0 and ro["errors"][0]["code"] == "E_READOUT_TOO_EARLY"


def test_a_given_roi_bound_only_raises_the_risk(ws) -> None:  # noqa: ANN001
    start = _last_day(ws) + timedelta(days=1)
    base = _design(ws, start, 14, "--dry-run")["data"]
    low = _design(ws, start, 14, "--dry-run", "--roi-bound", "0")
    # the holdout cap trusts this figure: a caller can't talk it down to nothing
    assert low["data"]["revenue_at_risk_pct"] == pytest.approx(base["revenue_at_risk_pct"])
    assert any("only raise" in w["message"] for w in low["warnings"])
    high = _design(ws, start, 14, "--dry-run", "--roi-bound", "6")["data"]
    assert high["revenue_at_risk_pct"] == pytest.approx(2 * base["revenue_at_risk_pct"])
    assert high["risk"]["roi_source"] == "given"


def _decide(ws, body: dict):  # noqa: ANN001, ANN202
    """Agent proposes, a person approves and applies; the apply's DecisionError, if any."""
    from caliper.auth import resolve
    from caliper.contracts import Actor
    from caliper.contracts.proposal import ProposalIn
    from caliper.db import session_scope
    from caliper.decisions import DecisionError, apply, approve, create

    boss = Actor(kind="user", id="boss@example.com")
    with session_scope() as s:
        p = create(s, ws["id"], resolve(s, ws["agent"]), ProposalIn.model_validate(body))
        approve(s, p.id, boss)
        try:
            return apply(s, p.id, boss)
        except DecisionError as exc:
            return exc


def test_a_fix_only_restores_the_running_test(ws) -> None:  # noqa: ANN001
    last = _last_day(ws)
    env = _design(ws, last + timedelta(days=1))
    other = _design(ws, last + timedelta(days=40))
    eid = env["data"]["experiment_id"]
    _launch(ws, env)
    # another experiment's launch list, passed off as a fix of this one
    body = {
        "payload": {
            "type": "test_fix",
            "experiment_id": eid,
            "platform": "meta",
            "kind": "add_geo_exclusions",
            "finding_ids": ["f_made_up"],
            "change_list": other["data"]["change_list"],
        },
        "reason": "fix",
    }
    err = _decide(ws, body)
    assert err.problems[0].code == "E_FIX_INVALID"
    msg = err.problems[0].message
    assert "launch list" in msg and "aren't recorded" in msg


def test_a_stopped_test_reads_out_to_its_stop(ws, monkeypatch) -> None:  # noqa: ANN001
    last = _last_day(ws)
    start = last - timedelta(days=13 + 14 - 1 + 7)
    env = _design(ws, start, 14, "--post-days", "14")
    eid = env["data"]["experiment_id"]
    _launch(ws, env)
    monkeypatch.setenv("CALIPER_TODAY", (start + timedelta(days=6)).isoformat())
    out = _decide(
        ws, {"payload": {"type": "stop_test", "experiment_id": eid, "reason": "x"}, "reason": "x"}
    )
    assert out["readout_due"] == (start + timedelta(days=19)).isoformat()
    monkeypatch.delenv("CALIPER_TODAY")
    code, ro = _cli("readout", eid, "-w", ws["id"])
    assert code == 0 and ro["ok"], ro["errors"]
    r = ro["data"]
    # treated six days, then the post-period: the dates it calibrates with are the real ones
    assert r["analysis_end"] == (start + timedelta(days=19)).isoformat()
    assert r["calibration_row"]["end_date"] == (start + timedelta(days=5)).isoformat()
    assert any(w["message"].startswith("The test was stopped early") for w in ro["warnings"])
    code, rep = _cli("replay", r["run_id"])
    assert rep["data"]["match"], rep


def _mcp(name: str, args: dict) -> dict:
    from caliper.mcp import server

    return asyncio.run(server.call_tool(name, args)).structured_content


def test_mcp_and_api_read_tests(ws, monkeypatch) -> None:  # noqa: ANN001
    from service_testkit import member_client

    from caliper.db import session_scope
    from caliper.db.models import Experiment

    last = _last_day(ws)
    start, end = last + timedelta(days=1), last + timedelta(days=14)
    monkeypatch.setenv("CALIPER_TOKEN", ws["agent"])
    out = _mcp(
        "design_test",
        {"workspace": ws["id"], "channel": "meta", "start_date": str(start), "end_date": str(end)},
    )
    assert out["ok"], out
    assert out["data"]["recorded"] is False and out["data"]["change_list"]["purpose"] == "launch"
    with session_scope() as s:  # read-only: nothing recorded
        assert s.get(Experiment, out["data"]["experiment_id"]) is None
    monkeypatch.delenv("CALIPER_TOKEN")

    env = _design(ws, start)
    eid = env["data"]["experiment_id"]
    monkeypatch.setenv("CALIPER_TOKEN", ws["agent"])
    listed = _mcp("test_status", {"workspace": ws["id"]})
    assert [t["experiment_id"] for t in listed["data"]] == [eid]
    one = _mcp("test_status", {"workspace": ws["id"], "experiment_id": eid})
    assert one["data"]["status"] == "designed" and one["data"]["design"]["treatment_geos"]
    missing = _mcp("test_status", {"workspace": ws["id"], "experiment_id": "exp_nope"})
    assert missing["errors"][0]["code"] == "E_EXPERIMENT_NOT_FOUND"

    c = member_client(ws["id"], role="viewer")
    r = c.get(f"/api/workspaces/{ws['id']}/experiments")
    assert r.status_code == 200 and r.json()["data"][0]["experiment_id"] == eid
    r = c.get(f"/api/workspaces/{ws['id']}/experiments/{eid}")
    assert r.status_code == 200 and r.json()["data"]["design"]["change_list"]["changes"]
    r = c.get(f"/api/workspaces/{ws['id']}/experiments/exp_nope")
    assert r.status_code == 404


def _count_kpi_copy(demo, tmp_path):  # noqa: ANN001, ANN202
    """The demo with its KPI declared a count with no value per unit."""
    import shutil

    import yaml

    out = tmp_path / "counts"
    shutil.copytree(demo, out)
    m = yaml.safe_load((out / "dataset.yaml").read_text())
    m["kpi"] = {**m["kpi"], "is_revenue": False}
    m["kpi"].pop("revenue_per_kpi", None)
    (out / "dataset.yaml").write_text(yaml.safe_dump(m))
    return out


def test_an_unvalued_kpi_has_no_launchable_risk(ws, tmp_path) -> None:  # noqa: ANN001
    from caliper.auth import resolve
    from caliper.contracts.proposal import ProposalIn
    from caliper.db import session_scope
    from caliper.decisions import DecisionError, create

    code, env = _cli("data", "load", "-w", ws["id"], str(_count_kpi_copy(ws["demo"], tmp_path)))
    assert env["ok"], env["errors"]
    d = _design(ws, _last_day(ws) + timedelta(days=1))
    # spend is money, the KPI isn't: no revenue-at-risk figure for the cap to trust
    assert "W_DESIGN_RISK_UNVALUED" in {w["code"] for w in d["warnings"]}
    with session_scope() as s, pytest.raises(DecisionError) as exc:
        create(
            s,
            ws["id"],
            resolve(s, ws["agent"]),
            ProposalIn.model_validate(d["data"]["launch_proposal"]),
        )
    assert exc.value.problems[0].code == "E_NO_DESIGN_EVIDENCE"
    assert "revenue_per_kpi" in exc.value.problems[0].hint


def _ended_past_test(ws, monkeypatch, *extra: str) -> tuple[str, date]:  # noqa: ANN001
    last = _last_day(ws)
    start = last - timedelta(days=13 + 14 - 1 + 7)
    env = _design(ws, start, 14, "--post-days", "14", *extra)
    eid = env["data"]["experiment_id"]
    _launch(ws, env)
    monkeypatch.setenv("CALIPER_TODAY", (start + timedelta(days=14)).isoformat())
    code, end = _cli("experiments", "end", eid, "-w", ws["id"])
    assert end["ok"], end["errors"]
    monkeypatch.delenv("CALIPER_TODAY")
    return eid, start


def test_readout_refuses_another_kpi(ws, monkeypatch, tmp_path) -> None:  # noqa: ANN001
    eid, _ = _ended_past_test(ws, monkeypatch)
    code, env = _cli("data", "load", "-w", ws["id"], str(_count_kpi_copy(ws["demo"], tmp_path)))
    code, ro = _cli("readout", eid, "-w", ws["id"], "--snapshot", env["data"]["snapshot_id"])
    assert code != 0 and ro["errors"][0]["code"] == "E_READOUT_KPI_MISMATCH"


def test_scale_readouts_dont_calibrate(ws, monkeypatch) -> None:  # noqa: ANN001
    from caliper.db import session_scope
    from caliper.experiments.design import DesignError
    from caliper.experiments.store import readout_rows

    eid, _ = _ended_past_test(ws, monkeypatch, "--treatment", "geo_scale_down")
    code, ro = _cli("readout", eid, "-w", ws["id"])
    assert code == 0 and ro["ok"], ro["errors"]
    assert ro["data"]["calibration_row"] is None
    assert any(w["message"].startswith("A scale test's ROI") for w in ro["warnings"])
    with session_scope() as s, pytest.raises(DesignError) as exc:
        readout_rows(s, ws["id"], [ro["data"]["run_id"]])
    assert exc.value.code == "E_READOUT_NOT_CALIBRATING"


def _fix_body(eid: str, cl: dict, kind: str = "stop_holdout_delivery") -> dict:
    return {
        "payload": {
            "type": "test_fix",
            "experiment_id": eid,
            "platform": "meta",
            "kind": kind,
            "finding_ids": ["leak:meta"],
            "change_list": cl,
        },
        "reason": "fix",
    }


def _with_finding(eid: str) -> None:
    from caliper.db import session_scope
    from caliper.db.models import Experiment
    from caliper.experiments.store import update_design

    with session_scope() as s:
        update_design(s.get(Experiment, eid), findings=[{"finding_id": "leak:meta"}])


def test_a_fix_cant_widen_the_treatment(ws) -> None:  # noqa: ANN001
    # a cheap 0.99x scale-down must not become a full holdout through a fix
    start = _last_day(ws) + timedelta(days=1)
    env = _design(ws, start, 14, "--treatment", "geo_scale_down", "--scale", "0.99")
    eid = env["data"]["experiment_id"]
    _launch(ws, env)
    _with_finding(eid)
    cl = dict(env["data"]["change_list"], purpose="fix")
    geos = env["data"]["treatment_geos"]
    cl["changes"] = [
        {
            "change_id": "c1",
            "action": "stop_holdout_delivery",
            "channel": "meta",
            "geos": geos,
            "effective_from": start.isoformat(),
            "effective_to": (start + timedelta(days=13)).isoformat(),
            "detail": "stop it all",
        }
    ]
    err = _decide(ws, _fix_body(eid, cl))
    assert err.problems[0].code == "E_FIX_INVALID"
    assert "would hold out a scale test" in err.problems[0].message


def test_a_holdout_fix_stays_inside_the_test_dates(ws) -> None:  # noqa: ANN001
    start = _last_day(ws) + timedelta(days=1)
    env = _design(ws, start)
    eid = env["data"]["experiment_id"]
    _launch(ws, env)
    _with_finding(eid)
    cl = dict(env["data"]["change_list"], purpose="fix")
    change = {
        "change_id": "c1",
        "action": "exclude_geos",
        "channel": "meta",
        "geos": env["data"]["treatment_geos"],
        "effective_from": start.isoformat(),
        "detail": "exclude",
    }
    for bad in (None, (start + timedelta(days=60)).isoformat()):  # open-ended, or past the end
        cl["changes"] = [{**change, "effective_to": bad}]
        err = _decide(ws, _fix_body(eid, cl, "add_geo_exclusions"))
        assert err.problems[0].code == "E_FIX_INVALID"
        assert "must end by the test's last day" in err.problems[0].message
    cl["changes"] = [{**change, "effective_to": (start + timedelta(days=13)).isoformat()}]
    ok = _decide(ws, _fix_body(eid, cl, "add_geo_exclusions"))
    assert ok["platform_writes"] == 0


def test_a_scale_up_without_a_response_curve_counts_its_extra_spend_as_lost(ws) -> None:  # noqa: ANN001
    from fit_kit import record_fit

    from caliper.db import session_scope

    with session_scope() as s:
        record_fit(s, ws["id"])  # meta ROI 1.5 (1.1 to 2.0): above 1, but no curves
    env = _design(ws, _last_day(ws) + timedelta(days=1), 14, "--dry-run", "--treatment",
                  "geo_scale_up", "--scale", "1.5")["data"]  # fmt: skip
    assert env["risk"]["roi_source"] == "conservative" and env["risk"]["roi_bound"] == 0
    assert env["revenue_at_risk_pct"] > 0  # the average ROI would have made it zero
    assert any(f["code"] == "risk_conservative" for f in env["flags"])


def test_a_fix_change_needs_a_start_date(ws) -> None:  # noqa: ANN001
    start = _last_day(ws) + timedelta(days=1)
    env = _design(ws, start)
    eid = env["data"]["experiment_id"]
    _launch(ws, env)
    _with_finding(eid)
    cl = dict(env["data"]["change_list"], purpose="fix")
    cl["changes"] = [{"change_id": "c1", "action": "revert_edit", "channel": "meta",
                      "detail": "put the budget back"}]  # fmt: skip
    err = _decide(ws, _fix_body(eid, cl, "revert_edit"))
    assert err.problems[0].code == "E_FIX_INVALID"
    assert "no start date" in err.problems[0].message


def _curve_return(ws, drift: float):  # noqa: ANN001, ANN202
    """A stand-in for the fit's curve reading: 5 back per extra unit in every region, read
    at the design's recent weekly spend times `drift` (1.0: the spend it was asked for)."""

    def fake(session, roi, opt, base_weekly):  # noqa: ANN001, ANN202, ARG001
        base = {g: v * drift for g, v in base_weekly.items()}
        return {"run_id": roi["run_id"], "by_geo": dict.fromkeys(base, 5.0),
                "base_weekly": base, "multiplier": opt.multiplier}  # fmt: skip

    return fake


def test_a_scale_up_curve_counts_only_at_the_spend_it_was_read_at(ws, monkeypatch) -> None:  # noqa: ANN001
    # the curve prices the increase at the spend it was read at; a reading taken at another
    # spend is wrong past saturation, so the design falls back (D409)
    from fit_kit import record_fit

    from caliper.db import session_scope
    from caliper.experiments import store

    with session_scope() as s:
        record_fit(s, ws["id"])
    args = ("--dry-run", "--treatment", "geo_scale_up", "--scale", "1.5")
    start = _last_day(ws) + timedelta(days=1)
    monkeypatch.setattr(store, "increase_return", _curve_return(ws, 1.0))
    env = _design(ws, start, 14, *args)["data"]
    assert env["risk"]["roi_source"].endswith("(response curve)")
    monkeypatch.setattr(store, "increase_return", _curve_return(ws, 0.5))
    env = _design(ws, start, 14, *args)["data"]
    assert env["risk"]["roi_source"] == "conservative" and env["risk"]["roi_bound"] == 0
    assert any(
        "isn't the spend the response curve was read" in (f.get("message") or "")
        for f in env["flags"]
    )


def test_a_setup_fix_before_launch_only_restores_the_design(ws) -> None:  # noqa: ANN001
    # before launch, a setup fix may repair the account (here: a control region someone
    # excluded) but not start the holdout (that's the launch) or remove exclusions elsewhere
    start = _last_day(ws) + timedelta(days=10)
    env = _design(ws, start)
    eid = env["data"]["experiment_id"]
    _with_finding(eid)
    cl = dict(env["data"]["change_list"], purpose="fix")
    today = (start - timedelta(days=5)).isoformat()
    control, treated = env["data"]["control_geos"], env["data"]["treatment_geos"]
    undo = {"change_id": "c1", "action": "remove_geo_exclusions", "channel": "meta",
            "geos": [control[0]], "effective_from": today, "detail": "undo"}  # fmt: skip
    for bad, why in (
        ({**undo, "geos": [treated[0]]}, "outside the control regions"),
        ({**undo, "action": "exclude_geos", "geos": [treated[0]],
          "effective_to": (start + timedelta(days=13)).isoformat()},
         "only the approved launch starts"),
    ):  # fmt: skip
        cl["changes"] = [bad]
        err = _decide(ws, _fix_body(eid, cl, "setup_fix"))
        assert err.problems[0].code == "E_FIX_INVALID" and why in err.problems[0].message
    # other fix kinds are for a running test only
    cl["changes"] = [undo]
    err = _decide(ws, _fix_body(eid, cl, "add_geo_exclusions"))
    assert err.problems[0].code == "E_EXPERIMENT_STATE"
    ok = _decide(ws, _fix_body(eid, cl, "setup_fix"))
    assert ok["platform_writes"] == 0

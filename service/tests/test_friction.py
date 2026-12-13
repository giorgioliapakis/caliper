"""Friction found by the M2 acceptance test (D190-D199). Each test would have caught
what the tester ran into."""

from __future__ import annotations

from datetime import date

import pytest
from fit_kit import record_fit
from sqlalchemy import update

from caliper import decisions
from caliper.auth import scoped
from caliper.contracts import Actor
from caliper.contracts.proposal import BudgetChange, ChannelBudget, ProposalIn
from caliper.decisions import DecisionError

AGENT = scoped(Actor(kind="agent", id="modelling-agent"), "ws_test")
DAY = date(2026, 11, 2)


def _budget(evidence, proposed=1050.0):
    return ProposalIn(
        payload=BudgetChange(
            changes=[ChannelBudget(channel="meta", current_daily=1000.0, proposed_daily=proposed)],
            effective_from=DAY,
        ),
        evidence_run_ids=list(evidence),
        reason="Meta's next dollar returns more than Google's.",
    )


def _codes(exc):
    return [p.code for p in exc.value.problems]


# ---------------------------------------------- 1. proposals cite converged evidence (D190)
@pytest.mark.db
def test_an_unconverged_fit_cant_back_a_budget_change(session, workspace):
    slow = ["tau_g[US-AK] bulk ESS 104 < 400", "knot_values[6] R-hat 1.044 >= 1.01"]
    fit = record_fit(session, workspace, converged=False, problems=slow)
    for dry in (True, False):  # the dry run said within_caps: true, with no warning
        with pytest.raises(DecisionError) as exc:
            decisions.create(session, workspace, AGENT, _budget([fit]), dry_run=dry)
        assert _codes(exc) == ["E_EVIDENCE_NOT_CONVERGED"]
        assert "tau_g[US-AK] bulk ESS 104" in exc.value.problems[0].hint
    assert decisions.list_proposals(session, workspace) == []


@pytest.mark.db
def test_a_budget_change_must_cite_a_fit_of_the_current_model(session, workspace):
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, _budget([]))
    assert _codes(exc) == ["E_NO_FIT_EVIDENCE"]
    with pytest.raises(DecisionError) as exc:  # a run in no workspace of ours is no evidence
        decisions.create(session, workspace, AGENT, _budget(["fit_nowhere"]))
    assert _codes(exc) == ["E_NO_FIT_EVIDENCE"]
    newer = record_fit(session, workspace, converged=False, problems=["bulk ESS 90 < 400"])
    # the old converged fit isn't the model anymore: citing it would dodge the gate
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, _budget(["fit_x"]))
    assert _codes(exc) == ["E_EVIDENCE_SUPERSEDED"]
    # one converged fit can't carry an unconverged one along
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, _budget(["fit_x", newer]))
    assert "E_EVIDENCE_NOT_CONVERGED" in _codes(exc)
    good = record_fit(session, workspace)
    same = record_fit(session, workspace, same_result_as=good)  # a refit with the same result
    p = decisions.create(session, workspace, AGENT, _budget([same]))
    assert p.evidence[0].converged is True and p.evidence[0].current_model is True


@pytest.mark.db
def test_errors_and_caps_are_reported_together(session, workspace):
    fit = record_fit(session, workspace, converged=False, problems=["R-hat 1.04 >= 1.01"])
    with pytest.raises(DecisionError) as exc:
        decisions.create(session, workspace, AGENT, _budget([fit], proposed=2000.0), dry_run=True)
    assert {"E_EVIDENCE_NOT_CONVERGED", "E_CAP_CHANNEL_CHANGE"} <= set(_codes(exc))


@pytest.mark.db
def test_auto_approve_requires_a_converged_fit_itself(session, workspace):
    from caliper.db.models import Proposal, Run, Workspace

    row = session.get(Workspace, workspace)
    row.settings = {**row.settings, "safety": {**row.settings["safety"], "auto_approve": True}}
    p = decisions.create(session, workspace, AGENT, _budget(["fit_x"]))
    assert p.status == "pending"  # no analysis run: a person decides
    # however the evidence turned bad (a re-diagnosed fit), auto-approval checks it itself
    session.execute(update(Run).where(Run.id == "fit_x").values(diagnostics={"converged": False}))
    called = []
    orig = decisions.verified_impact
    decisions.verified_impact = lambda *a: (
        called.append(a)
        or {  # type: ignore[assignment]
            "run_id": "an_x",
            "prob_improvement": 0.99,
            "downside": 10.0,
        }
    )
    try:
        decisions._maybe_auto_approve(
            session, session.get(Proposal, p.id), _budget(["fit_x"]).payload
        )
    finally:
        decisions.verified_impact = orig
    assert session.get(Proposal, p.id).status == "pending" and not called


@pytest.mark.db
def test_approve_and_apply_recheck_evidence_on_legacy_rows(session, workspace):
    """Proposals from before the gate (no fit cited) or whose fit has since turned out
    unconverged can't be approved or applied on that evidence."""
    from caliper.db.models import Proposal, Run

    approver = Actor(kind="user", id="approver@example.com")
    legacy = decisions.create(session, workspace, AGENT, _budget(["fit_x"]))
    session.get(Proposal, legacy.id).evidence_run_ids = []  # as a pre-D190 row could be
    with pytest.raises(DecisionError) as exc:
        decisions.approve(session, legacy.id, approver)
    assert "E_NO_FIT_EVIDENCE" in _codes(exc)
    assert session.get(Proposal, legacy.id).status == "pending"

    ok = decisions.create(session, workspace, AGENT, _budget(["fit_x"], proposed=1020.0))
    decisions.approve(session, ok.id, approver)
    session.execute(update(Run).where(Run.id == "fit_x").values(diagnostics={"converged": False}))
    for dry in (True, False):
        with pytest.raises(DecisionError) as exc:
            decisions.apply(session, ok.id, approver, dry_run=dry)
        assert "E_EVIDENCE_NOT_CONVERGED" in _codes(exc)
    assert session.get(Proposal, ok.id).status == "approved"


@pytest.mark.db
def test_the_approval_card_gets_each_cited_runs_status(session, workspace):
    p = decisions.create(session, workspace, AGENT, _budget(["fit_x", "run_gone"]))
    (out,) = [x for x in decisions.list_proposals(session, workspace) if x.id == p.id]
    fit, gone = out.evidence
    assert (fit.run_id, fit.kind, fit.converged, fit.current_model) == ("fit_x", "fit", True, True)
    assert (gone.found, gone.converged) == (False, None)


# ---------------------------------------------- 3. diagnostics name the slow parameters (D192)
def test_problems_name_the_slowest_parameters_readably():
    import numpy as np

    pytest.importorskip("_caliper_engine")
    from caliper.diagnostics import check_draws

    rng = np.random.default_rng(0)
    fast = rng.standard_normal((4, 500))
    # a random walk mixes slowly: low ESS and high R-hat
    slow = np.cumsum(rng.standard_normal((4, 500)), axis=1) * 0.2
    d = check_draws(
        {"tau_g_excl_baseline.1": slow, "alpha_m.1": fast},
        divergences=0,
        labels={"tau_g_excl_baseline.1": "tau_g[US-AK]", "alpha_m.1": "alpha_m[meta]"},
    )
    assert not d.converged
    assert any(p.startswith("tau_g[US-AK] bulk ESS ") for p in d.problems), d.problems
    assert any(p.startswith("tau_g[US-AK] R-hat ") for p in d.problems), d.problems
    assert not any("alpha_m[meta]" in p for p in d.problems)  # it mixes fine
    assert (
        check_draws({"a": fast, "b": rng.standard_normal((4, 500))}, divergences=0).problems == []
    )


def test_caliper_engine_labels_name_geos_channels_and_controls():
    from caliper.engines.caliper_rust import param_labels

    names = ["knot_values.3", "sigma", "tau_g_excl_baseline.1", "tau_g_excl_baseline.2",
             "alpha_m.2", "beta_gm_dev.3.1", "gamma_c.1", "gamma_gc_dev.2.1"]  # fmt: skip
    got = param_labels(names, ["US-AK", "US-CA", "US-TX"], ["google", "meta"], ["price"], 1)
    assert got == {
        "knot_values.3": "knot_values[3]",
        "sigma": "sigma",
        "tau_g_excl_baseline.1": "tau_g[US-AK]",  # the baseline geo (US-CA) has no tau
        "tau_g_excl_baseline.2": "tau_g[US-TX]",
        "alpha_m.2": "alpha_m[meta]",
        "beta_gm_dev.3.1": "beta_gm_dev[US-TX, google]",
        "gamma_c.1": "gamma_c[price]",
        "gamma_gc_dev.2.1": "gamma_gc_dev[US-CA, price]",
    }


# ---------------------------------------------- 5. reference-only loads (D194)
def _cli(*args: str) -> tuple[int, dict]:
    import json

    from typer.testing import CliRunner

    from caliper.cli.main import app

    res = CliRunner().invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


@pytest.fixture
def fresh_ws(db_engine, tmp_path, monkeypatch):
    import uuid

    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.demo_seed import reset
    from caliper.workspaces import ensure_workspace

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    ws = f"ws_fr_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, ws, "Friction", SafetyCaps())
    yield ws
    with session_scope() as s:
        reset(s, ws)


@pytest.mark.db
def test_a_reference_only_load_doesnt_become_the_current_data(tmp_path, fresh_ws):
    from data_kit import base, write

    from caliper import queries
    from caliper.data import latest_snapshot, loaded_in
    from caliper.db import session_scope

    ws = fresh_ws
    m, t = base()
    code, main = _cli("data", "load", "-w", ws, str(write(tmp_path / "main", m, t)))
    assert code == 0 and main["data"]["promoted"] is True, main
    m2, t2 = base()
    t2["kpi_daily"][0]["value"] += 1.0  # another snapshot, e.g. the --clean export
    code, ref = _cli("data", "load", "-w", ws, "--no-promote", str(write(tmp_path / "ref", m2, t2)))
    assert code == 0 and ref["data"]["promoted"] is False, ref
    main_snap, ref_snap = main["data"]["snapshot_id"], ref["data"]["snapshot_id"]
    assert main_snap != ref_snap and "--snapshot " + ref_snap in ref["next_steps"][0]
    with session_scope() as s:
        # before: the newest load silently became the workspace's data
        assert latest_snapshot(s, ws) == main_snap
        assert queries.data_health(s, ws)["load"]["snapshot_id"] == main_snap
        assert loaded_in(s, ref_snap, ws)  # still fittable by id
    code, env = _cli("readiness", "-w", ws)
    assert code == 0 and env["data"]["data_snapshot_id"] == main_snap
    code, env = _cli("readiness", "-w", ws, "--snapshot", ref_snap)
    assert code == 0 and env["data"]["data_snapshot_id"] == ref_snap


# ---------------------------------------------- 6. paused, or missing rows? (D195)
@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_a_declared_pause_isnt_reported_as_going_dark(tmp_path, fmt):
    from data_kit import DAYS, base, day, write

    from caliper.data import validate

    def meta_stops(t):
        t["media_daily"] = [
            r
            for r in t["media_daily"]
            if not (r["channel_id"] == "meta" and r["date"] >= day(DAYS - 10))
        ]

    m, t = base()
    meta_stops(t)
    report, _ = validate(write(tmp_path / "undeclared", m, t, fmt))
    assert "W_DATA_CHANNEL_WENT_DARK" in {f.code for f in report.findings}
    dark = next(f for f in report.findings if f.code == "W_DATA_CHANNEL_WENT_DARK")
    assert "channels.active_to" in dark.hint  # tells the agent how to declare it
    m, t = base()
    meta_stops(t)
    for r in t["channels"]:
        r["active_from"] = None
        r["active_to"] = day(DAYS - 11) if r["channel_id"] == "meta" else None
    report, _ = validate(write(tmp_path / "declared", m, t, fmt))
    assert report.ok and report.findings == [], [f.as_dict() for f in report.findings]
    # declared, but the rows keep coming: one of the two is wrong
    m, t = base()
    for r in t["channels"]:
        r["active_from"], r["active_to"] = (
            None,
            (day(DAYS - 11) if r["channel_id"] == "meta" else None),
        )
    report, _ = validate(write(tmp_path / "contradicts", m, t, fmt))
    assert [f.code for f in report.errors] == ["E_DATA_SPEND_OUTSIDE_ACTIVE"]


# ------------------------------------------------- 7. budgets on record, as the caps see them
@pytest.mark.db
def test_budgets_on_a_day_match_what_the_caps_check(session, workspace):
    from datetime import timedelta

    from caliper.decisions.caps import budgets_on

    approver = Actor(kind="user", id="approver@example.com")
    before = budgets_on(session, workspace, DAY - timedelta(days=1))
    assert {c["channel"]: c["daily"] for c in before["channels"]} == {
        "brand_search": 500.0,
        "google": 1000.0,
        "meta": 1000.0,
    }
    assert before["upcoming"] == [] and before["channels"][0]["source"] == "test"
    p = decisions.create(session, workspace, AGENT, _budget(["fit_x"]))
    decisions.approve(session, p.id, approver)  # approved, not yet applied: caps count it
    eve = budgets_on(session, workspace, DAY - timedelta(days=1))
    assert {c["channel"]: c["daily"] for c in eve["channels"]}["meta"] == 1000.0
    assert eve["upcoming"] == [
        {
            "channel": "meta",
            "daily": 1050.0,
            "effective_from": DAY.isoformat(),
            "source": f"proposal:{p.id}",
        }
    ]
    on = budgets_on(session, workspace, DAY)
    meta = next(c for c in on["channels"] if c["channel"] == "meta")
    assert meta == {
        "channel": "meta",
        "daily": 1050.0,
        "effective_from": DAY.isoformat(),
        "source": f"proposal:{p.id}",
    }
    # a proposal built from `budgets list --on <day before>` is never a stale baseline
    nxt = ProposalIn(
        payload=BudgetChange(
            changes=[
                ChannelBudget(channel="meta", current_daily=meta["daily"], proposed_daily=1100.0)
            ],
            effective_from=DAY + timedelta(days=1),
        ),
        evidence_run_ids=["fit_x"],
        reason="Next step.",
    )
    assert decisions.create(session, workspace, AGENT, nxt, dry_run=True) is None


@pytest.mark.db
def test_budgets_list_on_the_cli_and_the_api(fresh_ws):
    from fastapi.testclient import TestClient

    from caliper.api import app
    from caliper.auth import issue
    from caliper.db import session_scope
    from caliper.workspaces import grant, set_budget

    with session_scope() as s:
        set_budget(s, fresh_ws, "meta", 900.0, date(2026, 1, 1), source="admin:a@example.com")
        grant(s, fresh_ws, "viewer@example.com", "viewer")
        tok = issue(s, Actor(kind="user", id="viewer@example.com"), "test", workspace_id=fresh_ws)
    code, env = _cli("budgets", "list", "-w", fresh_ws, "--on", "2026-06-30")
    assert code == 0 and env["data"]["channels"] == [
        {
            "channel": "meta",
            "daily": 900.0,
            "effective_from": "2026-01-01",
            "source": "admin:a@example.com",
        }
    ]
    assert "2026-07-01" in env["next_steps"][0]
    code, env = _cli("budgets", "list", "-w", fresh_ws, "--on", "2025-12-31")
    assert code == 0 and env["data"]["channels"] == []
    assert "caliper budgets set" in env["next_steps"][0]
    code, env = _cli("budgets", "list", "-w", fresh_ws, "--on", "June")
    assert code == 1 and env["errors"][0]["code"] == "E_BAD_DATE"
    r = TestClient(app).get(
        f"/api/workspaces/{fresh_ws}/budgets",
        params={"on": "2026-06-30"},
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert r.status_code == 200 and r.json()["data"]["channels"][0]["daily"] == 900.0
    assert TestClient(app).get(f"/api/workspaces/{fresh_ws}/budgets").status_code == 401


# ---------------------------------------------------- 8. a second stack never hits the first
def test_the_default_database_follows_the_compose_port(tmp_path, monkeypatch):
    import tomllib
    from pathlib import Path

    from caliper.config import load_config

    example = Path(__file__).resolve().parents[2] / "caliper.toml.example"
    assert "url" not in tomllib.loads(example.read_text())["database"]  # nothing hardcoded
    (tmp_path / "caliper.toml").write_text(example.read_text())
    monkeypatch.setenv("CALIPER_CONFIG", str(tmp_path / "caliper.toml"))
    monkeypatch.delenv("CALIPER_DATABASE_URL", raising=False)
    monkeypatch.setenv("CALIPER_PG_PORT", "5434")  # the app README's second stack
    cfg = load_config()
    assert cfg.database.url == "postgresql+psycopg://caliper:caliper@localhost:5434/caliper"
    assert cfg.database_url_source == "default (CALIPER_PG_PORT=5434)"
    monkeypatch.delenv("CALIPER_PG_PORT")
    assert ":5433/" in load_config().database.url
    monkeypatch.setenv("CALIPER_DATABASE_URL", "postgresql+psycopg://u:secret@db:6000/x")
    assert load_config().database_url_source == "CALIPER_DATABASE_URL"


@pytest.mark.db
def test_doctor_says_which_database_with_the_password_hidden(db_engine):
    import os

    from caliper.config import load_config

    code, env = _cli("doctor", "--offline")
    db = env["data"]["database"]
    url = load_config().database.url
    expected = "CALIPER_DATABASE_URL" if os.environ.get("CALIPER_DATABASE_URL") else "default"
    assert db["url_source"].startswith(expected)
    password = url.split("@")[0].rsplit(":", 1)[1]
    assert "***" in db["url"] and f":{password}@" not in db["url"]
    assert db["url"].split("@")[1] == url.split("@")[1]


# ------------------------------------------------------------- 9. next steps and warnings
@pytest.mark.db
def test_workspace_create_warns_in_the_envelope_and_agent_tokens_dont_sign_in(
    db_engine, tmp_path, monkeypatch
):
    import json
    import uuid

    from typer.testing import CliRunner

    from caliper.cli.main import app
    from caliper.db import session_scope
    from caliper.demo_seed import reset

    monkeypatch.chdir(tmp_path)  # no caliper.toml here or above
    monkeypatch.delenv("CALIPER_CONFIG", raising=False)
    ws = f"ws_fr_{uuid.uuid4().hex[:6]}"
    try:
        res = CliRunner().invoke(
            app, ["workspace", "create", ws, "--admin", "a@example.com", "--json"]
        )
        env = json.loads(res.stdout)
        assert res.exit_code == 0 and [w["code"] for w in env["warnings"]] == ["W_NO_CONFIG"]
        assert "warning" not in res.stderr  # --json: everything is in the envelope
        admin = env["data"]["admin_token"]
        code, agent = _cli("auth", "token", "--for", "agent:fitter", "-w", ws, "--token", admin)
        assert code == 0 and not any("sign" in s.lower() for s in agent["next_steps"])
        assert any("CALIPER_TOKEN" in s for s in agent["next_steps"])
        code, person = _cli(
            "workspace", "grant", "b@example.com", "viewer", "-w", ws, "--token", admin
        )
        code, person = _cli(
            "auth", "token", "--for", "user:b@example.com", "-w", ws, "--token", admin
        )
        assert code == 0 and any("sign-in page" in s for s in person["next_steps"])
    finally:
        with session_scope() as s:
            reset(s, ws)


def test_validate_next_step_names_the_workspace(tmp_path):
    from data_kit import base, write

    code, env = _cli("data", "validate", str(write(tmp_path / "ok", *base())))
    assert code == 0 and env["next_steps"][0].startswith("caliper data load")
    assert " -w <workspace-id>" in env["next_steps"][0]


# ------------------------------------------- 10. app details: a sampler-only refit compares
@pytest.mark.db
def test_a_refit_with_more_draws_is_comparable(session, workspace):
    from datetime import UTC, datetime, timedelta

    from test_api_wishes import SAMPLE, _reference_fit, _spec

    from caliper import queries

    now = datetime.now(UTC)
    quick, longer = _spec(), _spec()
    quick.sampler.draws, longer.sampler.draws, longer.sampler.warmup = 1000, 7000, 3000
    assert quick.spec_hash() != longer.spec_hash()
    first = _reference_fit(
        session, workspace, now - timedelta(days=1), spec=quick, dataset=SAMPLE,
        data_through="2026-09-01", roi=1.5,
    )  # fmt: skip
    again = _reference_fit(
        session, workspace, now, spec=longer, dataset=SAMPLE, data_through="2026-09-01", roi=1.6
    )
    out = queries.roi_changes(session, workspace)
    assert out.status == "compared" and (out.before.run_id, out.after.run_id) == (first, again)
    assert out.change_kind == "refit" and "other sampler settings" in out.note
    assert "draws 1000" in out.note and "draws 7000" in out.note
    assert out.before.model_hash == out.after.model_hash


def test_a_share_with_a_gap_never_reads_100_percent():
    from caliper.readiness import share_text

    assert share_text(0.9996) == "99.9%" and share_text(0.99999) == "99.9%"
    assert share_text(0.0004) == "0.1%" and share_text(0.25) == "25.0%"
    assert share_text(1.0) == "100%" and share_text(0.0) == "0%"


@pytest.mark.db
def test_data_health_marks_flagged_channels_and_dates_use_the_brand_zone(tmp_path, fresh_ws):
    from fastapi.testclient import TestClient

    from caliper.api import app
    from caliper.auth import issue
    from caliper.db import session_scope
    from caliper.workspaces import grant
    from caliper_sim.serve import main as sim

    demo = tmp_path / "demo"
    assert sim(["export", "--world", "us_dtc", "--out", str(demo)]) == 0
    code, env = _cli("data", "load", str(demo), "-w", fresh_ws)
    assert code == 0, env
    with session_scope() as s:
        grant(s, fresh_ws, "viewer@example.com", "viewer")
        tok = issue(s, Actor(kind="user", id="viewer@example.com"), "test", workspace_id=fresh_ws)
    c = TestClient(app)
    auth = {"Authorization": f"Bearer {tok}"}
    h = c.get(f"/api/workspaces/{fresh_ws}/data-health", headers=auth).json()["data"]
    flags = {ch["channel_id"]: ch["flags"] for ch in h["channels"]}
    # the demo's Pinterest also pauses for two weeks mid-range, a real pause (D650)
    assert flags["pinterest"] == ["W_DATA_CHANNEL_ENDS_EARLY", "W_DATA_CHANNEL_GAP"]
    # and TikTok launched mid-range, undeclared (D652)
    assert flags["tiktok"] == ["W_DATA_CHANNEL_STARTS_LATE", "W_DATA_CHANNEL_WENT_DARK"]
    assert flags["google_search"] == []
    settings = c.get(f"/api/workspaces/{fresh_ws}/settings", headers=auth).json()["data"]
    import yaml

    tz = yaml.safe_load((demo / "dataset.yaml").read_text())["timezone"]
    assert settings["brand"]["reporting_timezone"] == tz != "UTC"


# ------------------------------------------- 2. decision-ready needs a 90% interval (D191)
def test_decision_ready_needs_a_90_percent_interval_and_names_the_level():
    from caliper import claims

    assert claims.decision_ready("roi", 2.9, 3.7, True, 0.9)
    assert claims.decision_ready("roi", 2.9, 3.7, True, 0.95)  # wider and still clear
    assert not claims.decision_ready("roi", 2.9, 3.7, True, 0.8)
    why = claims.reason("roi", 2.9, 3.7, True, 0.8)
    assert why.startswith("Not decision-ready") and "80% interval" in why and "90%" in why
    assert "95% interval" in claims.reason("roi", 2.9, 3.7, True, 0.95)
    assert "90% interval" in claims.reason("roi", 0.8, 1.6, True, 0.9)


@pytest.mark.db
def test_an_80_percent_answer_isnt_decision_ready(session, workspace):
    from caliper import queries

    record_fit(session, workspace, run_id="fit_80")
    from caliper.db.models import RunOutput

    for o in session.query(RunOutput).filter(RunOutput.run_id == "fit_80"):
        o.ci_level, o.ci_low, o.ci_high = 0.8, 2.9, 3.7
    session.flush()
    (a,) = queries.channel_roi(session, workspace)
    assert a.ci_level == 0.8 and a.decision_ready is False
    assert "80% interval" in a.decision_ready_reason


# ------------------------------------- 6. readiness honours a declared pause, as validation does
@pytest.mark.db
def test_readiness_reads_a_declared_pause_as_a_pause(tmp_path, fresh_ws):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    from caliper import queries
    from caliper.db import session_scope
    from caliper_sim.serve import main as sim

    demo = tmp_path / "demo"
    assert sim(["export", "--world", "us_dtc", "--out", str(demo)]) == 0
    endings = yaml.safe_load(
        yaml.safe_load((demo / "dataset.yaml").read_text())["notes"].split("Warts on purpose: ", 1)[
            1
        ]
    )["channel_endings"]
    ch = pq.read_table(demo / "channels.parquet").to_pylist()
    until = {c: date.fromisoformat(e["last_spend"]) for c, e in endings.items()}
    pq.write_table(
        pa.Table.from_pylist([{**r, "active_to": until.get(r["channel_id"])} for r in ch]),
        demo / "channels.parquet",
    )
    code, env = _cli("data", "validate", str(demo))
    assert code == 0 and not {"W_DATA_CHANNEL_ENDS_EARLY", "W_DATA_CHANNEL_WENT_DARK"} & {
        w["code"] for w in env["warnings"]
    }
    code, env = _cli("data", "load", str(demo), "-w", fresh_ws)
    assert code == 0, env

    def recent(report):
        return {
            c["channel"]: next(k for k in c["checks"] if k["name"] == "recent_spend")
            for c in report["channels"]
        }

    with session_scope() as s:
        live = recent(queries.readiness(s, fresh_ws)["report"])
    for c in until:
        assert live[c]["status"] == "green" and "as declared" in live[c]["explanation"], live[c]
    code, run = _cli("readiness", "-w", fresh_ws)
    assert code == 0
    assert all(recent(run["data"])[c]["status"] == "green" for c in until)
    code, again = _cli("replay", run["data"]["run_id"])
    assert code == 0 and again["data"]["match"] is True

    # the same snapshot loaded again --no-promote, without the declarations (e.g. for a
    # reference fit), doesn't override the current load's: readiness stays green
    pq.write_table(pa.Table.from_pylist(ch), demo / "channels.parquet")
    code, env = _cli("data", "load", str(demo), "-w", fresh_ws, "--no-promote")
    assert code == 0 and env["data"]["promoted"] is False, env
    with session_scope() as s:
        from caliper.data import latest_snapshot

        assert env["data"]["snapshot_id"] == latest_snapshot(s, fresh_ws)  # same snapshot
        after = recent(queries.readiness(s, fresh_ws)["report"])
    for c in until:
        assert after[c]["status"] == "green" and "as declared" in after[c]["explanation"]
    code, run = _cli("readiness", "-w", fresh_ws)
    assert code == 0 and all(recent(run["data"])[c]["status"] == "green" for c in until)


def test_one_missing_kpi_day_in_two_years_isnt_rounded_to_complete():
    """51 regions x 730 days with one unobserved day: the check keeps the raw share (the
    app formats it as 99.9%, never 100%)."""
    from datetime import timedelta

    import numpy as np

    from caliper.engines import MMMDataset
    from caliper.readiness import assess, share_text

    g, t = 51, 730
    rng = np.random.default_rng(0)
    observed = np.ones((g, t), bool)
    observed[3, 100] = False
    data = MMMDataset(
        dates=[date(2024, 1, 1) + timedelta(days=i) for i in range(t)],
        geos=[f"US-{i:02d}" for i in range(g)],
        channels=["meta"],
        kpi=rng.uniform(100, 200, (g, t)),
        spend=rng.uniform(10, 20, (g, t, 1)),
        population=np.full(g, 1e5),
        kpi_observed=observed,
        geo_coverage={"meta": 1 - 1 / 37230},
    )
    report = assess(data)
    (cov,) = [c for c in report.kpi_checks if c.name == "kpi_coverage"]
    assert 0 < 1 - cov.value < 1e-4 and "100" not in cov.explanation
    assert share_text(cov.value) == "99.9%"
    geo = next(k for k in report.channels[0].checks if k.name == "geo_coverage")
    assert geo.value < 1 and "100" not in geo.explanation


def test_the_same_data_always_freezes_to_the_same_snapshot(tmp_path):
    """Snapshots are content-addressed: reading the same export again must give the same
    hash (unordered rows summed geo coverage in a different order each time)."""
    from caliper.data import to_dataset, validate
    from caliper_sim.serve import main as sim

    assert sim(["export", "--world", "us_dtc", "--out", str(tmp_path / "d")]) == 0
    hashes = set()
    for _ in range(4):
        report, src = validate(tmp_path / "d")
        hashes.add(to_dataset(src, report.manifest).content_hash())
    assert len(hashes) == 1

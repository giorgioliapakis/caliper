"""Fixes for the M2 review (/tmp/caliper-reviews/m2.md) in the service: #2 holdout caps
bound to their design, #15 comparable fits (engine version, compute variant, refit
or refresh), #16 execution options on jobs, the read policy that replaces D59's open
reads, and loaded data that belongs to one workspace (D100-D104). #10 (the
completeness cutoff with `end`) went with `from_canonical` (D102): a load uses exactly
the manifest's complete range, which test_data_contract checks."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from caliper import decisions
from caliper.contracts import Actor, Diagnostics, EngineInfo, Estimate, RunKind, RunResult, RunStatus
from caliper.contracts.proposal import DesignInputs, LaunchTest, ProposalIn
from caliper.decisions import DecisionError
from caliper.manifest import build_manifest, result_hash
from caliper.runs.store import save_result

pytestmark = pytest.mark.db

DAY = date(2026, 11, 2)


def codes(exc):
    return [p.code for p in exc.value.problems]


def _agent(ws: str, name: str = "modelling-agent") -> Actor:
    from caliper.auth import scoped

    return scoped(Actor(kind="agent", id=name), ws)


def _record(session, ws, kind, outputs, params=None, engine=None, spec=None, created_at=None):
    m = build_manifest(
        kind,
        engine or EngineInfo(name="test", version="1"),
        Actor(kind="system", id="t"),
        spec=spec,
        params=params or {},
    )
    m = m.model_copy(update={"status": RunStatus.SUCCEEDED})
    if created_at is not None:
        m.created_at = created_at
    est = [
        Estimate(
            metric=k, channel=v[3] if len(v) > 3 else None, estimate=v[0], ci_low=v[1], ci_high=v[2]
        )
        for k, v in outputs.items()
    ]
    save_result(
        session,
        RunResult(
            manifest=m,
            diagnostics=Diagnostics(converged=True),
            estimates=est,
            result_hash=result_hash(est),
        ),
        workspace_id=ws,
    )
    session.flush()
    return m.run_id


# ── #2: a holdout's cap reads risk only from a design of exactly this test ──


def _launch(design_run_id, **kw) -> LaunchTest:
    base = dict(
        experiment_id="e1",
        channel="meta",
        treatment_geos=["US-CA"],
        start_date=DAY,
        end_date=DAY + timedelta(days=28),
        design_run_id=design_run_id,
    )
    return LaunchTest(**{**base, **kw})


def _design(session, ws, risk, **inputs):
    """A design run that recorded the canonical inputs it designed, and their hash."""
    lt = _launch("unused", **inputs)
    return _record(
        session,
        ws,
        RunKind.DESIGN,
        {"revenue_at_risk_pct": (risk, risk - 0.5, risk + 0.5)},
        params=DesignInputs.from_launch(lt).as_params(),
    )


def _propose(session, ws, payload):
    return decisions.create(session, ws, _agent(ws), ProposalIn(payload=payload, reason="t"))


def test_design_run_from_another_workspace_is_not_evidence(session, workspace):
    from caliper.workspaces import ensure_workspace

    ensure_workspace(session, "ws_other_brand")
    # The reviewer's scenario: another workspace's cheap 1% design, inputs and all.
    foreign = _design(session, "ws_other_brand", 1.0)
    with pytest.raises(DecisionError) as exc:
        _propose(session, workspace, _launch(foreign))
    assert codes(exc) == ["E_NO_DESIGN_EVIDENCE"]
    assert "this workspace" in exc.value.problems[0].message


@pytest.mark.parametrize(
    "change",
    [
        {"channel": "google"},
        {"treatment_geos": ["US-CA", "US-TX", "US-NY"]},
        {"start_date": DAY - timedelta(days=7)},
        {"end_date": DAY + timedelta(days=365)},
        {"treatment_type": "geo_scale_down"},
    ],
    ids=["channel", "regions", "start", "end", "treatment"],
)
def test_design_inputs_must_match_the_proposal_exactly(session, workspace, change):
    design = _design(session, workspace, 1.0)  # one region, four weeks
    with pytest.raises(DecisionError) as exc:
        _propose(session, workspace, _launch(design, **change))
    assert codes(exc) == ["E_DESIGN_MISMATCH"]
    problem = exc.value.problems[0]
    assert problem.hint and "caliper design" in problem.hint
    field = next(iter(change))
    assert field in problem.message  # names what differs


def test_design_without_recorded_inputs_is_a_mismatch(session, workspace):
    legacy = _record(session, workspace, RunKind.DESIGN, {"revenue_at_risk_pct": (1.0, 0.5, 1.5)})
    with pytest.raises(DecisionError) as exc:
        _propose(session, workspace, _launch(legacy))
    assert codes(exc) == ["E_DESIGN_MISMATCH"]


def test_tampered_design_inputs_are_a_mismatch(session, workspace):
    from caliper.db.models import Run

    design = _design(session, workspace, 1.0)
    run = session.get(Run, design)
    m = dict(run.manifest)
    m["params"] = {
        **m["params"],
        "design_inputs": {**m["params"]["design_inputs"], "end_date": "2027-11-02"},
    }
    run.manifest = m
    session.flush()
    with pytest.raises(DecisionError) as exc:
        _propose(session, workspace, _launch(design, end_date=date(2027, 11, 2)))
    assert codes(exc) == ["E_DESIGN_MISMATCH"]


def test_matching_design_passes_and_region_order_doesnt_matter(session, workspace):
    design = _design(session, workspace, 1.0, treatment_geos=["US-TX", "US-CA"])
    p = _propose(session, workspace, _launch(design, treatment_geos=["US-CA", "US-TX"]))
    assert p.status == "pending"


def test_design_hash_is_checked_again_on_approve(session, workspace):
    from caliper.db.models import Run

    design = _design(session, workspace, 1.0)
    p = _propose(session, workspace, _launch(design))
    run = session.get(Run, design)
    m = dict(run.manifest)
    m["params"] = {**m["params"], "design_inputs_hash": "0" * 64}
    run.manifest = m
    session.flush()
    with pytest.raises(DecisionError) as exc:
        decisions.approve(session, p.id, Actor(kind="user", id="approver@example.com"))
    assert codes(exc) == ["E_DESIGN_MISMATCH"]


# ── #15: comparable fits share engine version, adapter version and compute variant ──


def _spec():
    from caliper.contracts import ModelSpec

    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "channels": [{"name": "meta", "spend_column": "meta_spend"}],
            "sampler": {"seed": 0},
        }
    )


SAMPLE = {"source": "meridian-sample", "n_geos": 10, "n_periods": 52}


def _fit(
    session,
    ws,
    days_ago,
    *,
    version="2.1.0",
    variant="cpu",
    adapter="1",
    through="2026-09-08",
    roi=2.0,
):
    params = {
        "dataset": SAMPLE,
        "dataset_hash": f"h{through}",
        "data_from": "2025-01-01",
        "data_through": through,
        "variant": variant,
    }
    if adapter is not None:
        params["adapter_version"] = adapter
    return _record(
        session,
        ws,
        RunKind.FIT,
        {"roi": (roi, roi - 0.5, roi + 0.5, "meta")},
        params=params,
        engine=EngineInfo(name="meridian", version=version, implementation="python"),
        spec=_spec(),
        created_at=datetime.now(UTC) - timedelta(days=days_ago),
    )


@pytest.mark.parametrize(
    "older, why",
    [
        ({"version": "2.0.0"}, "a different meridian version (2.0.0, now 2.1.0)"),
        ({"variant": "gpu"}, "different compute (gpu, now cpu)"),
        ({"adapter": "0"}, "a different adapter version (0, now 1)"),
    ],
)
def test_engine_upgrades_and_hardware_changes_are_not_comparable(session, workspace, older, why):
    from caliper import queries

    _fit(session, workspace, 1, through="2026-09-01", **older)
    latest = _fit(session, workspace, 0)
    out = queries.roi_changes(session, workspace)
    assert out.status == "not_comparable", out
    assert out.after.run_id == latest and why in out.reason
    assert out.after.engine_version == "2.1.0" and out.after.compute_variant == "cpu"


def test_comparison_says_refresh_or_refit(session, workspace):
    from caliper import queries

    _fit(session, workspace, 2, through="2026-09-01", roi=1.5)
    _fit(session, workspace, 1, through="2026-09-08", roi=1.8)
    out = queries.roi_changes(session, workspace)
    assert out.status == "compared" and out.change_kind == "data_refresh"
    _fit(session, workspace, 0, through="2026-09-08", roi=1.9)  # same data again
    out = queries.roi_changes(session, workspace)
    assert out.status == "compared" and out.change_kind == "refit"
    assert out.before.data_through == out.after.data_through
    assert "same data" in (out.note or "")


# ── #16: execution options travel with the job and apply only around it ──


def test_job_options_apply_around_that_job_only(session, monkeypatch):
    from caliper import jobs

    monkeypatch.delenv("CALIPER_NO_CACHE", raising=False)
    seen = []
    jobs.HANDLERS["test.env"] = lambda s, p: seen.append(os.environ.get("CALIPER_NO_CACHE")) or None
    jobs.enqueue(session, "test.env", {"options": {"no_cache": True}})
    jobs.run_one(session, ["test.env"])
    assert seen == ["1"] and "CALIPER_NO_CACHE" not in os.environ
    jobs.enqueue(session, "test.env", {})
    jobs.run_one(session, ["test.env"])
    assert seen == ["1", None]
    # A worker started with the variable set keeps it for jobs that don't override it.
    monkeypatch.setenv("CALIPER_NO_CACHE", "1")
    jobs.enqueue(session, "test.env", {"options": {"no_cache": False}})
    jobs.run_one(session, ["test.env"])
    assert seen[-1] is None and os.environ["CALIPER_NO_CACHE"] == "1"


def test_unknown_job_options_fail_the_job(session):
    from caliper import jobs

    jobs.HANDLERS["test.noop"] = lambda s, p: None
    jid = jobs.enqueue(session, "test.noop", {"options": {"turbo": True}})
    for _ in range(jobs.MAX_ATTEMPTS):
        jobs.run_one(session, ["test.noop"])
    info = jobs.get(session, jid)
    assert info["status"] == "failed" and "turbo" in info["error"]


# ── Read policy (replaces D59's open reads): a token, and access to the workspace ──


@pytest.fixture
def two_workspaces(db_engine):
    """Workspaces A and B, each with an approver, a viewer-only stranger and an agent."""
    from caliper.auth import issue
    from caliper.db import session_scope
    from caliper.demo_seed import reset, seed

    a, b = f"ws_a_{uuid.uuid4().hex[:6]}", f"ws_b_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        seed(s, a)
        seed(s, b)
        tokens = {
            "a_owner": issue(s, Actor(kind="user", id="owner@example.com"), "test", workspace_id=a),
            "b_owner": issue(s, Actor(kind="user", id="owner@example.com"), "test", workspace_id=b),
            "a_agent": issue(s, Actor(kind="agent", id="reader"), "test", workspace_id=a),
            "legacy_agent": issue(s, Actor(kind="agent", id="old"), "test"),
            "outsider": issue(s, Actor(kind="user", id="nobody@example.com"), "test"),
        }
    yield a, b, tokens
    with session_scope(db_engine) as s:
        reset(s, a)
        reset(s, b)


READS = [
    "/channels/roi",
    "/channels/roi/changes",
    "/data-health",
    "/readiness",
    "/runs",
    "/activity",
    "/settings",
    "/proposals",
]


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


def test_every_api_route_but_health_needs_a_token(two_workspaces):
    from caliper.api import app

    a, _, _ = two_workspaces
    c = TestClient(app)
    assert c.get("/api/health").status_code == 200
    for path in READS:
        r = c.get(f"/api/workspaces/{a}{path}")
        assert r.status_code == 401, path
        assert r.json()["errors"][0]["code"] == "E_UNAUTHENTICATED"
    assert c.get("/api/runs/anything").status_code == 401
    # Every route in the app is covered: none is left open by accident.
    open_routes = {r.path for r in app.routes if getattr(r, "methods", None) and "GET" in r.methods}
    for path in open_routes - {
        "/api/health",
        "/openapi.json",
        "/docs",
        "/redoc",
        "/docs/oauth2-redirect",
    }:
        probe = path.replace("{ws}", a).replace("{run_id}", "x").replace("{pid}", "x")
        assert c.get(probe).status_code == 401, path


def test_a_token_for_workspace_a_cant_read_workspace_b(two_workspaces):
    from caliper.api import app

    a, b, tok = two_workspaces
    c = TestClient(app)
    for path in READS:
        ok = c.get(f"/api/workspaces/{a}{path}", headers=_h(tok["a_owner"]))
        assert ok.status_code == 200, (path, ok.text)
        for who in ("a_owner", "a_agent", "outsider", "legacy_agent"):
            r = c.get(f"/api/workspaces/{b}{path}", headers=_h(tok[who]))
            assert r.status_code == 404, (who, path, r.text)
            assert r.json()["errors"][0]["code"] == "E_WORKSPACE_NOT_FOUND"
            assert "owner@example.com" not in r.text
    # Runs and proposals by id, too.
    b_run = c.get(f"/api/workspaces/{b}/runs", headers=_h(tok["b_owner"])).json()["data"][0]
    assert c.get(f"/api/runs/{b_run['run_id']}", headers=_h(tok["b_owner"])).status_code == 200
    r = c.get(f"/api/runs/{b_run['run_id']}", headers=_h(tok["a_owner"]))
    assert r.status_code == 404 and r.json()["errors"][0]["code"] == "E_RUN_NOT_FOUND"


def test_agents_read_only_the_workspace_their_token_was_issued_for(two_workspaces):
    from caliper.api import app

    a, b, tok = two_workspaces
    c = TestClient(app)
    r = c.get(f"/api/workspaces/{a}/proposals", headers=_h(tok["a_agent"]))
    assert r.status_code == 200 and len(r.json()["data"]) == 5
    me = c.get("/api/whoami", headers=_h(tok["a_agent"])).json()["data"]
    assert me["workspaces"] == [{"workspace_id": a, "name": "Larder & Co (demo)", "role": "agent"}]
    # An agent token issued before tokens were scoped reads nothing.
    r = c.get(f"/api/workspaces/{a}/proposals", headers=_h(tok["legacy_agent"]))
    assert r.status_code == 404
    assert c.get("/api/whoami", headers=_h(tok["legacy_agent"])).json()["data"]["workspaces"] == []


def test_a_person_token_scoped_to_a_doesnt_reach_b_where_they_also_have_a_role(two_workspaces):
    """owner@example.com is an approver in both. A's admin issued a token for them in A:
    it must not approve in B (the impersonation the per-workspace token closes)."""
    from caliper.api import app

    a, b, tok = two_workspaces
    c = TestClient(app)
    me = c.get("/api/whoami", headers=_h(tok["a_owner"])).json()["data"]
    assert [w["workspace_id"] for w in me["workspaces"]] == [a]
    pending = c.get(f"/api/workspaces/{b}/proposals?status=pending", headers=_h(tok["b_owner"]))
    pid = pending.json()["data"][0]["id"]
    r = c.get(f"/api/proposals/{pid}", headers=_h(tok["a_owner"]))
    assert r.status_code == 404 and r.json()["errors"][0]["code"] == "E_PROPOSAL_NOT_FOUND"
    r = c.get(f"/api/proposals/{pid}", headers=_h(tok["b_owner"]))
    assert r.status_code == 200 and r.json()["data"]["workspace_id"] == b
    for verb in ("approve", "reject"):
        r = c.post(f"/api/proposals/{pid}/{verb}", params={"note": "x"}, headers=_h(tok["a_owner"]))
        assert r.status_code == 404 and r.json()["errors"][0]["code"] == "E_PROPOSAL_NOT_FOUND"
    r = c.post(f"/api/proposals/{pid}/approve", params={"note": "ok"}, headers=_h(tok["b_owner"]))
    assert r.status_code == 200 and r.json()["data"]["status"] == "approved"


def _latest_fit(ws):
    from caliper.db import session_scope
    from caliper.queries import latest_fit

    with session_scope() as s:
        return latest_fit(s, ws).id


def test_agents_cant_propose_outside_their_workspace(two_workspaces):
    from caliper.api import app

    a, b, tok = two_workspaces
    body = {
        "payload": {
            "type": "budget_change",
            "effective_from": (date.today() + timedelta(days=30)).isoformat(),
            "changes": [{"channel": "tv", "current_daily": 3000, "proposed_daily": 3100}],
        },
        "reason": "t",
        "evidence_run_ids": [_latest_fit(a)],
    }
    c = TestClient(app)
    r = c.post(f"/api/workspaces/{b}/proposals", json=body, headers=_h(tok["a_agent"]))
    assert r.status_code == 404 and r.json()["errors"][0]["code"] == "E_WORKSPACE_NOT_FOUND"
    r = c.post(f"/api/workspaces/{a}/proposals", json=body, headers=_h(tok["a_agent"]))
    assert r.status_code == 200, r.text


def test_mcp_reads_need_an_agent_token_for_that_workspace(two_workspaces, monkeypatch):
    import asyncio

    from caliper.mcp import server

    a, b, tok = two_workspaces

    def call(name, args):
        return asyncio.run(server.call_tool(name, args)).structured_content

    monkeypatch.delenv("CALIPER_TOKEN", raising=False)
    for tool in ("channel_roi", "data_health", "what_changed", "proposal_status"):
        env = call(tool, {"workspace": a})
        assert env["ok"] is False and env["errors"][0]["code"] == "E_UNAUTHENTICATED", tool
    monkeypatch.setenv("CALIPER_TOKEN", tok["a_agent"])
    for tool in ("channel_roi", "data_health", "what_changed", "proposal_status"):
        assert call(tool, {"workspace": a})["ok"], tool
        env = call(tool, {"workspace": b})
        assert env["ok"] is False and env["errors"][0]["code"] == "E_WORKSPACE_NOT_FOUND", tool


def test_issuing_a_token_is_audited_without_the_secret(db_engine):
    import json

    from typer.testing import CliRunner

    from caliper.cli.main import app
    from caliper.db import session_scope
    from caliper.db.models import AuditLog
    from caliper.demo_seed import reset

    ws = f"ws_tok_{uuid.uuid4().hex[:6]}"
    run = lambda *a: json.loads(CliRunner().invoke(app, [*a, "--json"]).stdout)  # noqa: E731
    try:
        admin = run("workspace", "create", ws, "--admin", "admin@example.com")["data"][
            "admin_token"
        ]
        agent = run("auth", "token", "--for", "agent:bot", "-w", ws, "--token", admin)["data"][
            "token"
        ]
        with session_scope(db_engine) as s:
            rows = s.query(AuditLog).filter(AuditLog.workspace_id == ws).all()
            issued = [r for r in rows if r.action == "auth.token.issue"]
            assert {r.target for r in issued} == {"user:admin@example.com", "agent:bot"}
            dumped = json.dumps([[r.target, r.reason, r.payload] for r in rows])
            assert admin not in dumped and agent not in dumped
            assert all(r.payload.get("token_id", "").startswith("tok_") for r in issued)
        events = run("audit", "list", "-w", ws)["data"]
        assert {e["action"] for e in events} >= {"workspace.create", "auth.token.issue"}
    finally:
        with session_scope(db_engine) as s:
            reset(s, ws)


def test_workspace_commands_honour_caliper_workspace(monkeypatch):
    """Every command that takes a workspace reads CALIPER_WORKSPACE when -w isn't given."""
    import typing

    import typer

    from caliper.cli import main

    groups = [main.app] + [g.typer_instance for g in main.app.registered_groups]
    missing, checked = [], 0
    for g in groups:
        for cmd in g.registered_commands:
            hints = typing.get_type_hints(cmd.callback, include_extras=True)
            for name, hint in hints.items():
                if name != "workspace":
                    continue
                checked += 1
                info = next(
                    (
                        m
                        for m in getattr(hint, "__metadata__", ())
                        if isinstance(m, typer.models.OptionInfo)
                    ),
                    None,
                )
                if info is None or info.envvar != "CALIPER_WORKSPACE":
                    missing.append(cmd.callback.__name__)
    assert checked > 5 and missing == []
    assert "workspace" in typing.get_type_hints(main.plan)


# ── Loaded data and data health belong to one workspace (D100, D113) ──


def _cli(*args):
    import json

    from typer.testing import CliRunner

    from caliper.cli.main import app

    res = CliRunner().invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


def _dataset(tmp_path, name="d"):
    """data_kit's dataset with two warts: Texas's KPI unobserved for its last 3 days,
    and 50 of Meta's spend in UNKNOWN."""
    from data_kit import DAYS, base, day, write

    m, t = base()
    for r in t["kpi_daily"]:
        if r["geo_id"] == "US-TX" and r["date"] >= day(DAYS - 3):
            r["observed"] = False
    t["media_daily"].append(
        {"date": day(0), "geo_id": "UNKNOWN", "channel_id": "meta", "spend": 50.0,
         "impressions": 5000.0, "clicks": 50.0}
    )  # fmt: skip
    return write(tmp_path / name, m, t)


@pytest.fixture
def loaded(two_workspaces, tmp_path, monkeypatch):
    """Workspace A has loaded data; B hasn't."""
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    a, b, tok = two_workspaces
    code, env = _cli("data", "load", "-w", a, str(_dataset(tmp_path)))
    assert code == 0 and env["ok"], env["errors"]
    return a, b, tok, env["data"]


def test_data_health_reads_the_workspaces_newest_load(loaded):
    import json

    from data_kit import DAYS, day

    from caliper.api import app

    a, _, tok, load = loaded
    r = TestClient(app).get(f"/api/workspaces/{a}/data-health", headers=_h(tok["a_owner"]))
    assert r.status_code == 200, r.text
    h = r.json()["data"]
    assert h["loaded"] is True and h["workspace_id"] == a
    assert h["load"]["run_id"] == load["run_id"] and h["load"]["snapshot_id"] == load["snapshot_id"]
    assert h["load"]["snapshot_available"] is True
    assert datetime.fromisoformat(h["load"]["loaded_at"]).tzinfo is not None
    assert h["brand"] == "Test brand" and h["kpi"] == {"name": "revenue", "is_revenue": True}
    # The range the company vouched for, from dataset.yaml.
    assert h["complete"] == {"start": day(0).isoformat(), "end": day(DAYS - 1).isoformat()}
    # The other geos still report on the last day, so that's the last observed KPI day...
    assert h["last_observed_kpi_day"] == day(DAYS - 1).isoformat()
    # ...but 3 of the 3 x 42 geo-days are unobserved.
    assert h["kpi_observed_share"] == pytest.approx(1 - 3 / (3 * DAYS))
    assert h["geos"] == 3
    ch = {c["channel_id"]: c for c in h["channels"]}
    assert set(ch) == {"meta", "tv"}
    assert ch["meta"]["spend"] - ch["meta"]["spend_in_geos"] == pytest.approx(50.0)
    assert ch["meta"]["geo_coverage"] == pytest.approx(1 - 50.0 / ch["meta"]["spend"])
    assert ch["tv"]["geo_coverage"] == 1.0  # NATIONAL is spread across the geos
    assert ch["meta"]["first_spend_day"] == day(0).isoformat()
    assert ch["meta"]["last_spend_day"] == day(DAYS - 1).isoformat()
    # The validator's warnings, in its own words, without example rows.
    warned = {w["code"]: w for w in h["warnings"]}
    assert {"W_DATA_KPI_UNOBSERVED", "W_DATA_UNKNOWN_GEO_SPEND"} <= set(warned)
    assert all(w["message"] and w["hint"] and "examples" not in w for w in h["warnings"])
    assert '"None"' not in json.dumps(h)


def test_a_workspace_without_a_load_has_no_data_even_when_another_has(loaded):
    from caliper.api import app

    a, b, tok, load = loaded
    c = TestClient(app)
    h = c.get(f"/api/workspaces/{b}/data-health", headers=_h(tok["b_owner"])).json()["data"]
    assert h["loaded"] is False and h["channels"] == [] and h["load"] is None
    r = c.get(f"/api/workspaces/{b}/data-health", headers=_h(tok["a_owner"]))
    assert r.status_code == 404  # and A's token can't ask about B at all
    # B's readiness is B's saved report, never computed from A's data.
    rd = c.get(f"/api/workspaces/{b}/readiness", headers=_h(tok["b_owner"])).json()
    assert rd["data"]["source"] != "live"


def test_cli_analyses_see_only_their_workspaces_loads(loaded):
    a, b, _, load = loaded
    snap = load["snapshot_id"]
    code, env = _cli("readiness", "-w", a)
    assert code == 0 and env["data"]["data_snapshot_id"] == snap
    # B can't use A's snapshot, by default or by id.
    code, env = _cli("readiness", "-w", b)
    assert code == 1 and env["errors"][0]["code"] == "E_NO_DATA"
    code, env = _cli("readiness", "-w", b, "--snapshot", snap)
    assert code == 1 and env["errors"][0]["code"] == "E_SNAPSHOT_NOT_FOUND"
    code, env = _cli("doctor", "-w", b)
    assert env["data"]["geo_coverage"] == {
        "ok": True,
        "workspace_id": b,
        "loaded": False,
        "channels": {},
    }


def test_the_same_files_loaded_in_two_workspaces_are_each_ones_data(loaded, tmp_path):
    """Snapshots are content-addressed: B loading the same files gets the same snapshot,
    and then it's B's data too, through B's own load."""
    a, b, _, load = loaded
    code, env = _cli("data", "load", "-w", b, str(_dataset(tmp_path, "again")))
    assert code == 0 and env["data"]["snapshot_id"] == load["snapshot_id"]
    code, env = _cli("readiness", "-w", b, "--snapshot", load["snapshot_id"])
    assert code == 0, env


def test_a_load_must_name_an_existing_workspace(tmp_path, monkeypatch, db_engine):
    from typer.testing import CliRunner

    from caliper.cli.main import app

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    monkeypatch.delenv("CALIPER_WORKSPACE", raising=False)
    src = str(_dataset(tmp_path))
    res = CliRunner().invoke(app, ["data", "load", src, "--json"])
    assert res.exit_code == 2  # a usage error: the option is required (Rich's box may truncate it)
    import typer

    cmd = typer.main.get_command(app).commands["data"].commands["load"]
    assert [p.name for p in cmd.params if p.required] == ["source", "workspace"]
    code, env = _cli("data", "load", "-w", "ws_never_created", src)
    assert code == 1 and env["errors"][0]["code"] == "E_WORKSPACE_NOT_FOUND"
    monkeypatch.setenv("CALIPER_WORKSPACE", "ws_never_created")
    res = CliRunner().invoke(app, ["data", "load", src, "--json"])
    assert res.exit_code == 1 and "E_WORKSPACE_NOT_FOUND" in res.stdout


def test_naive_timestamps_leave_the_api_as_utc():
    """Naive UTC (the old `_loaded_at`) read as local time in the browser, hours off."""
    from caliper import queries

    assert queries._iso(datetime(2026, 10, 2, 3, 4, 5)) == "2026-10-02T03:04:05+00:00"
    assert queries._iso(date(2026, 10, 2)) == "2026-10-02"
    assert queries._iso(None) is None

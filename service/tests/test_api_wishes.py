"""The web app's API wishes: Answer.channel, data health nulls and scoping, coherent
trust caveats, decision notes on proposals, whoami, and ROI changes between fits."""

import asyncio
import importlib.util
import json
import os
import uuid
from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from service_testkit import agent_token, member_client
from sqlalchemy import text

pytestmark = pytest.mark.db


@pytest.fixture
def demo_ws(db_engine):
    from caliper.db import session_scope
    from caliper.demo_seed import reset, seed

    wid = f"ws_wish_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        out = seed(s, wid)
    yield wid, out
    with session_scope(db_engine) as s:
        reset(s, wid)


@pytest.fixture
def client(request, monkeypatch):
    """The API as the demo workspace's approver, and MCP as an agent granted it. Every
    route but /api/health needs a token with access to the workspace (D100)."""
    from caliper.api import app

    if "demo_ws" not in request.fixturenames:
        return TestClient(app)
    wid = request.getfixturevalue("demo_ws")[0]
    monkeypatch.setenv("CALIPER_TOKEN", agent_token(wid))
    return member_client(wid)


def _mcp(name, args):
    from caliper.mcp import server

    return asyncio.run(server.call_tool(name, args)).structured_content


# ── 1. Answer.channel ──


def test_answers_carry_their_channel(demo_ws, client):
    from caliper.demo_seed import LATEST

    wid, _ = demo_ws
    roi = client.get(f"/api/workspaces/{wid}/channels/roi").json()["data"]
    assert sorted(a["channel"] for a in roi) == sorted(LATEST)
    for a in roi:
        assert a["question"] == f"What is {a['channel']}'s return on ad spend?"
    one = client.get(f"/api/workspaces/{wid}/channels/roi", params={"channel": "meta"}).json()
    assert [a["channel"] for a in one["data"]] == ["meta"]
    mcp = _mcp("channel_roi", {"workspace": wid})["data"]
    assert {a["channel"] for a in mcp} == set(LATEST)


def test_answer_schema_has_channel():
    from caliper.contracts import Answer

    props = Answer.model_json_schema()["properties"]
    assert "channel" in props
    assert Answer(question="q", unit="u", estimate=None, decision_ready=False).channel is None


# ── 3. Decision-ready and not graded yet don't contradict each other ──


def test_decision_ready_answers_say_not_graded_without_contradiction(demo_ws, client):
    from caliper.queries import NOT_GRADED_YET

    wid, _ = demo_ws
    roi = client.get(f"/api/workspaces/{wid}/channels/roi").json()["data"]
    from caliper.interval_calibration import OPTIMISTIC

    raw_ready = [a for a in roi if a["raw_decision_ready"]]
    assert raw_ready, "the demo has channels whose own interval clears break-even"
    for a in roi:
        assert a["trust_grade"] is None
        # Every caveat stays on the answer; the not-graded one is on all of them.
        assert NOT_GRADED_YET in a["caveats"]
        if a["decision_ready"]:
            assert not any("decision-ready" in c for c in a["caveats"]), a["caveats"]
    for a in raw_ready:
        # the raw interval clears, the calibrated one (D309) doesn't: the answer says so
        assert a["decision_ready"] or OPTIMISTIC in a["caveats"], a


def test_unconverged_fit_is_never_decision_ready_and_says_why(session, workspace):
    from caliper import queries
    from caliper.demo_seed import _fit

    run_id = _fit(
        session,
        workspace,
        {"meta": (2.0, 1.5, 2.5)},
        data_through=date(2026, 9, 30),
        created_at=datetime.now(UTC),
        reason="unconverged",
    )
    from caliper.db.models import Run

    run = session.get(Run, run_id)
    run.diagnostics = {**(run.diagnostics or {}), "converged": False}
    session.flush()
    [a] = queries.channel_roi(session, workspace)
    assert a.decision_ready is False
    assert a.caveats == [queries.NOT_CONVERGED, queries.NOT_GRADED_YET]


# ── 2. data_health: scoped to a workspace (its content: test_review_m2, D100) ──


def test_data_health_is_workspace_scoped(demo_ws, client):
    wid, _ = demo_ws
    r = client.get(f"/api/workspaces/{wid}/data-health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["data"]["workspace_id"] == wid
    assert '"None"' not in r.text
    missing = client.get("/api/workspaces/nope_nope/data-health")
    assert missing.status_code == 404
    assert missing.json()["errors"][0]["code"] == "E_WORKSPACE_NOT_FOUND"
    # The unscoped route is gone.
    assert client.get("/api/data-health").status_code == 404
    assert _mcp("data_health", {"workspace": wid})["data"]["workspace_id"] == wid
    env = _mcp("data_health", {"workspace": "nope_nope"})
    assert env["ok"] is False and env["errors"][0]["code"] == "E_WORKSPACE_NOT_FOUND"


# ── 4. Decision note and decider on ProposalOut ──


def test_proposals_carry_decider_and_note(demo_ws, client):
    from caliper.auth import issue
    from caliper.contracts import Actor
    from caliper.demo_seed import APPROVER

    wid, _ = demo_ws
    props = client.get(f"/api/workspaces/{wid}/proposals").json()["data"]
    events = client.get(f"/api/workspaces/{wid}/activity", params={"limit": 100}).json()["data"]
    notes = {
        e["target"]: e["reason"]
        for e in events
        if e["action"] in ("proposal.approve", "proposal.reject")
    }
    decided = [p for p in props if p["status"] in ("approved", "rejected")]
    assert len(decided) == 2
    for p in decided:
        assert p["decided_by"] == f"user:{APPROVER}"
        assert p["decision_note"] and p["decision_note"] == notes[p["id"]]
    for p in props:
        if p["status"] == "pending":
            assert p["decided_by"] is None and p["decision_note"] is None

    from caliper.db import session_scope

    with session_scope() as s:
        token = issue(s, Actor(kind="user", id=APPROVER), "test")
    pending = [p for p in props if p["status"] == "pending"]
    r = client.post(
        f"/api/proposals/{pending[0]['id']}/reject",
        params={"note": "Wait for the next model run"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200, r.text
    out = r.json()["data"]
    assert out["status"] == "rejected"
    assert out["decided_by"] == f"user:{APPROVER}"
    assert out["decision_note"] == "Wait for the next model run"


def test_migration_backfills_decider_and_note(demo_ws, session):
    from caliper.db import MIGRATIONS_DIR

    path = MIGRATIONS_DIR / "versions" / "0004_proposal_decision_fields.py"
    spec = importlib.util.spec_from_file_location("m0004", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    wid, _ = demo_ws
    before = session.execute(
        text(
            "select id, decided_by, decision_note from app.proposals "
            "where workspace_id = :w and decided_by is not null order by id"
        ),
        {"w": wid},
    ).all()
    assert len(before) == 2
    session.execute(
        text(
            "update app.proposals set decided_by = null, decision_note = null where workspace_id = :w"
        ),
        {"w": wid},
    )
    # A legacy row approved and later expired keeps its approver and note.
    session.execute(
        text(
            "update app.proposals set status = 'expired' "
            "where workspace_id = :w and status = 'approved'"
        ),
        {"w": wid},
    )
    session.execute(text(m.BACKFILL_DECIDED_BY))
    session.execute(text(m.BACKFILL_NOTE))
    after = session.execute(
        text(
            "select id, decided_by, decision_note from app.proposals "
            "where workspace_id = :w and decided_by is not null order by id"
        ),
        {"w": wid},
    ).all()
    assert after == before


# ── 5. whoami ──


def test_whoami_resolves_token_to_actor_and_roles(demo_ws, client):
    from caliper.auth import issue
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.demo_seed import APPROVER, reset
    from caliper.workspaces import ensure_workspace, grant

    wid, _ = demo_ws
    me = f"whoami-{uuid.uuid4().hex[:6]}@example.com"
    other_ws = f"ws_other_{uuid.uuid4().hex[:6]}"
    unrelated_ws = f"ws_unrel_{uuid.uuid4().hex[:6]}"
    with session_scope() as s:
        ensure_workspace(s, other_ws, name="Other brand")
        ensure_workspace(s, unrelated_ws, name="Unrelated brand")
        grant(s, wid, me, "viewer")
        grant(s, other_ws, me, "admin")
        # Unrelated people and a workspace this user isn't in.
        grant(s, other_ws, "someone-else@example.com", "approver")
        grant(s, unrelated_ws, "stranger@example.com", "admin")
        token = issue(s, Actor(kind="user", id=me), "test")
        approver = issue(s, Actor(kind="user", id=APPROVER), "test")
        agent = issue(s, Actor(kind="agent", id="whoami-test"), "test")
        # An agent whose id is a member's email has no roles: roles belong to people.
        lookalike = issue(s, Actor(kind="agent", id=me), "test")
    try:
        for path in ("/api/whoami", "/v1/whoami"):
            r = client.get(path, headers={"Authorization": f"Bearer {token}"})
            assert r.status_code == 200, r.text
            data = r.json()["data"]
            assert data["actor"] == {"kind": "user", "id": me}
            assert data["workspaces"] == sorted(
                [
                    {"workspace_id": wid, "name": "Larder & Co (demo)", "role": "viewer"},
                    {"workspace_id": other_ws, "name": "Other brand", "role": "admin"},
                ],
                key=lambda w: w["workspace_id"],
            )
        r = client.get("/api/whoami", headers={"Authorization": f"Bearer {approver}"})
        assert {"workspace_id": wid, "name": "Larder & Co (demo)", "role": "approver"} in r.json()[
            "data"
        ]["workspaces"]
        r = client.get("/api/whoami", headers={"Authorization": f"Bearer {agent}"})
        assert r.json()["data"] == {
            "actor": {"kind": "agent", "id": "whoami-test"},
            "workspaces": [],
        }
        r = client.get("/api/whoami", headers={"Authorization": f"Bearer {lookalike}"})
        assert r.json()["data"] == {"actor": {"kind": "agent", "id": me}, "workspaces": []}
    finally:
        with session_scope() as s:
            from caliper.db.models import Membership

            s.query(Membership).filter(Membership.user_id == me).delete()
            reset(s, other_ws)
            reset(s, unrelated_ws)
    from caliper.api import app

    for headers in ({}, {"Authorization": "Bearer crf_not_a_token"}):
        r = TestClient(app).get("/v1/whoami", headers=headers)
        assert r.status_code == 401
        assert r.json()["errors"][0]["code"] == "E_UNAUTHENTICATED"


def test_cli_auth_whoami(demo_ws):
    from typer.testing import CliRunner

    from caliper.auth import issue
    from caliper.cli.main import app
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.demo_seed import APPROVER

    wid, _ = demo_ws
    with session_scope() as s:
        token = issue(s, Actor(kind="user", id=APPROVER), "test")
    runner = CliRunner()
    res = runner.invoke(app, ["auth", "whoami", "--token", token, "--json"])
    assert res.exit_code == 0, res.stdout
    env = json.loads(res.stdout)
    assert env["data"]["actor"]["id"] == APPROVER
    assert any(
        w["workspace_id"] == wid and w["role"] == "approver" for w in env["data"]["workspaces"]
    )
    res = runner.invoke(app, ["auth", "whoami", "--token", "crf_nope", "--json"])
    assert res.exit_code == 1
    assert json.loads(res.stdout)["errors"][0]["code"] == "E_UNAUTHENTICATED"


# ── 6. What changed in ROI between comparable fits ──


def _spec(kpi="revenue", channels=("meta", "tv"), seed=0):
    from caliper.contracts import ModelSpec

    return ModelSpec.model_validate(
        {
            "kpi": kpi,
            "channels": [{"name": c, "spend_column": f"{c}_spend"} for c in channels],
            "sampler": {"seed": seed},
        }
    )


def _reference_fit(session, ws, created_at, *, spec, dataset, data_through, roi=2.0):
    """A fit recorded the way the reference-engine adapters record one (spec + dataset ref)."""
    from caliper.contracts import (
        Actor,
        Diagnostics,
        EngineInfo,
        Estimate,
        RunKind,
        RunResult,
        RunStatus,
    )
    from caliper.manifest import build_manifest, result_hash
    from caliper.runs.store import save_result

    m = build_manifest(
        RunKind.FIT,
        EngineInfo(name="meridian", version="1.2", implementation="python"),
        Actor(kind="system", id="test"),
        spec=spec,
        params={
            "dataset": dataset,
            "dataset_hash": f"h{data_through}",
            "data_from": "2025-01-01",
            "data_through": data_through,
        },
    )
    m.status, m.created_at = RunStatus.SUCCEEDED, created_at
    est = [
        Estimate(channel=c.name, metric="roi", estimate=roi, ci_low=roi - 0.5, ci_high=roi + 0.5)
        for c in spec.channels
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


SAMPLE = {"source": "meridian-sample", "n_geos": 10, "n_periods": 52}


def test_roi_changes_between_latest_comparable_fits(demo_ws, client):
    from caliper.demo_seed import LATEST, PREVIOUS

    wid, out = demo_ws
    r = client.get(f"/api/workspaces/{wid}/channels/roi/changes")
    assert r.status_code == 200
    env = r.json()
    assert env["ok"] and env["warnings"] == []
    d = env["data"]
    assert d["status"] == "compared" and d["reason"] is None
    assert (
        d["before"]["run_id"] == out["previous_fit"] and d["after"]["run_id"] == out["latest_fit"]
    )
    for side in ("before", "after"):
        assert d[side]["kpi"] == "revenue" and d[side]["engine"] == "demo"
        assert d[side]["data_from"] < d[side]["data_through"]
    assert d["before"]["data_through"] < d["after"]["data_through"]
    assert [c["channel"] for c in d["channels"]] == sorted(LATEST)
    for c in d["channels"]:
        for side, src, run in (
            ("before", PREVIOUS, out["previous_fit"]),
            ("after", LATEST, out["latest_fit"]),
        ):
            est, lo, hi = src[c["channel"]]
            a = c[side]
            assert (a["estimate"], a["ci_low"], a["ci_high"]) == (est, lo, hi)
            raw = lo > 1.0 or hi < 1.0  # the demo's fits converged; D191 on the raw interval
            ready = a["calibrated_interval"]["decision_ready"]  # D309: the calibrated one
            assert a["raw_decision_ready"] is raw and a["decision_interval"] == "calibrated"
            assert a["decision_ready"] is ready and a["channel"] == c["channel"]
            assert a["decision_ready_reason"].startswith("Decision-ready" if ready else "Not")
            assert a["model_version"] == run and a["caveats"]
    mcp = _mcp("what_changed", {"workspace": wid})
    assert mcp["ok"] and mcp["data"] == d


def test_roi_changes_skips_fits_that_arent_comparable(session, workspace):
    """A KPI change, a spec change and an unrelated dataset each sit between a data
    refresh and the latest fit; only the refresh is compared."""
    from caliper import queries

    now = datetime.now(UTC)
    t = lambda days: now - timedelta(days=days)  # noqa: E731
    spec = _spec()
    refresh = _reference_fit(
        session, workspace, t(4), spec=spec, dataset=SAMPLE, data_through="2026-09-01", roi=1.5
    )
    _reference_fit(  # KPI change
        session,
        workspace,
        t(3),
        spec=_spec(kpi="orders"),
        dataset=SAMPLE,
        data_through="2026-09-05",
    )
    _reference_fit(  # spec change: another channel
        session,
        workspace,
        t(2),
        spec=_spec(channels=("meta", "tv", "tiktok")),
        dataset=SAMPLE,
        data_through="2026-09-06",
    )
    _reference_fit(  # unrelated dataset
        session,
        workspace,
        t(1),
        spec=spec,
        dataset={"source": "npz", "path": "/data/other-brand.npz"},
        data_through="2026-09-07",
    )
    latest = _reference_fit(
        session, workspace, t(0), spec=spec, dataset=SAMPLE, data_through="2026-09-08", roi=2.5
    )
    out = queries.roi_changes(session, workspace)
    assert out.status == "compared"
    assert (out.before.run_id, out.after.run_id) == (refresh, latest)
    assert out.before.spec_hash == out.after.spec_hash == spec.spec_hash()
    assert str(out.before.data_through) == "2026-09-01"
    assert str(out.after.data_through) == "2026-09-08"
    assert {c.channel: (c.before.estimate, c.after.estimate) for c in out.channels} == {
        "meta": (1.5, 2.5),
        "tv": (1.5, 2.5),
    }


@pytest.mark.parametrize(
    "older, why",
    [
        ({"spec": _spec(kpi="orders")}, "a different KPI (orders, now revenue)"),
        ({"spec": _spec(channels=("meta",))}, "a different model specification"),
        ({"dataset": {"source": "npz", "path": "/x.npz"}}, "a different dataset"),
    ],
)
def test_roi_changes_not_comparable_explains_why(session, workspace, older, why):
    from caliper import queries

    now = datetime.now(UTC)
    _reference_fit(
        session,
        workspace,
        now - timedelta(days=1),
        spec=older.get("spec", _spec()),
        dataset=older.get("dataset", SAMPLE),
        data_through="2026-09-01",
    )
    latest = _reference_fit(
        session, workspace, now, spec=_spec(), dataset=SAMPLE, data_through="2026-09-08"
    )
    out = queries.roi_changes(session, workspace)
    assert out.status == "not_comparable" and out.channels == [] and out.before is None
    assert out.after.run_id == latest
    assert why in out.reason
    warnings, steps = queries.roi_changes_guidance(out)
    assert warnings[0].code == "W_NOT_COMPARABLE" and warnings[0].message == out.reason
    assert steps


def test_roi_changes_with_fewer_than_two_fits(db_engine, client):
    from caliper.db import session_scope
    from caliper.demo_seed import _fit, reset
    from caliper.workspaces import ensure_workspace

    wid = f"ws_onefit_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        ensure_workspace(s, wid)
    client = member_client(wid, role="viewer")
    try:
        r = client.get(f"/api/workspaces/{wid}/channels/roi/changes").json()
        assert r["ok"] and r["data"]["channels"] == [] and r["data"]["status"] == "no_fit"
        assert r["warnings"][0]["code"] == "W_NO_FIT" and r["next_steps"]
        with session_scope(db_engine) as s:
            _fit(
                s,
                wid,
                {"meta": (2.0, 1.5, 2.5)},
                data_through=date(2026, 9, 30),
                created_at=datetime.now(UTC) - timedelta(days=1),
                reason="first fit",
            )
        r = client.get(f"/api/workspaces/{wid}/channels/roi/changes").json()
        assert r["ok"] and r["data"]["channels"] == [] and r["data"]["status"] == "one_fit"
        assert r["data"]["after"]["run_id"] and r["data"]["before"] is None
        assert r["warnings"][0]["code"] == "W_ONE_FIT" and r["next_steps"]
        os.environ["CALIPER_TOKEN"] = agent_token(wid)
        try:
            env = _mcp("what_changed", {"workspace": wid})
        finally:
            os.environ.pop("CALIPER_TOKEN")
        assert env["ok"] and env["warnings"][0]["code"] == "W_ONE_FIT" and env["next_steps"]
        missing = client.get("/api/workspaces/nope_nope/channels/roi/changes")
        assert missing.status_code == 404
    finally:
        with session_scope(db_engine) as s:
            reset(s, wid)


def test_roi_changes_covers_channels_in_only_one_fit(session, workspace):
    from caliper import queries
    from caliper.demo_seed import _fit

    now = datetime.now(UTC)
    _fit(
        session,
        workspace,
        # decision-ready follows from the interval (D191): meta's spans break-even here
        {"meta": (2.0, 0.8, 3.2), "tv": (0.9, 0.2, 2.0)},
        data_through=date(2026, 9, 1),
        created_at=now - timedelta(days=7),
        reason="older",
    )
    _fit(
        session,
        workspace,
        {"meta": (2.2, 1.8, 2.6), "tiktok": (1.4, 0.3, 2.8)},
        data_through=date(2026, 9, 8),
        created_at=now,
        reason="newer",
    )
    out = queries.roi_changes(session, workspace)
    by = {c.channel: c for c in out.channels}
    assert set(by) == {"meta", "tiktok", "tv"}
    assert by["tv"].after is None and by["tv"].before.estimate == 0.9
    assert by["tiktok"].before is None and by["tiktok"].after.estimate == 1.4
    # the raw intervals: meta's spans break-even before, clears it after (D191)
    assert by["meta"].before.raw_decision_ready is False
    assert by["meta"].after.raw_decision_ready is True
    # decision-ready itself is the calibrated interval's (D309)
    for side in (by["meta"].before, by["meta"].after):
        assert side.decision_interval == "calibrated"
        assert side.decision_ready is side.calibrated_interval.decision_ready
    assert str(by["meta"].after.data_through) == "2026-09-08"

"""Routes the web app reads (readiness, runs, activity, settings) and the demo seed it's built on."""

import uuid

import pytest
from fastapi.testclient import TestClient
from service_testkit import member_client

pytestmark = pytest.mark.db


@pytest.fixture
def demo_ws(db_engine):
    from caliper.db import session_scope
    from caliper.demo_seed import reset, seed

    wid = f"ws_demo_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        out = seed(s, wid)
    yield wid, out
    with session_scope(db_engine) as s:
        reset(s, wid)


def test_seed_is_idempotent(demo_ws, db_engine):
    from caliper.db import session_scope
    from caliper.demo_seed import seed

    wid, first = demo_ws
    assert first["proposals_created"] == 5
    with session_scope(db_engine) as s:
        again = seed(s, wid)
    assert again["proposals_created"] == 0
    assert again["latest_fit"] == first["latest_fit"]


def test_roi_and_proposals_from_seed(demo_ws):
    wid, out = demo_ws
    c = member_client(wid)
    roi = c.get(f"/api/workspaces/{wid}/channels/roi").json()["data"]
    assert {a["question"] for a in roi} and all(a["ci_low"] < a["ci_high"] for a in roi)
    assert all(a["model_version"] == out["latest_fit"] for a in roi)
    # decision-ready is read from the calibrated interval (D309): the demo's invented fits
    # (engine "demo") get the widest widening, so none clears break-even, though the raw
    # intervals of Search and Meta do, and say so
    assert all(a["decision_interval"] == "calibrated" for a in roi)
    assert all(a["decision_ready"] is a["calibrated_interval"]["decision_ready"] for a in roi)
    assert {a["channel"] for a in roi if a["raw_decision_ready"]} == {"google_search", "meta"}
    statuses = sorted(p["status"] for p in c.get(f"/api/workspaces/{wid}/proposals").json()["data"])
    assert statuses == ["approved", "pending", "pending", "pending", "rejected"]


def test_readiness_falls_back_to_saved_report(demo_ws):
    wid, _ = demo_ws
    r = member_client(wid).get(f"/api/workspaces/{wid}/readiness").json()
    assert r["ok"]
    # The demo workspace has loaded no data, and no other workspace's load is its data.
    assert r["data"]["source"] != "live"
    assert r["warnings"][0]["code"] == "W_READINESS_SAVED"
    report = r["data"]["report"]
    assert {c["channel"] for c in report["channels"]} >= {"meta", "tiktok"}
    assert report["groups"][0]["channels"] == ["meta", "tiktok"]


def test_readiness_without_data_or_report_warns(db_engine):
    from caliper.db import session_scope
    from caliper.demo_seed import reset
    from caliper.workspaces import ensure_workspace

    wid = f"ws_none_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        ensure_workspace(s, wid)  # exists, but holds no data and no saved report
    try:
        r = member_client(wid, role="viewer").get(f"/api/workspaces/{wid}/readiness").json()
        assert r["ok"]
        if r["data"] is None:
            assert r["warnings"][0]["code"] == "W_NO_DATA"
    finally:
        with session_scope(db_engine) as s:
            reset(s, wid)


def test_runs_activity_and_settings(demo_ws):
    wid, out = demo_ws
    c = member_client(wid)
    runs = c.get(f"/api/workspaces/{wid}/runs", params={"kind": "fit"}).json()["data"]
    assert [r["run_id"] for r in runs] == [out["latest_fit"], out["previous_fit"]]
    assert runs[0]["reason"].startswith("Demo data")
    events = c.get(f"/api/workspaces/{wid}/activity").json()["data"]
    assert {e["action"] for e in events} >= {
        "proposal.create",
        "proposal.approve",
        "proposal.reject",
    }
    assert events == sorted(events, key=lambda e: e["ts"], reverse=True)
    s = c.get(f"/api/workspaces/{wid}/settings").json()["data"]
    assert {"email": "owner@example.com", "role": "approver"} in s["members"]
    assert {"email": "admin@example.com", "role": "admin"} in s["members"]
    assert s["caps"]["max_daily_change_pct_per_channel"] > 0
    missing = c.get("/api/workspaces/nope_nope/settings")
    assert missing.status_code == 404
    assert missing.json()["errors"][0]["code"] == "E_WORKSPACE_NOT_FOUND"


def test_run_detail_has_design_risk(demo_ws):
    wid, out = demo_ws
    c = member_client(wid)
    run = c.get(f"/api/runs/{out['design_run']}").json()["data"]
    assert run["kind"] == "design"
    risk = [o for o in run["outputs"] if o["metric"] == "revenue_at_risk_pct"]
    assert risk and risk[0]["ci_low"] < risk[0]["estimate"] < risk[0]["ci_high"]
    assert c.get("/api/runs/nope").status_code == 404


def test_seed_token_approves_through_the_api(demo_ws, db_engine, tmp_path):
    from caliper.api import app
    from caliper.db import session_scope
    from caliper.demo_seed import ensure_tokens, write_app_env

    wid, _ = demo_ws
    tokens_file, env = tmp_path / "tokens.env", tmp_path / ".env.local"
    env.write_text("CALIPER_API_TOKEN=crf_left_by_an_old_seed\nOTHER=1\n")
    with session_scope(db_engine) as s:
        tokens = ensure_tokens(s, tokens_file, wid)
        write_app_env(env, wid)
    with session_scope(db_engine) as s:
        assert ensure_tokens(s, tokens_file, wid) == tokens  # working tokens are kept
    token = tokens["OWNER_TOKEN"]
    # The app gets the workspace, never a token: people sign in with their own (D100).
    assert env.read_text() == f"OTHER=1\nCALIPER_WORKSPACE={wid}\n"
    c = TestClient(app)
    pending = c.get(
        f"/api/workspaces/{wid}/proposals",
        params={"status": "pending"},
        headers={"Authorization": f"Bearer {token}"},
    ).json()
    pid = pending["data"][0]["id"]
    assert c.post(f"/api/proposals/{pid}/approve").status_code == 401
    agent = {"Authorization": f"Bearer {tokens['AGENT_TOKEN']}"}
    r = c.post(f"/api/proposals/{pid}/approve", headers=agent)
    assert r.status_code == 403 and r.json()["errors"][0]["code"] == "H_APPROVAL_REQUIRED"
    r = c.post(
        f"/api/proposals/{pid}/approve",
        params={"note": "from the test"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["data"]["approved_by"] == "owner@example.com"

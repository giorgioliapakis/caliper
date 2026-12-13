import asyncio
import json
import uuid

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.db

PROPOSAL = {
    "payload": {
        "type": "budget_change",
        "effective_from": "2026-11-01",
        "changes": [{"channel": "meta", "current_daily": 100, "proposed_daily": 104}],
    },
    "reason": "test",
}


def _cite(body, fit):
    """The proposal citing `fit`: budget changes need a converged fit of the model (D190)."""
    return {**json.loads(json.dumps(body)), "evidence_run_ids": [fit]}


@pytest.fixture
def ws(db_engine):
    from datetime import date

    from caliper.auth import issue
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace, grant, set_budget

    wid = f"ws_api_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        ensure_workspace(s, wid)
        grant(s, wid, "boss@example.com", "approver")
        set_budget(s, wid, "meta", 100.0, date(2026, 1, 1), source="test")
        tokens = {
            "agent": issue(s, Actor(kind="agent", id="t"), "test", workspace_id=wid),
            "boss": issue(s, Actor(kind="user", id="boss@example.com"), "test", workspace_id=wid),
        }
    return wid, tokens


def _fit(wid):
    from fit_kit import record_fit

    from caliper.db import session_scope

    with session_scope() as s:
        return record_fit(s, wid)


def _auth(tok):
    return {"Authorization": f"Bearer {tok}"}


def test_api_propose_then_approve(ws):
    from caliper.api import app

    ws, tok = ws
    body = _cite(PROPOSAL, _fit(ws))
    c = TestClient(app)
    r = c.post(f"/api/workspaces/{ws}/proposals", json=body)
    assert r.status_code == 401
    # the old, spoofable header does nothing
    r = c.post(
        f"/api/workspaces/{ws}/proposals",
        json=body,
        headers={"X-Caliper-Actor": "user:boss@example.com"},
    )
    assert r.status_code == 401
    r = c.post(f"/api/workspaces/{ws}/proposals", json=body, headers=_auth(tok["agent"]))
    assert r.status_code == 200, r.text
    pid = r.json()["data"]["id"]
    r = c.post(f"/api/proposals/{pid}/approve", headers=_auth(tok["agent"]))
    assert r.status_code == 403 and r.json()["errors"][0]["code"] == "H_APPROVAL_REQUIRED"
    r = c.post(f"/api/proposals/{pid}/approve", headers=_auth(tok["boss"]))
    assert r.status_code == 200 and r.json()["data"]["status"] == "approved"
    bad = json.loads(json.dumps(body))
    bad["payload"]["changes"][0]["proposed_daily"] = 500
    r = c.post(f"/api/workspaces/{ws}/proposals", json=bad, headers=_auth(tok["agent"]))
    assert r.status_code == 400 and "E_CAP_CHANNEL_CHANGE" in [
        e["code"] for e in r.json()["errors"]
    ]


def test_api_roi_without_fit_warns(ws):
    from caliper.api import app

    ws, tok = ws
    r = TestClient(app).get(f"/api/workspaces/{ws}/channels/roi", headers=_auth(tok["boss"]))
    assert r.status_code == 200 and r.json()["warnings"][0]["code"] == "W_NO_FIT"


def _call(name, args):
    from caliper.mcp import server

    return asyncio.run(server.call_tool(name, args)).structured_content


def test_mcp_propose_cannot_approve_and_caps_apply(ws, monkeypatch):
    ws, tok = ws
    proposal = _cite(PROPOSAL, _fit(ws))
    monkeypatch.setenv("CALIPER_TOKEN", tok["boss"])  # a person's token is refused
    assert (
        _call("propose", {"proposal": proposal, "workspace": ws})["errors"][0]["code"]
        == "E_UNAUTHENTICATED"
    )
    monkeypatch.setenv("CALIPER_TOKEN", tok["agent"])
    env = _call("propose", {"proposal": proposal, "workspace": ws})
    assert env["ok"], env
    assert env["data"]["created_by"].startswith("agent:")
    assert env["data"]["evidence"][0]["converged"] is True
    bad = json.loads(json.dumps(proposal))
    bad["payload"]["changes"][0]["proposed_daily"] = 500
    env = _call("propose", {"proposal": bad, "workspace": ws})
    assert not env["ok"] and "E_CAP_CHANNEL_CHANGE" in [e["code"] for e in env["errors"]]
    env = _call("proposal_status", {"workspace": ws, "status": "pending"})
    assert len(env["data"]) == 1


def test_mcp_unbuilt_tools_say_so():
    env = _call("forecast", {})
    assert env["ok"] is False and env["errors"][0]["code"] == "E_NOT_AVAILABLE"

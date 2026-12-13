"""Helpers for service tests that call the API or MCP as a signed-in person or agent."""

from __future__ import annotations


def member_client(ws: str, email: str = "owner@example.com", role: str | None = None):
    """A TestClient for the API, signed in as `email` with a token issued for `ws`.
    Every route but /api/health needs a token and access to the workspace (D100);
    pass `role` to grant one first."""
    from fastapi.testclient import TestClient

    from caliper.api import app
    from caliper.auth import issue
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.workspaces import grant

    with session_scope() as s:
        if role:
            grant(s, ws, email, role)
        token = issue(s, Actor(kind="user", id=email), "test", workspace_id=ws)
    return TestClient(app, headers={"Authorization": f"Bearer {token}"})


def agent_token(ws: str, name: str = "test-agent") -> str:
    """An agent token issued for `ws` (how an admin grants an agent a workspace)."""
    from caliper.auth import issue
    from caliper.contracts import Actor
    from caliper.db import session_scope

    with session_scope() as s:
        return issue(s, Actor(kind="agent", id=name), "test", workspace_id=ws)

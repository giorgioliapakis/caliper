"""The API serves its OpenAPI schema (app/README.md says how to fetch it). The schema
routes describe routes, never data, so they need no token."""

from fastapi.testclient import TestClient

from caliper.api import app


def test_openapi_schema_is_served_without_a_token_and_lists_proposals():
    c = TestClient(app)
    r = c.get("/openapi.json")
    assert r.status_code == 200
    spec = r.json()
    assert spec["info"]["title"] == "Caliper"
    paths = spec["paths"]
    assert "get" in paths["/api/workspaces/{ws}/proposals"]
    assert "post" in paths["/api/workspaces/{ws}/proposals"]
    assert "post" in paths["/api/proposals/{pid}/approve"]
    assert "post" in paths["/api/proposals/{pid}/reject"]
    assert "/api/health" in paths


def test_interactive_docs_are_served():
    c = TestClient(app)
    assert c.get("/docs").status_code == 200
    assert c.get("/redoc").status_code == 200

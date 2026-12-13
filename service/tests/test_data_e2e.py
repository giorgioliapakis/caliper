"""End to end on the demo export: `caliper-sim export` -> `caliper data validate`
-> `caliper data load` -> `caliper readiness` -> `caliper plan`, each recorded
run replaying to the same result."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

pytestmark = pytest.mark.db

runner = CliRunner()
#: Loads go to a workspace of their own, so they don't become every workspace's data.
WS = "ws_contract_e2e"


@pytest.fixture
def ws(db_engine):  # noqa: ANN001, ANN201
    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace

    with session_scope() as s:
        ensure_workspace(s, WS, "Contract tests", SafetyCaps())
    return WS


def _cli(*args: str) -> tuple[int, dict]:
    from caliper.cli.main import app

    res = runner.invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)  # exactly one envelope


def test_demo_export_load_readiness_plan(tmp_path, db_engine, ws, monkeypatch) -> None:  # noqa: ANN001
    pytest.importorskip("_caliper_engine")
    from caliper_sim.serve import main as sim

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    demo = tmp_path / "demo" / "us_dtc"
    assert sim(["export", "--world", "us_dtc", "--n-days", "180", "--out", str(demo)]) == 0

    code, env = _cli("data", "validate", str(demo))
    assert code == 0 and env["ok"], env["errors"]
    warned = {w["code"] for w in env["warnings"]}
    assert {"W_DATA_KPI_UNOBSERVED", "W_DATA_UNKNOWN_GEO_SPEND"} <= warned

    code, env = _cli("data", "load", "-w", WS, str(demo))
    assert code == 0 and env["ok"], env["errors"]
    snap, load_run = env["data"]["snapshot_id"], env["data"]["run_id"]
    assert env["data"]["days"] == 180 and env["data"]["kpi_observed_share"] < 1
    assert f"caliper readiness -w {WS} --snapshot {snap}" in env["next_steps"]

    code, ready = _cli("readiness", "-w", WS, "--snapshot", snap)
    assert code == 0 and ready["ok"], ready["errors"]
    channels = {c["channel"]: c for c in ready["data"]["channels"]}
    assert set(channels) == {"google_search", "meta", "pinterest", "tiktok"}
    geo = {c["name"]: c for c in channels["meta"]["checks"]}["geo_coverage"]
    assert geo["value"] == pytest.approx(0.96, abs=1e-3)

    intake = tmp_path / "intake.yaml"
    intake.write_text(
        yaml.safe_dump(
            {
                "brand": "Northwind Goods",
                "business_model": "DTC",
                "regions": "US states",
                "kpis": [{"name": "revenue", "is_revenue": True, "source": "warehouse"}],
                "channels": [{"name": c} for c in channels],
            }
        )
    )
    code, plan = _cli("plan", "-w", WS, "--intake", str(intake), "--snapshot", snap, "--write")
    assert code == 0 and plan["ok"], plan["errors"]
    assert plan["data"]["data_snapshot_id"] == snap
    assert (tmp_path / "measurement-plan.md").is_file()

    # with no --snapshot, readiness runs on the newest load
    code, again = _cli("readiness", "-w", WS)
    assert code == 0 and again["data"]["data_snapshot_id"] == snap

    for run in (load_run, ready["data"]["run_id"], plan["data"]["run_id"]):
        code, out = _cli("replay", run)
        assert code == 0 and out["data"]["match"] is True, out

"""The CLI's trust model (D171): anyone who can reach the database with this checkout's
configuration is the operator, so local operator commands need no token. Every command
an agent uses to act (fit, propose, approve, apply, grant, caps, budgets, tokens, paid
refits) still needs a token, and refuses without one. Data loads and fits are audited."""

from __future__ import annotations

import json
import uuid

import pytest
from data_kit import base, write
from sqlalchemy import select
from typer.testing import CliRunner

from caliper.db.models import AuditLog

pytestmark = pytest.mark.db

#: Every CLI command that acts as someone, with arguments that would otherwise get past
#: argument parsing. Each must refuse with E_UNAUTHENTICATED when no token is given.
TOKEN_REQUIRED = [
    ("fit", ["fit", "--spec", "{spec}", "-w", "{ws}"]),
    ("proposals create", ["proposals", "create", "{proposal}", "-w", "{ws}"]),
    ("proposals create --dry-run", ["proposals", "create", "{proposal}", "-w", "{ws}", "--dry-run"]),
    ("proposals approve", ["proposals", "approve", "prop_missing"]),
    ("proposals reject", ["proposals", "reject", "prop_missing"]),
    ("proposals apply", ["proposals", "apply", "prop_missing"]),
    ("workspace grant", ["workspace", "grant", "x@example.com", "analyst", "-w", "{ws}"]),
    ("workspace caps --set", ["workspace", "caps", "-w", "{ws}", "--set", "{caps}"]),
    ("auth token", ["auth", "token", "--for", "agent:x", "-w", "{ws}"]),
    ("auth whoami", ["auth", "whoami"]),
    ("budgets set", ["budgets", "set", "meta", "1000", "--effective-from", "2026-01-01", "-w", "{ws}"]),
    # a reference run: --no-cache refits it on Modal; a plain replay with nothing stored
    # or cached would call Modal too
    ("replay --no-cache", ["replay", "{ref_run}", "--no-cache"]),
    ("replay (paid)", ["replay", "{ref_run}"]),
]  # fmt: skip


def _reference_run(workspace: str) -> str:
    """A recorded Meridian fit in the workspace on a real snapshot, with no stored result
    and nothing in the fit cache, so replaying it needs a paid call."""
    from datetime import date, timedelta

    import numpy as np

    from caliper import analyses
    from caliper.contracts import Actor, EngineInfo, ModelSpec, RunKind, RunResult, RunStatus
    from caliper.data.load import LOAD_ENGINE
    from caliper.datasets import freeze
    from caliper.db import session_scope
    from caliper.engines import MMMDataset, dataset_hash
    from caliper.manifest import build_manifest
    from caliper.runs.store import save_result

    rng = np.random.default_rng(0)
    spend = rng.gamma(2.0, 100.0, size=(3, 12, 1))
    data = MMMDataset(
        dates=[date(2024, 1, 1) + timedelta(weeks=i) for i in range(12)],
        geos=["g0", "g1", "g2"],
        channels=["meta"],
        kpi=1000 + spend.sum(axis=2) + rng.normal(0, 10, size=(3, 12)),
        spend=spend,
        population=np.array([1e4, 2e4, 3e4]),
        snapshot_id="trust",
    )
    spec = ModelSpec.model_validate(
        {"kpi": "revenue", "channels": [{"name": "meta", "spend_column": "meta"}]}
    )
    with session_scope() as s:
        sid = freeze(s, data, workspace)
        analyses.record(
            s, LOAD_ENGINE, sid, Actor(kind="system", id="test"), workspace_id=workspace,
            params={"origin": "test"}, reason="test load",
        )  # fmt: skip
        m = build_manifest(
            RunKind.FIT,
            EngineInfo(name="meridian", version="2.1.0", implementation="python"),
            Actor(kind="agent", id="fitter"),
            spec=spec,
            params={"variant": "cpu", "dataset_hash": dataset_hash(data)},
            seeds={"engine": 1},
            data_snapshot_id=sid,
        ).model_copy(update={"status": RunStatus.SUCCEEDED})
        save_result(s, RunResult(manifest=m, estimates=[], result_hash="h"), workspace)
    return m.run_id


def _cli(*args: str, env: dict | None = None) -> tuple[int, dict]:
    from caliper.cli.main import app

    res = CliRunner().invoke(app, [*args, "--json"], env=env)
    return res.exit_code, json.loads(res.stdout)


@pytest.fixture
def ws(db_engine, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.delenv("CALIPER_TOKEN", raising=False)
    name = f"ws_trust_{uuid.uuid4().hex[:6]}"
    code, env = _cli("workspace", "create", name, "--admin", "admin@example.com")
    assert code == 0, env
    return name, env["data"]["admin_token"]


@pytest.mark.parametrize("name,argv", TOKEN_REQUIRED, ids=[n for n, _ in TOKEN_REQUIRED])
def test_agent_facing_commands_refuse_without_a_token(ws, tmp_path, monkeypatch, name, argv):
    workspace, _ = ws
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"kpi": "revenue", "channels": [{"name": "meta", "spend_column": "meta"}]})
    )
    proposal = tmp_path / "proposal.json"
    proposal.write_text(
        json.dumps(
            {
                "payload": {
                    "type": "budget_change",
                    "effective_from": "2099-01-01",
                    "changes": [{"channel": "meta", "current_daily": 10, "proposed_daily": 11}],
                },
                "evidence_run_ids": ["fit_x"],
                "reason": "test",
            }
        )
    )
    caps = tmp_path / "caps.json"
    caps.write_text(json.dumps({"max_daily_change_pct_per_channel": 5}))
    fill = {
        "{ws}": workspace,
        "{spec}": str(spec),
        "{proposal}": str(proposal),
        "{caps}": str(caps),
    }
    if "{ref_run}" in argv:
        pytest.importorskip("caliper_adapters")
        from caliper_adapters.remote import ModalEngine

        # paid compute on, so the token is what refuses; and never a real Modal call
        (tmp_path / "caliper.toml").write_text("[compute]\nmodal_enabled = true\n")
        monkeypatch.setenv("CALIPER_CONFIG", str(tmp_path / "caliper.toml"))
        monkeypatch.setenv("CALIPER_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
        monkeypatch.setattr(ModalEngine, "remote_fit", lambda *a: pytest.fail("called Modal"))
        fill["{ref_run}"] = _reference_run(workspace)
    args = [fill.get(a, a) for a in argv]
    code, env = _cli(*args, env={"CALIPER_TOKEN": ""})
    assert code != 0 and not env["ok"], (name, env)
    assert env["errors"][0]["code"] == "E_UNAUTHENTICATED", (name, env)


def test_a_bad_token_is_refused_too(ws):
    workspace, _ = ws
    code, env = _cli("auth", "whoami", "--token", "crf_not_a_token")
    assert code != 0 and env["errors"][0]["code"] == "E_UNAUTHENTICATED"
    code, env = _cli(
        "budgets", "set", "meta", "1000", "--effective-from", "2026-01-01", "-w", workspace,
        "--token", "crf_not_a_token",
    )  # fmt: skip
    assert code != 0 and env["errors"][0]["code"] == "E_UNAUTHENTICATED"


def _load_audit(snapshot: str, workspace: str) -> AuditLog:
    from caliper.db import session_scope

    with session_scope() as s:
        rows = s.scalars(
            select(AuditLog).where(
                AuditLog.action == "data.load",
                AuditLog.target == snapshot,
                AuditLog.workspace_id == workspace,
            )
        ).all()
        assert len(rows) == 1
        s.expunge(rows[0])
        return rows[0]


def test_a_data_load_is_audited_as_the_operator(ws, tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    workspace, _ = ws
    manifest, tables = base()
    src = write(tmp_path / "data", manifest, tables)
    code, env = _cli("data", "load", "-w", workspace, str(src), env={"CALIPER_TOKEN": ""})
    assert code == 0, env
    entry = _load_audit(env["data"]["snapshot_id"], workspace)
    assert (entry.actor_kind, entry.actor_id) == ("system", "cli")
    assert entry.workspace_id == workspace and env["data"]["run_id"] in entry.run_ids
    assert entry.payload["via"] == "cli" and "os_user" in entry.payload
    assert entry.payload["first_day"] == env["data"]["first_day"]


def test_a_data_load_with_a_token_is_audited_as_that_actor(ws, tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    workspace, admin = ws
    manifest, tables = base()
    src = write(tmp_path / "data", manifest, tables)
    code, env = _cli("data", "load", "-w", workspace, str(src), "--token", admin)
    assert code == 0, env
    entry = _load_audit(env["data"]["snapshot_id"], workspace)
    assert (entry.actor_kind, entry.actor_id) == ("user", "admin@example.com")
    assert "os_user" not in entry.payload


def test_a_token_for_another_workspace_cant_load(ws, tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    workspace, _ = ws
    other = f"ws_trust_other_{uuid.uuid4().hex[:6]}"
    code, env = _cli("workspace", "create", other, "--admin", "other@example.com")
    assert code == 0, env
    manifest, tables = base()
    src = write(tmp_path / "data", manifest, tables)
    code, env = _cli(
        "data", "load", "-w", workspace, str(src), "--token", env["data"]["admin_token"]
    )
    assert code != 0 and not env["ok"], env

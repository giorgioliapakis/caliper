import json

import pytest
from typer.testing import CliRunner

from caliper.cli.main import app

runner = CliRunner()


def _run(*args):
    res = runner.invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


def test_version():
    code, env = _run("version")
    assert code == 0 and env["ok"] and env["data"]["version"]


def test_committed_schemas_are_current():
    code, env = _run("contracts", "export", "--check")
    assert code == 0, env["errors"]


@pytest.mark.db
def test_toy_run_then_replay_matches(db_engine):
    code, env = _run("runs", "toy", "--seed", "11")
    assert code == 0
    run_id = env["data"]["run_id"]
    code, env = _run("replay", run_id)
    assert code == 0, env
    assert env["data"]["match"] is True


@pytest.mark.db
def test_replay_unknown_run(db_engine):
    code, env = _run("replay", "fit_nope")
    assert code == 1 and env["errors"][0]["code"] == "E_RUN_NOT_FOUND"


@pytest.mark.db
def test_doctor_reports_database(db_engine):
    code, env = _run("doctor")
    assert env["data"]["database"]["ok"] is True


@pytest.mark.db
def test_proposal_flow_via_cli(db_engine, tmp_path):
    import uuid

    ws = f"ws_cli_{uuid.uuid4().hex[:6]}"
    code, env = _run("workspace", "create", ws, "--admin", "admin@example.com")
    assert code == 0 and env["data"]["created"], env
    admin = env["data"]["admin_token"]
    assert (
        _run("workspace", "create", ws, "--admin", "x@example.com")[1]["data"]["created"] is False
    )
    assert (
        _run("workspace", "grant", "boss@example.com", "approver", "-w", ws, "--token", admin)[0]
        == 0
    )
    code, env = _run("auth", "token", "--for", "agent:tester", "-w", ws, "--token", admin)
    agent = env["data"]["token"]
    boss = _run("auth", "token", "--for", "user:boss@example.com", "-w", ws, "--token", admin)[1][
        "data"
    ]["token"]
    # an agent can't grant itself roles or mint tokens
    code, env = _run("workspace", "grant", "agent@example.com", "admin", "-w", ws, "--token", agent)
    assert code == 2 and env["errors"][0]["code"] == "H_HUMAN_REQUIRED"
    assert (
        _run(
            "budgets",
            "set",
            "meta",
            "100",
            "--effective-from",
            "2026-01-01",
            "-w",
            ws,
            "--token",
            admin,
        )[0]
        == 0
    )
    from fit_kit import record_fit

    from caliper.db import session_scope

    slow = ["tau_g[US-AK] bulk ESS 104", "R-hat 1.044 >= 1.01"]
    with session_scope() as s:
        unconverged = record_fit(s, ws, converged=False, problems=slow, days_ago=1)

    def proposal(fit: str) -> str:
        return json.dumps(
            {
                "payload": {
                    "type": "budget_change",
                    "effective_from": "2026-11-01",
                    "changes": [{"channel": "meta", "current_daily": 100, "proposed_daily": 105}],
                },
                "evidence_run_ids": [fit],
                "reason": "test",
            }
        )

    f = tmp_path / "p.json"
    f.write_text(proposal(unconverged))
    assert (
        _run("proposals", "create", str(f), "-w", ws)[1]["errors"][0]["code"] == "E_UNAUTHENTICATED"
    )
    # the acceptance run's dry run said within_caps: true for an unconverged fit (D190)
    code, env = _run("proposals", "create", str(f), "-w", ws, "--token", agent, "--dry-run")
    assert code == 1 and [e["code"] for e in env["errors"]] == ["E_EVIDENCE_NOT_CONVERGED"], env
    assert "tau_g[US-AK] bulk ESS 104" in env["errors"][0]["hint"]
    with session_scope() as s:
        fit = record_fit(s, ws)
    f.write_text(proposal(fit))
    code, env = _run("proposals", "create", str(f), "-w", ws, "--token", agent, "--dry-run")
    assert code == 0 and env["data"]["within_caps"] is True, env
    assert (
        env["data"]["evidence"][0] | {"converged": True, "current_model": True}
        == env["data"]["evidence"][0]
    )
    code, env = _run("proposals", "create", str(f), "-w", ws, "--token", agent)
    assert code == 0, env
    assert env["data"]["evidence"][0]["converged"] is True
    pid = env["data"]["id"]
    code, env = _run("proposals", "approve", pid, "--token", agent)
    assert code == 2 and env["errors"][0]["code"] == "H_APPROVAL_REQUIRED"
    code, env = _run("proposals", "approve", pid, "--token", boss)
    assert code == 0 and env["data"]["status"] == "approved"
    f.write_text(f.read_text().replace("105", "150"))
    code, env = _run("proposals", "create", str(f), "-w", ws, "--token", agent)
    assert code == 1 and "E_CAP_CHANNEL_CHANGE" in [e["code"] for e in env["errors"]]


def test_missing_file_is_an_envelope_not_a_crash():
    code, env = _run("proposals", "create", "/nonexistent/p.json")
    assert code == 1 and env["errors"][0]["code"] == "E_FILE"

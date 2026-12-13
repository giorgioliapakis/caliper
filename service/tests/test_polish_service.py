"""Polish from the M2 acceptance run, service side: job status transitions (D165),
validation errors with field paths and hints everywhere (D166), the exported intake and
proposal schemas, the spec's `knots` (D161) and `caliper doctor` on an unmigrated
database (D170)."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from caliper import jobs
from caliper.contracts import EXPORTED, ModelSpec

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / ".agents" / "skills"


def _cli(*args: str, env: dict | None = None) -> tuple[int, dict]:
    from caliper.cli.main import app

    res = CliRunner().invoke(app, [*args, "--json"], env=env)
    return res.exit_code, json.loads(res.stdout)


# ------------------------------------------------------------------ jobs (D165)
def _drop_jobs(db_engine, kind: str) -> None:
    """Leave no job of this test's kind behind: `caliper jobs work` in other tests claims
    any kind, oldest first."""
    from sqlalchemy import delete

    from caliper.db.models import Job

    with Session(db_engine) as s:
        s.execute(delete(Job).where(Job.kind == kind))
        s.commit()


@pytest.mark.db
def test_a_job_reads_running_while_its_handler_works(db_engine):
    kind = f"polish.probe.{uuid.uuid4().hex[:6]}"
    seen: dict = {}

    def probe(s, payload):  # noqa: ANN001, ANN202
        with Session(db_engine) as other:  # another process's view, e.g. `jobs status`
            seen.update(jobs.get(other, payload["id"]))
        return "run_probe"

    jobs.HANDLERS[kind] = probe
    try:
        with Session(db_engine) as s:
            jid = jobs.enqueue(s, kind, {}, run_id="run_probe")
            s.commit()
            queued = jobs.get(s, jid)
        assert queued["status"] == "queued" and queued["run_id"] == "run_probe"
        assert queued["created_at"] and queued["started_at"] is None
        jobs.HANDLERS[kind] = lambda s, p: probe(s, {"id": jid})
        done = jobs.work_one([kind])
        assert seen["status"] == "running" and seen["started_at"] and seen["attempts"] == 1
        assert seen["run_id"] == "run_probe" and seen["finished_at"] is None
        assert done["status"] == "succeeded" and done["finished_at"]
    finally:
        jobs.HANDLERS.pop(kind, None)
        _drop_jobs(db_engine, kind)


@pytest.fixture
def job_kind(db_engine):  # noqa: ANN001, ANN201
    """A job kind of this test's own; its handler, hook and jobs are removed afterwards."""
    kind = f"polish.{uuid.uuid4().hex[:8]}"
    yield kind
    jobs.HANDLERS.pop(kind, None)
    jobs.ON_FAILURE.pop(kind, None)
    _drop_jobs(db_engine, kind)


def _enqueue(db_engine, kind: str, payload: dict | None = None) -> str:  # noqa: ANN001
    with Session(db_engine) as s:
        jid = jobs.enqueue(s, kind, payload or {})
        s.commit()
    return jid


def _transient_errors() -> list[BaseException]:
    import urllib.error

    from sqlalchemy.exc import OperationalError

    return [
        OperationalError("SELECT 1", {}, Exception("server closed the connection")),
        urllib.error.HTTPError("https://modal.example", 503, "unavailable", {}, None),
        RuntimeError("flaky"),
    ]


def test_retries_are_decided_by_type_not_by_a_code_attribute():
    from caliper.decisions import DecisionError
    from caliper.engines.errors import GeoInvariantError
    from caliper.workspaces import AccessError

    for exc in _transient_errors():  # these carry `code` attributes and are transient
        assert jobs.retryable(exc), exc
    assert _transient_errors()[0].code  # SQLAlchemy's error code, e.g. "e3q8"
    for exc in (
        AccessError("E_X", "x"),
        DecisionError([]),
        GeoInvariantError("same in every geo"),
        jobs.LostClaimError("x"),
    ):
        assert not jobs.retryable(exc), exc
    pytest.importorskip("caliper_adapters")
    from caliper_adapters.compute import ComputeDisabledError

    assert not jobs.retryable(ComputeDisabledError("A test fit"))


@pytest.mark.db
def test_a_refusal_fails_at_once_and_a_transient_error_retries(db_engine, job_kind):
    from sqlalchemy.exc import OperationalError

    from caliper.workspaces import AccessError

    seen: list = []

    def handler(s, payload):  # noqa: ANN001, ANN202
        if payload["refuse"]:
            raise AccessError("E_SOMETHING", "refused")
        raise OperationalError("SELECT 1", {}, Exception("server closed the connection"))

    jobs.HANDLERS[job_kind] = handler
    jobs.ON_FAILURE[job_kind] = lambda s, p, exc, final: seen.append((type(exc).__name__, final))
    refused = _enqueue(db_engine, job_kind, {"refuse": True})
    assert jobs.work_one([job_kind])["status"] == "failed"  # not retried
    flaky = _enqueue(db_engine, job_kind, {"refuse": False})
    for attempt in range(1, jobs.MAX_ATTEMPTS + 1):
        info = jobs.work_one([job_kind])
        assert info["job_id"] == flaky and info["attempts"] == attempt
        assert info["status"] == ("failed" if attempt == jobs.MAX_ATTEMPTS else "queued")
    with Session(db_engine) as s:
        assert jobs.get(s, refused)["attempts"] == 1
    # the hook saw every attempt, and was told which was the last
    assert seen == [
        ("AccessError", True),
        *[("OperationalError", False)] * (jobs.MAX_ATTEMPTS - 1),
        ("OperationalError", True),
    ]


def _age(db_engine, jid: str, *, heartbeat: timedelta, attempts: int | None = None) -> None:  # noqa: ANN001
    from caliper.db.models import Job

    with Session(db_engine) as s:
        job = s.get(Job, jid)
        job.status = "running"
        job.started_at = datetime.now(UTC) - timedelta(hours=12)
        job.heartbeat_at = datetime.now(UTC) - heartbeat
        if attempts is not None:
            job.attempts = attempts
        s.commit()


@pytest.mark.db
def test_a_long_job_with_a_heartbeat_isnt_reclaimed(db_engine, job_kind):
    jid = _enqueue(db_engine, job_kind)
    _age(db_engine, jid, heartbeat=timedelta(seconds=5), attempts=1)  # started 12 h ago
    with Session(db_engine) as s:
        assert jobs.claim(s, [job_kind]) is None
        s.rollback()


@pytest.mark.db
def test_an_orphaned_job_is_reclaimed_while_it_has_attempts_left(db_engine, job_kind):
    jid = _enqueue(db_engine, job_kind)
    _age(db_engine, jid, heartbeat=jobs.STALE_AFTER + timedelta(minutes=1), attempts=1)
    with Session(db_engine) as s:
        again = jobs.claim(s, [job_kind])
        assert again is not None and again.id == jid and again.attempts == 2
        s.rollback()


@pytest.mark.db
def test_an_orphaned_job_without_attempts_left_fails_instead_of_running_again(db_engine, job_kind):
    seen: list = []
    jobs.HANDLERS[job_kind] = lambda s, p: pytest.fail("must not run again")
    jobs.ON_FAILURE[job_kind] = lambda s, p, exc, final: seen.append((type(exc).__name__, final))
    jid = _enqueue(db_engine, job_kind)
    _age(db_engine, jid, heartbeat=jobs.STALE_AFTER * 2, attempts=jobs.MAX_ATTEMPTS)
    assert jobs.work_one([job_kind]) is None  # nothing to run
    with Session(db_engine) as s:
        info = jobs.get(s, jid)
    assert info["status"] == "failed" and info["attempts"] == jobs.MAX_ATTEMPTS
    assert "stopped responding" in info["error"]
    assert seen == [("WorkerLostError", True)]


@pytest.mark.db
def test_a_worker_whose_job_was_reclaimed_doesnt_record_an_outcome(db_engine, job_kind):
    """While this worker ran attempt 1, another worker reclaimed the job (attempt 2): the
    first worker's work is rolled back and the job stays the second worker's."""
    from caliper.db.models import Job, Workspace

    marker = f"ws_lost_{uuid.uuid4().hex[:6]}"

    def handler(s, payload):  # noqa: ANN001, ANN202
        s.add(Workspace(id=marker, name="written by the first worker"))
        with Session(db_engine) as other:  # the second worker's claim
            other.get(Job, payload["id"]).attempts += 1
            other.commit()
        return None

    jid = _enqueue(db_engine, job_kind)
    jobs.HANDLERS[job_kind] = lambda s, p: handler(s, {"id": jid})
    info = jobs.work_one([job_kind])
    assert info["status"] == "running" and info["attempts"] == 2
    with Session(db_engine) as s:
        assert s.get(Workspace, marker) is None  # rolled back


@pytest.mark.db
def test_a_running_job_has_a_heartbeat(db_engine, job_kind, monkeypatch):
    import time

    monkeypatch.setattr(jobs, "HEARTBEAT_SECONDS", 0.05)
    beats: list = []

    def handler(s, payload):  # noqa: ANN001, ANN202
        time.sleep(0.4)
        with Session(db_engine) as other:
            info = jobs.get(other, payload["id"])
            beats.append((info["started_at"], info["heartbeat_at"]))
        return None

    jid = _enqueue(db_engine, job_kind)
    jobs.HANDLERS[job_kind] = lambda s, p: handler(s, {"id": jid})
    assert jobs.work_one([job_kind])["status"] == "succeeded"
    ((started, beat),) = beats
    assert beat > started  # touched while the handler ran


@pytest.mark.db
@pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SAWarning")  # the deliberate duplicate
def test_paid_calls_reach_the_failure_hook_when_saving_fails(db_engine, job_kind):
    """A paid call made by an attempt whose save fails after the handler returned (here a
    duplicate key, flushed when the outcome is recorded) is still on the exception the
    failure hook gets (D163)."""
    from caliper import costs
    from caliper.db.models import Job

    seen: list = []

    def handler(s, payload):  # noqa: ANN001, ANN202
        costs.note("a billed call")
        s.add(Job(id=payload["id"], kind=job_kind, payload={}))  # duplicate key: commit fails
        return None

    jid = _enqueue(db_engine, job_kind)
    jobs.HANDLERS[job_kind] = lambda s, p: handler(s, {"id": jid})
    jobs.ON_FAILURE[job_kind] = lambda s, p, exc, final: seen.append(costs.calls_of(exc))
    assert jobs.work_one([job_kind])["status"] == "queued"
    assert seen == [["a billed call"]]


# ------------------------------------------------------- validation errors (D166)
def _assert_paths(env: dict, code: str, paths: set[str], schema: str) -> None:
    assert not env["ok"]
    got = {re.search(r"`([^`]+)`", e["message"]).group(1) for e in env["errors"]}
    assert paths <= got, env["errors"]
    for e in env["errors"]:
        assert e["code"] == code and e["hint"], e
        assert f"contracts/schemas/{schema}.schema.json" in e["hint"], e
        assert "validation error" not in e["message"]  # not Pydantic's summary


BAD_PROPOSAL = {
    "payload": {
        "type": "budget_change",
        "effective_from": "2099-01-01",
        "changes": [{"channel": "meta", "current_daily": 10, "proposed_daily": "lots"}],
    },
    "reason": "test",
}


@pytest.mark.db
def test_proposal_errors_name_the_field_in_cli_api_and_mcp(db_engine, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from caliper.api import app
    from caliper.auth import issue
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.mcp import server
    from caliper.workspaces import ensure_workspace

    ws = f"ws_val_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        ensure_workspace(s, ws)
        token = issue(s, Actor(kind="agent", id="t"), "test", workspace_id=ws)
    path = "payload.changes[0].proposed_daily"

    f = tmp_path / "p.json"
    f.write_text(json.dumps(BAD_PROPOSAL))
    code, env = _cli("proposals", "create", str(f), "-w", ws, "--token", token, "--dry-run")
    assert code == 1
    _assert_paths(env, "E_BAD_PROPOSAL", {path}, "proposal_in")

    r = TestClient(app).post(
        f"/api/workspaces/{ws}/proposals",
        json=BAD_PROPOSAL,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 422
    _assert_paths(r.json(), "E_BAD_PROPOSAL", {path}, "proposal_in")

    monkeypatch.setenv("CALIPER_TOKEN", token)
    env = asyncio.run(
        server.call_tool("propose", {"proposal": BAD_PROPOSAL, "workspace": ws})
    ).structured_content
    _assert_paths(env, "E_BAD_PROPOSAL", {path}, "proposal_in")


def test_spec_errors_name_the_field(tmp_path):
    f = tmp_path / "spec.json"
    f.write_text(json.dumps({"kpi": "revenue", "channels": [{"name": "meta"}], "knots": 0}))
    code, env = _cli("fit", "--spec", str(f))
    assert code == 1
    _assert_paths(env, "E_BAD_SPEC", {"channels[0].spend_column", "knots"}, "model_spec")


@pytest.mark.db
def test_intake_errors_name_the_field_and_unknown_keys_warn(db_engine, tmp_path):
    intake = {
        "brand": "Acme",
        "business_model": "DTC",
        "kpis": [{"name": "revenue", "is_revenue": "sometimes", "source": "shopify"}],
        "channels": [{"name": "meta", "budget_set_by": "fixed_plan", "budgte": 1}],
        "regions": "US states",
        "colour": "blue",
    }
    f = tmp_path / "intake.yaml"
    f.write_text(yaml.safe_dump(intake))
    code, env = _cli("plan", "--intake", str(f), "-w", "default")
    assert code == 1
    _assert_paths(env, "E_INTAKE_INVALID", {"kpis[0].is_revenue"}, "intake")
    unknown = {w["message"].split(": ", 1)[1].split(" ")[0] for w in env["warnings"]}
    assert {"colour", "channels[0].budgte"} <= unknown, env["warnings"]
    assert all(w["code"] == "W_INTAKE_UNKNOWN_KEY" for w in env["warnings"])


# ------------------------------------------------------------- schemas (D166)
def test_intake_and_proposal_schemas_are_exported_and_linked():
    for name in ("intake", "proposal_in"):
        assert name in EXPORTED
        assert (ROOT / "contracts" / "schemas" / f"{name}.schema.json").is_file()
    for skill, schema in (
        ("setup", "intake"),
        ("setup", "proposal_in"),
        ("prepare-budget-proposal", "proposal_in"),
    ):
        text_ = (SKILLS / skill / "SKILL.md").read_text()
        (link,) = set(re.findall(rf"\]\(([^)]*{schema}\.schema\.json)\)", text_))
        assert (SKILLS / skill / link).resolve().is_file(), (skill, link)


# ---------------------------------------------------------------- knots (D161)
def test_knots_leave_old_spec_hashes_alone_and_need_knot_seasonality():
    base = {"kpi": "revenue", "channels": [{"name": "meta", "spend_column": "meta"}]}
    plain = ModelSpec.model_validate(base)
    assert '"knots":' not in plain.canonical_json().replace(
        " ", ""
    )  # unset: old hashes are unchanged
    with_knots = ModelSpec.model_validate({**base, "knots": 13})
    assert '"knots":13' in with_knots.canonical_json().replace(" ", "")
    assert with_knots.spec_hash() != plain.spec_hash()
    with pytest.raises(ValueError, match="knots"):
        ModelSpec.model_validate({**base, "knots": 13, "seasonality": "none"})
    with pytest.raises(ValueError):
        ModelSpec.model_validate({**base, "knots": 0})


# ---------------------------------------------------------------- doctor (D170)
@pytest.mark.db
def test_doctor_fails_on_an_unmigrated_database_without_raw_sql(db_engine, tmp_path):
    url = make_url(str(db_engine.url.render_as_string(hide_password=False)))
    name = f"caliper_doctor_{uuid.uuid4().hex[:8]}"
    admin = create_engine(url, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        empty = url.set(database=name).render_as_string(hide_password=False)
        code, env = _cli("doctor", "--offline", env={"CALIPER_DATABASE_URL": empty})
        assert code == 1 and env["ok"] is False, env
        codes = [e["code"] for e in env["errors"]]
        assert "E_DB_NOT_MIGRATED" in codes and "E_DATA_UNREADABLE" not in codes
        assert env["data"]["database"]["revision"] is None
        assert env["data"]["geo_coverage"]["ok"] is False
        assert "relation" not in json.dumps(env)  # no raw SQL error text
        compute = env["data"]["compute"]
        assert {"modal_enabled", "credentials", "authenticated"} <= set(compute)
    finally:
        from caliper.db import get_engine

        get_engine.cache_clear() if hasattr(get_engine, "cache_clear") else None
        with admin.connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.mark.db
def test_doctor_reports_paid_compute(db_engine, monkeypatch):
    from caliper_adapters import compute

    monkeypatch.setattr(
        compute,
        "status",
        lambda verify=True: {
            "modal_enabled": True,
            "credentials": True,
            "authenticated": False,
            "installed": True,
        },
    )
    code, env = _cli("doctor")
    assert env["data"]["compute"]["modal_enabled"] is True
    assert env["data"]["compute"]["authenticated"] is False
    assert "W_MODAL_NOT_AUTHENTICATED" in {w["code"] for w in env["warnings"]}


# ------------------------------------------- validation never echoes values (D166)
SECRET = "crf_THIS_IS_A_SECRET_TOKEN_123456"


@pytest.mark.db
def test_a_secret_in_the_wrong_field_never_comes_back(db_engine, tmp_path, monkeypatch):
    """A token pasted into the wrong field: the error names the field, the expected and
    the received type, never the value, in the CLI, the API and MCP."""
    from fastapi.testclient import TestClient

    from caliper.api import app
    from caliper.auth import issue
    from caliper.cli.main import app as cli_app
    from caliper.contracts import Actor
    from caliper.db import session_scope
    from caliper.mcp import server
    from caliper.workspaces import ensure_workspace

    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "kpi": "revenue",
                "kpi_is_revenue": SECRET,
                "channels": [{"name": "meta", "spend_column": "meta"}],
                "holdout": {"last_n_periods": SECRET},
                "seasonality": SECRET,
            }
        )
    )
    res = CliRunner().invoke(cli_app, ["fit", "--spec", str(spec), "--json"])
    assert res.exit_code == 1 and SECRET not in res.output
    env = json.loads(res.stdout)
    paths = {re.search(r"`([^`]+)`", e["message"]).group(1) for e in env["errors"]}
    assert {"kpi_is_revenue", "holdout.last_n_periods", "seasonality"} <= paths
    assert any("got text" in e["hint"] for e in env["errors"])

    ws = f"ws_secret_{uuid.uuid4().hex[:6]}"
    with session_scope(db_engine) as s:
        ensure_workspace(s, ws)
        token = issue(s, Actor(kind="agent", id="t"), "test", workspace_id=ws)
    bad = json.loads(json.dumps(BAD_PROPOSAL))
    bad["payload"]["changes"][0]["proposed_daily"] = SECRET
    r = TestClient(app).post(
        f"/api/workspaces/{ws}/proposals", json=bad, headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 422 and SECRET not in r.text
    monkeypatch.setenv("CALIPER_TOKEN", token)
    out = asyncio.run(server.call_tool("propose", {"proposal": bad, "workspace": ws}))
    assert SECRET not in json.dumps(out.structured_content)
    assert not out.structured_content["ok"]


def test_a_message_that_embeds_the_value_is_sanitised():
    from pydantic import BaseModel, field_validator

    from caliper.contracts.envelope import validation_problems

    class Doc(BaseModel):
        name: str

        @field_validator("name")
        @classmethod
        def _no(cls, v: str) -> str:
            raise ValueError(f"{v} is not a name we know")

    try:
        Doc(name=SECRET)
    except ValueError as exc:
        (p,) = validation_problems(exc, "E_BAD", "doc")
    assert SECRET not in p.message and SECRET not in (p.hint or "")
    assert "`name`" in p.message

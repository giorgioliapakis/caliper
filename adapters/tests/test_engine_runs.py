"""Engine, cache, runner, CLI and job paths with the Modal call replaced by a fake.

Nothing here touches Modal or samples anything: `remote_fit` is patched to build
a deterministic FitOutput from the request, and counts how often it is called.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from adapter_fixtures import (
    FakeRemote,
    cli,
    install_fake,
    make_dataset,
    make_spec,
    make_tokens,
    run_job,
)

from caliper.contracts import Actor, ModelSpec
from caliper.engines import ENGINES
from caliper_adapters import runs as ref_runs
from caliper_adapters.meridian import MERIDIAN_VERSION, MeridianEngine
from caliper_adapters.pymc import PymcMarketingEngine
from caliper_adapters.remote import ModalEngine
from caliper_adapters.summarize import UnsupportedSpecError
from caliper_adapters.wire import dataset_to_npz


@pytest.fixture
def fake_remote(monkeypatch):
    return install_fake(monkeypatch)


def test_engines_are_registered():
    assert ENGINES["meridian"].name == "meridian" and ENGINES["meridian"].implementation == "python"
    assert ENGINES["pymc-marketing"].version() == "1.2.0"
    from caliper.runs import REFITTERS, RUNNERS

    assert {"meridian", "pymc-marketing"} <= set(RUNNERS)
    assert {"meridian", "pymc-marketing"} <= set(REFITTERS)


def test_fit_caches_and_never_refits(fake_remote, agent_grant, spec, dataset):
    eng = MeridianEngine("cpu")
    first = eng.fit(spec, dataset)
    assert fake_remote.calls == 1 and first.extra["cache"]["hit"] is False
    second = MeridianEngine("cpu").fit(spec, dataset)
    assert fake_remote.calls == 1 and second.extra["cache"]["hit"] is True
    assert second.estimates == first.estimates
    np.testing.assert_array_equal(second.draws["roi"], first.draws["roi"])
    # a different seed or hardware variant is a different fit
    MeridianEngine("gpu").fit(spec, dataset)
    assert fake_remote.calls == 2


def test_no_cache_env_forces_refit(fake_remote, agent_grant, spec, dataset, monkeypatch):
    MeridianEngine().fit(spec, dataset)
    monkeypatch.setenv("CALIPER_NO_CACHE", "1")
    MeridianEngine().fit(spec, dataset)
    assert fake_remote.calls == 2


def test_unsupported_spec_fails_before_any_remote_call(fake_remote, agent_grant, dataset):
    spec = ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "seasonality": "fourier",
            "channels": [{"name": "ch0", "spend_column": "x"}],
        }
    )
    with pytest.raises(UnsupportedSpecError):
        MeridianEngine().fit(spec, dataset)
    assert fake_remote.calls == 0


def test_engine_version_mismatch_is_refused(monkeypatch, agent_grant, spec, dataset):
    install_fake(monkeypatch, FakeRemote(version="2.0.0"))
    with pytest.raises(RuntimeError, match="2.0.0"):
        MeridianEngine().fit(spec, dataset)


def test_bad_variant():
    with pytest.raises(ValueError, match="variant"):
        MeridianEngine("tpu")


def test_parse_dataset_arg(tmp_path):
    assert ref_runs.parse_dataset_arg("meridian-sample") == {"source": "meridian-sample"}
    assert ref_runs.parse_dataset_arg("meridian-sample:10x52") == {
        "source": "meridian-sample",
        "n_geos": 10,
        "n_periods": 52,
    }
    with pytest.raises(ref_runs.DatasetError):
        ref_runs.parse_dataset_arg("meridian-sample:ten")
    with pytest.raises(ref_runs.DatasetError):
        ref_runs.parse_dataset_arg(str(tmp_path / "missing.npz"))


def _npz(tmp_path, data=None, name="data.npz"):
    path = tmp_path / name
    path.write_bytes(dataset_to_npz(data or make_dataset()))
    return path


def _spec_file(tmp_path, spec):
    path = tmp_path / "spec.json"
    path.write_text(spec.model_dump_json())
    return path


@pytest.mark.db
def test_runner_replays_the_stored_result(fake_remote, agent_grant, spec, tmp_path, db_engine):
    from caliper.db import session_scope
    from caliper.runs import execute

    path = _npz(tmp_path)
    actor = Actor(kind="agent", id="t")
    with session_scope() as s:
        m = ref_runs.build_fit_manifest("meridian", spec, str(path), actor, session=s)
    assert m.params["dataset"] == {"source": "npz", "path": str(path)}
    assert m.data_snapshot_id.startswith("snap_")
    assert m.engine.version == MERIDIAN_VERSION and m.seeds == {"engine": 7}
    first, _ = ref_runs.run_fit(m)
    again = execute(m)  # replay: the run's stored result, no Modal call
    assert fake_remote.calls == 1
    assert first.result_hash == again.result_hash and again.manifest.status == "succeeded"


# --- CLI and jobs (need Postgres) -------------------------------------------


@pytest.fixture
def ws_tokens(db_engine):
    t = make_tokens()
    return t["ws"], t["admin"], t["viewer"], t["agent"]


@pytest.mark.db
def test_cli_fit_records_run_and_replays(fake_remote, compute_on, ws_tokens, spec, tmp_path):
    ws, admin, _, agent = ws_tokens
    args = ["fit", "--engine", "meridian", "--spec", str(_spec_file(tmp_path, spec)), "-w", ws]
    code, env = cli(*args, "--dataset", str(_npz(tmp_path)), "--token", agent)
    assert code == 0, env["errors"]
    run_id = env["data"]["run_id"]
    assert env["data"]["engine"]["name"] == "meridian" and env["data"]["cache_hit"] is False
    assert env["data"]["draws_uri"].endswith(f"draws/{run_id}.parquet")
    assert {e["channel"] for e in env["data"]["estimates"]} == {"ch0", "ch1"}

    code, env = cli("replay", run_id)
    assert code == 0 and env["data"]["match"] is True, env
    assert fake_remote.calls == 1

    code, env = cli("replay", run_id, "--no-cache", "--token", agent)
    assert code == 0 and env["data"]["match"] is True, env
    assert env["data"]["parent_run_id"] == run_id and env["data"]["run_id"] != run_id
    assert fake_remote.calls == 2


@pytest.mark.db
def test_cli_fit_errors_are_envelopes(fake_remote, compute_on, ws_tokens, spec, tmp_path):
    ws, _, viewer, agent = ws_tokens
    spec_path = _spec_file(tmp_path, spec)
    npz = str(_npz(tmp_path))
    base = ["fit", "--spec", str(spec_path), "-w", ws]

    code, env = cli(*base, "--engine", "meridian", "--dataset", npz)
    assert code == 1 and env["errors"][0]["code"] == "E_UNAUTHENTICATED"
    code, env = cli(*base, "--engine", "meridian", "--dataset", npz, "--token", viewer)
    assert code == 1 and env["errors"][0]["code"] == "E_FORBIDDEN"
    code, env = cli(*base, "--engine", "robyn", "--dataset", npz, "--token", agent)
    assert code == 1 and env["errors"][0]["code"] == "E_ENGINE_UNKNOWN"
    code, env = cli(*base, "--engine", "meridian", "--dataset", "nope.npz", "--token", agent)
    assert code == 1 and env["errors"][0]["code"] == "E_DATASET"
    code, env = cli(*base, "--engine", "meridian", "--snapshot", "snap_nope", "--token", agent)
    assert code == 1 and env["errors"][0]["code"] == "E_SNAPSHOT_NOT_FOUND"
    assert "caliper data load" in env["errors"][0]["hint"]
    code, env = cli(*base, "--engine", "meridian", "--token", agent)  # nothing loaded here yet
    assert code == 1 and env["errors"][0]["code"] == "E_NO_DATA"
    assert "caliper data load" in env["errors"][0]["hint"]

    bad = spec.model_dump()
    bad["seasonality"] = "fourier"
    spec_path.write_text(json.dumps(bad))
    code, env = cli(*base, "--engine", "meridian", "--dataset", npz, "--token", agent)
    assert code == 1 and env["errors"][0]["code"] == "E_UNSUPPORTED_SPEC"
    assert "knots" in env["errors"][0]["message"]
    assert fake_remote.calls == 0


@pytest.mark.db
def test_cli_fit_async_queues_a_job(fake_remote, compute_on, ws_tokens, tmp_path, db_engine):
    ws, _, _, agent = ws_tokens
    spec = make_spec(exposure=False)  # PyMC-Marketing fits on spend only
    args = ["fit", "--engine", "pymc-marketing", "--spec", str(_spec_file(tmp_path, spec))]
    code, env = cli(*args, "-w", ws, "--dataset", str(_npz(tmp_path)), "--async", "--token", agent)
    assert code == 0 and env["data"]["queued"] is True, env
    job_id, run_id = env["data"]["job_id"], env["data"]["run_id"]
    assert env["next_steps"][-1] == f"caliper jobs status {job_id}"
    assert fake_remote.calls == 0

    # the fake engine reports Meridian's version; pymc-marketing needs its own
    fake_remote.version = "1.2.0"
    info = run_job(db_engine, job_id)
    assert info["job_id"] == job_id and info["status"] == "succeeded", info["error"]
    assert info["run_id"] == run_id and fake_remote.calls == 1
    code, env = cli("runs", "show", run_id)
    assert code == 0 and env["data"]["manifest"]["engine"]["name"] == "pymc-marketing"


def test_pymc_has_no_gpu_variant():
    assert PymcMarketingEngine().variant == "cpu"
    with pytest.raises(UnsupportedSpecError, match="CPU"):
        PymcMarketingEngine("gpu")


@pytest.fixture
def open_sessions():
    """Sessions with a transaction in progress, tracked through SQLAlchemy session events."""
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    active: set[int] = set()

    def began(session, transaction, connection):
        active.add(id(session))

    def ended(session, transaction):
        if transaction.parent is None:
            active.discard(id(session))

    event.listen(Session, "after_begin", began)
    event.listen(Session, "after_transaction_end", ended)
    yield active
    event.remove(Session, "after_begin", began)
    event.remove(Session, "after_transaction_end", ended)


@pytest.mark.db
def test_cli_fit_holds_no_session_while_the_engine_runs(
    ws_tokens, compute_on, spec, tmp_path, monkeypatch, open_sessions, db_engine
):
    from sqlalchemy.orm import Session

    from caliper.db.models import Run

    fake = FakeRemote()
    seen: list[tuple[int, str | None]] = []

    def remote(self, spec_json, dataset_npz):
        # the run is already recorded as running, in a committed transaction
        with Session(db_engine) as other:
            rows = other.query(Run).filter(Run.status == "running").all()
            status = next((r.status for r in rows if r.manifest["spec_hash"]), None)
        seen.append((len(open_sessions), status))
        return fake(self, spec_json, dataset_npz)

    monkeypatch.setattr(ModalEngine, "remote_fit", remote)
    ws, _, _, agent = ws_tokens
    args = ["fit", "--engine", "meridian", "--spec", str(_spec_file(tmp_path, spec)), "-w", ws]
    code, env = cli(*args, "--token", agent, "--dataset", str(_npz(tmp_path)))
    assert code == 0, env["errors"]
    # one call, made with no session open (the probe's own session closed before counting)
    assert seen == [(0, "running")]
    run_id = env["data"]["run_id"]
    assert env["next_steps"] == [
        f"caliper runs show {run_id} --estimates",
        f"caliper replay {run_id}",
    ]
    with Session(db_engine) as s:
        row = s.get(Run, run_id)
        assert row.status == "succeeded" and row.result_hash == env["data"]["result_hash"]
        assert row.manifest["status"] == "succeeded" and row.draws_uri


@pytest.mark.db
def test_cli_fit_marks_the_run_failed_when_the_engine_raises(
    ws_tokens, compute_on, spec, tmp_path, monkeypatch, db_engine
):
    from sqlalchemy.orm import Session

    from caliper.db.models import Run

    def boom(self, spec_json, dataset_npz):
        raise RuntimeError("container lost")

    monkeypatch.setattr(ModalEngine, "remote_fit", boom)
    ws, _, _, agent = ws_tokens
    args = ["fit", "--engine", "meridian", "--spec", str(_spec_file(tmp_path, spec)), "-w", ws]
    code, env = cli(*args, "--token", agent, "--dataset", str(_npz(tmp_path)))
    assert code == 1 and env["errors"][0]["code"] == "E_FIT_FAILED"
    assert "container lost" in env["errors"][0]["message"]
    run_id = env["errors"][0]["hint"].split()[1]
    with Session(db_engine) as s:
        row = s.get(Run, run_id)
        assert row.status == "failed" and row.finished_at is not None
        assert row.manifest["status"] == "failed" and row.result_hash is None

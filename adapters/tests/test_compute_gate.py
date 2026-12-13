"""Review M2 #3: paid fits honour `compute.modal_enabled` and need an authorised caller,
on every path (engine, CLI fit, job worker, replay), and record what they cost."""

from __future__ import annotations

import json

import pytest
from adapter_fixtures import (
    cli,
    install_fake,
    make_dataset,
    make_spec,
    make_tokens,
    run_job,
    set_compute,
)

from caliper.contracts import Actor
from caliper.workspaces import AccessError
from caliper_adapters import compute
from caliper_adapters.meridian import MeridianEngine
from caliper_adapters.wire import dataset_to_npz


@pytest.fixture
def fake(monkeypatch):
    return install_fake(monkeypatch)


def _agent_grant():
    return compute.granted(compute.Grant(Actor(kind="agent", id="a"), None, via="fit"))


def test_disabled_compute_never_reaches_modal(fake, spec, dataset):
    # the reviewer's scenario: modal_enabled=false, an authorised caller, a cache miss
    with _agent_grant(), pytest.raises(compute.ComputeDisabledError) as exc:
        MeridianEngine().fit(spec, dataset)
    assert fake.calls == 0
    (problem,) = exc.value.problems
    assert problem.code == "H_COMPUTE_DISABLED"
    assert "modal_enabled = true" in problem.hint and "caliper.toml" in problem.hint


def test_a_cache_hit_is_served_while_compute_is_disabled(
    fake, spec, dataset, tmp_path, monkeypatch
):
    set_compute(tmp_path, monkeypatch, enabled=True)
    with _agent_grant():
        first = MeridianEngine().fit(spec, dataset)
    set_compute(tmp_path, monkeypatch, enabled=False)
    again = MeridianEngine().fit(spec, dataset)  # no grant needed either: nothing is spent
    assert fake.calls == 1 and again.extra["cache"]["hit"] is True
    assert again.estimates == first.estimates


def test_no_grant_no_remote_call(fake, compute_on, spec, dataset):
    with pytest.raises(AccessError) as exc:
        MeridianEngine().fit(spec, dataset)
    assert exc.value.problems[0].code == "E_UNAUTHENTICATED" and fake.calls == 0


def test_each_remote_call_is_costed_and_logged(fake, agent_grant, spec, dataset):
    out = MeridianEngine("gpu").fit(spec, dataset)
    (call,) = out.extra["compute_calls"]
    assert call["function"] == "caliper-meridian.fit_gpu" and call["variant"] == "gpu"
    assert call["estimated_usd"] == compute.estimate_usd("gpu", call["wall_seconds"])
    assert call["actual_usd"] is None  # the fake reports no billing
    lines = compute.ledger_path().read_text().splitlines()
    entry = json.loads(lines[-1])
    assert entry["ok"] is True and entry["actor"] == {"kind": "agent", "id": "tester"}
    # list rates: 8 cores + 16 GiB for a minute is about a cent
    assert 0.005 < compute.estimate_usd("cpu", 60) < 0.02


def test_failed_remote_calls_are_logged_too(monkeypatch, agent_grant, spec, dataset):
    from caliper_adapters.remote import ModalEngine

    def boom(self, s, d):
        raise RuntimeError("container lost")

    monkeypatch.setattr(ModalEngine, "remote_fit", boom)
    with pytest.raises(RuntimeError):
        MeridianEngine().fit(spec, dataset)
    entry = json.loads(compute.ledger_path().read_text().splitlines()[-1])
    assert entry["ok"] is False and entry["function"] == "caliper-meridian.fit_cpu"


# --- the service paths --------------------------------------------------------


@pytest.fixture
def tokens(db_engine):
    return make_tokens()


def _fit_args(tmp_path, tokens, *extra):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(make_spec().model_dump_json())
    npz = tmp_path / "data.npz"
    npz.write_bytes(dataset_to_npz(make_dataset()))
    return ["fit", "--engine", "meridian", "--spec", str(spec_path), "--dataset", str(npz)] + [
        "-w",
        tokens["ws"],
        *extra,
    ]


@pytest.mark.db
def test_cli_fit_refuses_when_compute_is_disabled(fake, tokens, tmp_path, db_engine):
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from caliper.db.models import Run

    with Session(db_engine) as s:
        before = s.scalar(select(func.count()).select_from(Run))
    code, env = cli(*_fit_args(tmp_path, tokens, "--token", tokens["agent"]))
    assert code == 2 and env["errors"][0]["code"] == "H_COMPUTE_DISABLED", env
    assert "modal_enabled" in env["errors"][0]["hint"]
    assert fake.calls == 0
    with Session(db_engine) as s:  # refused before the run was recorded
        assert s.scalar(select(func.count()).select_from(Run)) == before


@pytest.mark.db
def test_cli_fit_records_the_cost_on_the_run(fake, compute_on, tokens, tmp_path, db_engine):
    from sqlalchemy.orm import Session

    from caliper.db.models import Run

    code, env = cli(*_fit_args(tmp_path, tokens, "--token", tokens["analyst"]))
    assert code == 0, env
    (shown,) = env["data"]["compute_calls"]
    assert env["data"]["estimated_usd"] == shown["estimated_usd"]
    with Session(db_engine) as s:
        row = s.get(Run, env["data"]["run_id"])
        (call,) = row.manifest["compute_calls"]
    assert call == shown and call["function"] == "caliper-meridian.fit_cpu"
    assert call["wall_seconds"] > 0
    assert call["estimated_usd"] == compute.estimate_usd("cpu", call["wall_seconds"])


@pytest.mark.db
def test_job_worker_honours_disabled_compute(fake, tokens, tmp_path, monkeypatch, db_engine):
    set_compute(tmp_path, monkeypatch, enabled=True)  # on when queued...
    code, env = cli(*_fit_args(tmp_path, tokens, "--async", "--token", tokens["agent"]))
    assert code == 0, env
    set_compute(tmp_path, monkeypatch, enabled=False)  # ...switched off before the worker runs
    info = run_job(db_engine, env["data"]["job_id"])
    assert info["status"] == "failed" and "ComputeDisabledError" in info["error"]
    assert fake.calls == 0


@pytest.mark.db
def test_job_worker_rechecks_the_submitters_role(fake, compute_on, tokens, tmp_path, db_engine):
    code, env = cli(*_fit_args(tmp_path, tokens, "--async", "--token", tokens["analyst"]))
    assert code == 0, env
    # the analyst is demoted to viewer before the job runs
    cli(
        "workspace",
        "grant",
        "analyst@example.com",
        "viewer",
        "-w",
        tokens["ws"],
        "--token",
        tokens["admin"],
    )
    info = run_job(db_engine, env["data"]["job_id"])
    assert info["status"] == "failed" and "role" in info["error"] and fake.calls == 0


def _forget_result(run_id: str) -> None:
    """Simulate a run whose stored result and cache entry are gone (e.g. made before D109)."""
    import shutil

    from caliper.storage import get_store
    from caliper_adapters import cache

    store, _ = get_store()
    import obstore

    obstore.delete(store, f"reference_fits/{run_id}.npz")
    shutil.rmtree(cache.cache_root() / "reference_fits")


@pytest.mark.db
def test_replay_that_misses_needs_an_analyst_token(fake, compute_on, tokens, tmp_path):
    code, env = cli(*_fit_args(tmp_path, tokens, "--token", tokens["agent"]))
    assert code == 0, env
    run_id = env["data"]["run_id"]
    _forget_result(run_id)

    code, env = cli("replay", run_id)
    assert code == 1 and env["errors"][0]["code"] == "E_UNAUTHENTICATED", env
    code, env = cli("replay", run_id, "--token", tokens["viewer"])
    assert code == 1 and env["errors"][0]["code"] == "E_FORBIDDEN", env
    assert fake.calls == 1
    code, env = cli("replay", run_id, "--token", tokens["analyst"])
    assert code == 0 and env["data"]["match"] is True, env
    assert fake.calls == 2


@pytest.mark.db
def test_replay_that_misses_refuses_when_compute_is_disabled(fake, tokens, tmp_path, monkeypatch):
    set_compute(tmp_path, monkeypatch, enabled=True)
    code, env = cli(*_fit_args(tmp_path, tokens, "--token", tokens["agent"]))
    run_id = env["data"]["run_id"]
    _forget_result(run_id)
    set_compute(tmp_path, monkeypatch, enabled=False)
    code, env = cli("replay", run_id, "--token", tokens["analyst"])
    assert code == 2 and env["errors"][0]["code"] == "H_COMPUTE_DISABLED", env
    code, env = cli("replay", run_id, "--no-cache", "--token", tokens["analyst"])
    assert code == 2 and env["errors"][0]["code"] == "H_COMPUTE_DISABLED", env
    assert fake.calls == 1


@pytest.mark.db
def test_refit_needs_a_token_with_a_fit_role(fake, compute_on, tokens, tmp_path):
    code, env = cli(*_fit_args(tmp_path, tokens, "--token", tokens["agent"]))
    run_id = env["data"]["run_id"]
    code, env = cli("replay", run_id, "--no-cache")
    assert code == 1 and env["errors"][0]["code"] == "E_UNAUTHENTICATED"
    code, env = cli("replay", run_id, "--no-cache", "--token", tokens["viewer"])
    assert code == 1 and env["errors"][0]["code"] == "E_FORBIDDEN"
    assert fake.calls == 1

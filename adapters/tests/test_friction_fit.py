"""Long reference fits from the M2 acceptance test (D193): `--async` works with
`--engine meridian` and refuses at submission when paid compute is off, and `--json`
still reports progress on stderr."""

from __future__ import annotations

import json

import pytest
from adapter_fixtures import (
    freeze_dataset,
    install_fake,
    make_dataset,
    make_spec,
    make_tokens,
    run_job,
    set_compute,
)
from typer.testing import CliRunner

from caliper.cli.main import app

QUICK = {"chains": 2, "warmup": 30, "draws": 30, "seed": 3}


def _invoke(*args):
    res = CliRunner().invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout), res.stderr


def _spec(tmp_path) -> str:
    path = tmp_path / "spec.json"
    path.write_text(make_spec(exposure=False, sampler=QUICK).model_dump_json())
    return str(path)


@pytest.mark.db
def test_async_meridian_fit_runs_as_a_job(monkeypatch, compute_on, db_engine, tmp_path):
    fake = install_fake(monkeypatch)
    t = make_tokens("ws_async")
    sid = freeze_dataset(make_dataset(), t["ws"])
    args = ["fit", "--engine", "meridian", "--spec", _spec(tmp_path), "--snapshot", sid]
    code, env, _ = _invoke(*args, "--async", "-w", t["ws"], "--token", t["agent"])
    assert code == 0 and env["data"]["queued"] is True and fake.calls == 0, env
    info = run_job(db_engine, env["data"]["job_id"])
    assert info["status"] == "succeeded" and fake.calls == 1, info
    code, shown, _ = _invoke("runs", "show", env["data"]["run_id"], "--estimates")
    assert code == 0 and shown["data"]["status"] == "succeeded"


@pytest.mark.db
def test_async_reference_fit_is_refused_at_submission_when_compute_is_off(
    monkeypatch, db_engine, tmp_path
):
    fake = install_fake(monkeypatch)
    set_compute(tmp_path, monkeypatch, enabled=False)
    t = make_tokens("ws_async_off")
    sid = freeze_dataset(make_dataset(), t["ws"])
    args = ["fit", "--engine", "meridian", "--spec", _spec(tmp_path), "--snapshot", sid]
    code, env, _ = _invoke(*args, "--async", "-w", t["ws"], "--token", t["agent"])
    # before: queued, then failed in the worker
    assert code == 2 and env["errors"][0]["code"] == "H_COMPUTE_DISABLED", env
    assert fake.calls == 0


@pytest.mark.db
def test_json_fits_report_progress_on_stderr(monkeypatch, compute_on, db_engine, tmp_path):
    install_fake(monkeypatch)
    monkeypatch.setenv("CALIPER_PROGRESS_SECONDS", "0.01")
    t = make_tokens("ws_progress")
    sid = freeze_dataset(make_dataset(), t["ws"])
    args = ["fit", "--engine", "meridian", "--spec", _spec(tmp_path), "--snapshot", sid]
    code, env, err = _invoke(*args, "-w", t["ws"], "--token", t["agent"])
    assert code == 0, env  # stdout is still exactly one envelope
    run_id = env["data"]["run_id"]
    assert f"caliper: fit {run_id} (meridian): started" in err
    assert "about 15 on CPU for the demo" in err and "--async" in err
    assert f"caliper: fit {run_id} (meridian): done after" in err


def test_progress_ticks_and_says_when_it_failed():
    import io
    import time

    from caliper import progress

    out = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CALIPER_PROGRESS_SECONDS", "0.01")
        with pytest.raises(RuntimeError), progress.ticking("fit r1", stream=out):
            time.sleep(0.05)
            raise RuntimeError("boom")
    lines = out.getvalue().splitlines()
    assert lines[0] == "caliper: fit r1: started"
    assert any("still running" in line for line in lines)
    assert lines[-1].startswith("caliper: fit r1: failed after")

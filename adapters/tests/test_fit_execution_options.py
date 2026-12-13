"""`caliper fit` execution options and engine identity (M2 review #15, #16).

#16: `fit --async --no-cache` set CALIPER_NO_CACHE only in the submitting process, so a
separate worker read the cache. The option now travels in the job payload and the
worker applies it around that job only (D104).
#15: fits record the adapter version and compute variant, which ROI comparisons need.
Modal is faked, as in test_engine_runs.py.
"""

from __future__ import annotations

import json
import os
import uuid

import numpy as np
import pytest
from adapter_fixtures import make_dataset

from caliper.contracts import Diagnostics, ModelSpec
from caliper.engines import FitOutput
from caliper_adapters import cache as ref_cache
from caliper_adapters.meridian import MERIDIAN_VERSION
from caliper_adapters.remote import ModalEngine
from caliper_adapters.summarize import channel_estimates
from caliper_adapters.wire import dataset_from_npz, dataset_to_npz, fit_to_npz

pytestmark = pytest.mark.db


class CountingRemote:
    def __init__(self):
        self.calls = 0
        self.no_cache_seen: list[str | None] = []

    def __call__(self, engine, spec_json: str, dataset_npz: bytes) -> bytes:
        self.calls += 1
        self.no_cache_seen.append(os.environ.get(ref_cache.NO_CACHE_ENV))
        spec = ModelSpec.model_validate_json(spec_json)
        data = dataset_from_npz(dataset_npz)
        rng = np.random.default_rng(spec.sampler.seed)
        chans = [c.name for c in spec.channels]
        roi = rng.lognormal(0, 0.3, size=(spec.sampler.chains, spec.sampler.draws, len(chans)))
        roi *= data.kpi.mean() / data.spend.mean() / 10
        return fit_to_npz(
            FitOutput(
                estimates=channel_estimates("roi", roi, chans),
                diagnostics=Diagnostics(converged=True),
                draws={"roi": roi},
                engine_version=MERIDIAN_VERSION,
                wall_seconds=1.0,
            )
        )


@pytest.fixture
def remote(monkeypatch, compute_on):
    """A fake Modal, with paid compute switched on (D105) so cache misses reach it."""
    fake = CountingRemote()
    monkeypatch.setattr(ModalEngine, "remote_fit", lambda self, s, d: fake(self, s, d))
    return fake


def _cli(*args):
    from typer.testing import CliRunner

    from caliper.cli.main import app

    res = CliRunner().invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


@pytest.fixture
def fit_args(db_engine, spec, tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path}/objects")
    ws = f"ws_opts_{uuid.uuid4().hex[:6]}"
    code, env = _cli("workspace", "create", ws, "--admin", "admin@example.com")
    assert code == 0, env
    admin = env["data"]["admin_token"]
    agent = _cli("auth", "token", "--for", "agent:fitter", "-w", ws, "--token", admin)[1]
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(spec.model_dump_json())
    npz = tmp_path / "data.npz"
    npz.write_bytes(dataset_to_npz(make_dataset()))
    yield [
        "fit",
        "--engine",
        "meridian",
        "--spec",
        str(spec_path),
        "--dataset",
        str(npz),
        "-w",
        ws,
        "--token",
        agent["data"]["token"],
    ]
    # Workers claim the oldest queued job of a kind, whoever queued it: never leave ours
    # behind for another test to pick up.
    from sqlalchemy import delete
    from sqlalchemy.orm import Session

    from caliper.db.models import Job

    with Session(db_engine) as s:
        s.execute(
            delete(Job).where(Job.status == "queued", Job.payload["workspace_id"].astext == ws)
        )
        s.commit()


def test_async_no_cache_reaches_the_worker_and_only_its_job(remote, fit_args, db_engine):
    from sqlalchemy.orm import Session

    from caliper import jobs
    from caliper.db.models import Job

    code, env = _cli(*fit_args)  # fills the cache
    assert code == 0 and remote.calls == 1, env
    os.environ.pop(ref_cache.NO_CACHE_ENV, None)

    code, env = _cli(*fit_args, "--async", "--no-cache")
    assert code == 0 and env["data"]["queued"], env
    # The submitting process didn't change its own environment...
    assert ref_cache.NO_CACHE_ENV not in os.environ
    with Session(db_engine) as s:
        job = s.get(Job, env["data"]["job_id"])
        assert job.payload["options"] == {"no_cache": True}
    # ...a worker (a fresh process in production) refits instead of reading the cache,
    code, env = _cli(*fit_args, "--async")
    assert code == 0, env
    with Session(db_engine) as s:
        first = jobs.run_one(s, ["fit"])
        s.commit()
        assert first.status == "succeeded", first.error
        assert remote.calls == 2 and remote.no_cache_seen[-1] == "1"
        # and the next job, submitted without --no-cache, reads the cache again.
        second = jobs.run_one(s, ["fit"])
        s.commit()
        assert second.status == "succeeded", second.error
    assert remote.calls == 2
    assert ref_cache.NO_CACHE_ENV not in os.environ


def test_sync_no_cache_doesnt_leak_into_the_process(remote, fit_args):
    _cli(*fit_args)
    code, env = _cli(*fit_args, "--no-cache")
    assert code == 0 and env["data"]["cache_hit"] is False and remote.calls == 2
    assert ref_cache.NO_CACHE_ENV not in os.environ


def test_fit_records_engine_adapter_and_compute_identity(remote, fit_args):
    code, env = _cli(*fit_args)
    assert code == 0, env
    code, shown = _cli("runs", "show", env["data"]["run_id"])
    m = shown["data"]["manifest"]
    assert m["engine"]["version"] == MERIDIAN_VERSION
    assert m["params"]["variant"] == "cpu"
    assert m["params"]["adapter_version"] == ref_cache.ADAPTER_VERSION

from __future__ import annotations

import os

import pytest
from adapter_fixtures import make_dataset, make_spec, set_compute
from sqlalchemy import text

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset


def pytest_collection_modifyitems(config, items):
    if os.environ.get("CALIPER_RUN_MODAL") == "1":
        return
    skip = pytest.mark.skip(reason="runs on Modal; set CALIPER_RUN_MODAL=1")
    for item in items:
        if "modal" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _isolated_cache(request, tmp_path, monkeypatch):
    """Every test except real Modal fits gets its own fit cache, object store and config,
    so fakes never reach data/; paid compute is off unless a test asks for `compute_on`."""
    if request.node.get_closest_marker("modal") is None:
        monkeypatch.setenv("CALIPER_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path}/objects")
        monkeypatch.delenv("CALIPER_NO_CACHE", raising=False)
        set_compute(tmp_path, monkeypatch, enabled=False)


@pytest.fixture
def compute_on(tmp_path, monkeypatch):
    """An admin switched paid compute on (`[compute] modal_enabled = true`)."""
    return set_compute(tmp_path, monkeypatch, enabled=True)


@pytest.fixture
def agent_grant(compute_on):
    """Compute on, and an authorised agent holding a grant (for direct engine calls)."""
    from caliper.contracts import Actor
    from caliper_adapters import compute

    with compute.granted(compute.Grant(Actor(kind="agent", id="tester"), None, via="fit")):
        yield


@pytest.fixture
def dataset() -> MMMDataset:
    return make_dataset()


@pytest.fixture
def spec() -> ModelSpec:
    return make_spec()


@pytest.fixture(scope="session")
def db_engine():
    """A migrated database. Skips locally if Postgres is down; fails in CI (CALIPER_REQUIRE_DB=1)."""
    from caliper.db import get_engine, migrate

    engine = get_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("CALIPER_REQUIRE_DB") == "1":
            raise
        pytest.skip(f"Postgres unavailable: {exc}")
    migrate()
    return engine

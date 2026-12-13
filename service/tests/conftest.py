from __future__ import annotations

import os

import pytest
from sqlalchemy import text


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


@pytest.fixture
def session(db_engine):
    """A session whose work is rolled back after the test."""
    from sqlalchemy.orm import Session

    conn = db_engine.connect()
    tx = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint")
    try:
        yield s
    finally:
        s.close()
        tx.rollback()
        conn.close()


@pytest.fixture
def workspace(session):
    from datetime import date

    from caliper.config import SafetyCaps
    from caliper.workspaces import ensure_workspace, grant, set_budget

    ensure_workspace(
        session, "ws_test", "Test brand", SafetyCaps(protected_channels=["brand_search"])
    )
    grant(session, "ws_test", "approver@example.com", "approver")
    grant(session, "ws_test", "analyst@example.com", "analyst")
    for ch, b in [("meta", 1000.0), ("google", 1000.0), ("brand_search", 500.0)]:
        set_budget(session, "ws_test", ch, b, date(2026, 1, 1), source="test")
    # the workspace's current model: budget changes must cite a converged fit of it (D190).
    # Backdated, so a fit a test records (often backdated by days) is newer.
    from fit_kit import record_fit

    record_fit(session, "ws_test", run_id="fit_x", days_ago=365)
    return "ws_test"


@pytest.fixture(autouse=True)
def _no_real_ledger(monkeypatch, tmp_path_factory):  # noqa: ANN001, ANN202
    """No test may read or write the clone's shared spend ledger (D320): each gets its own,
    empty. Tests that need one set `CALIPER_LAB_LEDGER` themselves."""
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path_factory.mktemp("ledger") / "spend.json"))


@pytest.fixture(autouse=True)
def _no_real_modal(monkeypatch):  # noqa: ANN001, ANN202
    """No test may start a real Modal app: the lab's runner gets a backend that fails at
    once. Tests that exercise the runner pass their own fake backend (D280)."""
    from caliper_sim.lab import runner

    def refuse():  # noqa: ANN202
        raise AssertionError("a test reached the real Modal backend")

    monkeypatch.setattr(runner, "ModalBackend", refuse)

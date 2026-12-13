"""The demo export and the validator read "today" from one clock, in the brand's timezone
(`caliper.clock`), so `--end yesterday` passes validation on any date and wherever the
machine is. `CALIPER_TODAY` pins it for deterministic tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import pytest
from typer.testing import CliRunner

from caliper import clock
from caliper_sim.serve import main as sim


def test_today_is_the_brands_date_not_the_machines():
    moment = datetime(2026, 10, 16, 21, 46, tzinfo=UTC)  # Saturday morning in Sydney
    assert clock.today("America/New_York", now=moment) == date(2026, 10, 16)
    assert clock.today("Australia/Sydney", now=moment) == date(2026, 10, 17)


def test_caliper_today_pins_it(monkeypatch):
    monkeypatch.setenv(clock.ENV, "2027-02-28")
    assert clock.today("Australia/Sydney") == date(2027, 2, 28)


def _export_and_validate(tmp_path, *extra: str) -> dict:  # noqa: ANN001
    from caliper.cli.main import app

    out = tmp_path / "demo"
    assert sim(["export", "--world", "us_dtc", "--n-days", "60", "--end", "yesterday", *extra, "--out", str(out)]) == 0  # fmt: skip
    res = CliRunner().invoke(app, ["data", "validate", str(out), "--json"])
    env = json.loads(res.stdout)
    assert res.exit_code == 0 and env["ok"], env["errors"]
    assert "E_DATA_COMPLETE_IN_FUTURE" not in {e["code"] for e in env["errors"]}
    return env


@pytest.mark.parametrize("today", ["2026-01-01", "2026-10-17", "2027-03-01", "2028-02-29"])
def test_the_demo_validates_on_any_pinned_date(tmp_path, monkeypatch, today):
    monkeypatch.setenv(clock.ENV, today)
    env = _export_and_validate(tmp_path)
    end = date.fromisoformat(env["data"]["summary"]["complete"]["end"])
    assert end == date.fromisoformat(today) - timedelta(days=3)  # 3 days before the pull


def test_the_demo_validates_today_unpinned(tmp_path, monkeypatch):
    monkeypatch.delenv(clock.ENV, raising=False)
    _export_and_validate(tmp_path)


def test_export_today_overrides_the_clock(tmp_path, monkeypatch):
    monkeypatch.delenv(clock.ENV, raising=False)
    env = _export_and_validate(tmp_path, "--today", "2026-05-10")
    assert env["data"]["summary"]["complete"]["end"] == "2026-05-07"

"""The Meridian head-to-head runner's bookkeeping (bench/meridian-head-to-head/h2h.py, D275):
every remote result is charged and persisted, and every exclusion is reported."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

H2H = Path(__file__).resolve().parents[2] / "bench" / "meridian-head-to-head" / "h2h.py"


@pytest.fixture
def h2h(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("h2h_bench_under_test", H2H)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "WORK", tmp_path)
    saved = []
    monkeypatch.setattr(mod, "_save_meridian", lambda wid, secs, blob: saved.append((wid, secs)))
    mod._saved = saved
    return mod


def test_a_lost_call_is_charged_the_whole_timeout(h2h, tmp_path):
    status, charged = h2h.record_result("w1", TimeoutError("FunctionTimeoutError"), 3600)
    assert (status, charged) == ("failed", 3600.0)
    rec = json.loads((tmp_path / "w1" / h2h.FAILED_FILE).read_text())
    assert rec["status"] == "failed" and rec["charged_seconds"] == 3600.0
    assert "TimeoutError" in rec["reason"]


def test_ok_refused_and_error_are_charged_their_seconds(h2h, tmp_path):
    assert h2h.record_result("ok", {"status": "ok", "seconds": 12.5, "fit": b"x"}, 3600) == (
        "ok",
        12.5,
    )
    assert h2h._saved == [("ok", 12.5)]
    r = {"status": "refused", "seconds": 4.0, "reason": "ModelFittingError: collinear"}
    assert h2h.record_result("ref", r, 3600) == ("refused", 4.0)
    assert json.loads((tmp_path / "ref" / h2h.REFUSED_FILE).read_text())["status"] == "refused"
    e = {"status": "error", "seconds": 7.0, "reason": "ValueError: boom"}
    assert h2h.record_result("err", e, 3600) == ("failed", 7.0)
    assert (tmp_path / "err" / h2h.FAILED_FILE).exists()


def test_a_later_success_clears_an_earlier_failure(h2h, tmp_path):
    h2h.record_result("w", RuntimeError("container crashed"), 3600)
    h2h.record_result("w", {"status": "ok", "seconds": 1.0, "fit": b"x"}, 3600)
    assert not (tmp_path / "w" / h2h.FAILED_FILE).exists()


def test_every_exclusion_is_reported(h2h):
    all3 = dict.fromkeys(h2h.ENGINES, {})
    caliper_only = {"caliper": {}, "caliper_long": {}}
    h2h.record_result("ref", {"status": "refused", "seconds": 1.0, "reason": "EDA"}, 3600)
    h2h.record_result("lost", TimeoutError("t"), 3600)
    assert h2h.exclusion("ref", caliper_only)["status"] == "refused"
    assert h2h.exclusion("lost", caliper_only)["status"] == "failed"
    miss = h2h.exclusion("new", caliper_only)
    assert miss["status"] == "missing" and "meridian" in miss["reason"]
    assert h2h.exclusion("fine", all3) is None

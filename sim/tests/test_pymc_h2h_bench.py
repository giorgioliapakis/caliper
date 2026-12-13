"""The PyMC-Marketing head-to-head (bench/pymc-head-to-head/h2h.py, D480-D489): the committed
results rescore from the committed records, the study's $6 cap holds in the shared
ledger, every remote result is charged and recorded, and the verdict rule is D480's.
Nothing here reaches Modal."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

from caliper_sim.lab import budget

BENCH = Path(__file__).resolve().parents[2] / "bench" / "pymc-head-to-head"


def _load():
    spec = importlib.util.spec_from_file_location("pymc_h2h_under_test", BENCH / "h2h.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def h2h():
    return _load()


def _close(a, b, path="") -> None:
    """Equal, with floats to 1e-9 relative (JSON round trips)."""
    if isinstance(a, dict):
        assert set(a) == set(b), f"{path}: keys {set(a) ^ set(b)}"
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            _close(u, v, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None, f"{path}: {a} != {b}"
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a} != {b}"


def test_committed_results_rescore_from_committed_records(h2h):
    from caliper_sim.lab import loop

    committed = json.loads((BENCH / "results.json").read_text())
    fresh = json.loads(json.dumps(loop._clean(h2h.build_results(h2h.RECORDS))))
    for k in ("generated", "spend"):
        committed.pop(k)
    _close(fresh, committed)


def test_the_committed_verdicts_follow_the_rule(h2h):
    r = json.loads((BENCH / "results.json").read_text())
    for a, b in h2h.VERDICT_PAIRS:
        p = r["pooled"]["business"]["paired"][f"{a}-{b}"]
        assert r["verdicts"][f"{a}-{b}"] == h2h._verdict(p["roi_ape"], p["calib_err"])
    # the sample is the Meridian head-to-head's worlds, every business model in it
    assert r["n_worlds"] == len(r["worlds"]) >= 28
    models = {w["business_model"] for w in r["worlds"]}
    assert models >= {"b2b", "dtc", "marketplace", "mobile_app", "omnichannel", "qsr", "saas"}


@pytest.mark.parametrize(
    ("err", "cal", "want"),
    [
        ((-3.0, 1.0), (0.0, 1.0), "a better"),
        ((3.0, 1.0), (0.0, 1.0), "b better"),
        ((-3.0, 1.0), (3.0, 1.0), "mixed"),
        ((-1.9, 1.0), (1.9, 1.0), "no difference detected"),
        ((0.0, 1.0), (-2.5, 1.0), "a better"),
    ],
)
def test_the_verdict_rule(h2h, err, cal, want):
    v = h2h._verdict({"mean_diff": err[0], "se": err[1]}, {"mean_diff": cal[0], "se": cal[1]})
    assert v["verdict"] == want


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -1.0, "x", 6.01, 100.0])
def test_a_bad_or_raised_study_cap_is_refused(h2h, cap):
    with pytest.raises(budget.BudgetError):
        h2h.check_study_cap(cap)


def test_the_study_cap_is_six_dollars(h2h):
    assert h2h.PYMC_H2H_CAP_USD == 6.0
    assert h2h.check_study_cap(6.0) == 6.0
    assert h2h.check_study_cap(2.5) == 2.5


def _ledger(batches):
    budget.save_ledger({"cap_usd": budget.CAP_USD, "batches": batches})


def test_a_batch_over_the_study_cap_is_refused(h2h):
    # other studies' spend doesn't use this study's $6; this study's earlier batches do
    _ledger(
        [
            {"batch_id": "other", "measured_usd": 0, "actual_usd": 50.0, "billing_final": True},
            {
                "batch_id": "mine",
                "measured_usd": 0,
                "actual_usd": 4.0,
                "billing_final": True,
                h2h.STUDY_TAG: True,
            },
        ]
    )
    with pytest.raises(budget.BudgetError):
        h2h.reserve_batch({"batch_id": "new", "n_tasks": 1}, 2.01, h2h.PYMC_H2H_CAP_USD)
    g = h2h.reserve_batch({"batch_id": "ok", "n_tasks": 1}, 1.99, h2h.PYMC_H2H_CAP_USD)
    assert g["total_usd"] == pytest.approx(55.99)
    led = budget.load_ledger()
    assert [b for b in led["batches"] if b["batch_id"] == "ok"][0][h2h.STUDY_TAG] is True
    assert h2h.study_spent(led) == pytest.approx(5.99)
    # a lowered cap is honoured; a non-finite one never reaches the ledger
    with pytest.raises(budget.BudgetError):
        h2h.reserve_batch({"batch_id": "low", "n_tasks": 1}, 0.5, 0.0)
    with pytest.raises(budget.BudgetError):
        h2h.reserve_batch({"batch_id": "nan", "n_tasks": 1}, 0.5, float("nan"))
    assert {b["batch_id"] for b in budget.load_ledger()["batches"]} == {"other", "mine", "ok"}


def test_the_lab_cap_still_applies_under_the_study_cap(h2h):
    _ledger(
        [
            {
                "batch_id": "other",
                "measured_usd": 0,
                "actual_usd": budget.CAP_USD - 1.0,
                "billing_final": True,
            }
        ]
    )
    with pytest.raises(budget.BudgetError):
        h2h.reserve_batch({"batch_id": "new", "n_tasks": 1}, 1.5, h2h.PYMC_H2H_CAP_USD)


def test_chunks_are_sized_under_the_study_cap(h2h):
    _ledger([{"batch_id": "other", "measured_usd": 0, "actual_usd": 50.0, "billing_final": True}])
    h2h.reserve_batch({"batch_id": "b", "n_tasks": 30}, 1.0, h2h.PYMC_H2H_CAP_USD)
    n, _ = budget.reserve_chunk(
        "b",
        0.0,
        30,
        1.0,
        lambda n: 0.0,
        cap=budget.CAP_USD,
        limit=h2h.study_limit(h2h.PYMC_H2H_CAP_USD),
    )
    assert n == 6  # six worst cases of $1 fit under $6, whatever the lab has left


def test_every_remote_result_is_charged_and_recorded(h2h, tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(h2h, "_save_pymc", lambda *a: saved.append(a[2:5]))
    rec, work = tmp_path / "records", tmp_path / "work"
    st, s = h2h.record_result(rec, work, "w", "pymc", TimeoutError("FunctionTimeoutError"), 3600)
    assert (st, s) == ("failed", 3600.0)
    f = json.loads((rec / "w" / "pymc_failed.json").read_text())
    assert f["charged_seconds"] == 3600.0 and "TimeoutError" in f["reason"]
    st, s = h2h.record_result(
        rec, work, "e", "pymc_promo", {"status": "error", "seconds": 7.0, "reason": "boom"}, 3600
    )
    assert (st, s) == ("failed", 7.0) and (rec / "e" / "pymc_promo_failed.json").exists()
    st, s = h2h.record_result(
        rec, work, "w", "pymc", {"status": "ok", "seconds": 12.5, "result": {}}, 3600
    )
    assert (st, s) == ("ok", 12.5) and saved == [("w", "pymc", 12.5)]
    assert not (rec / "w" / "pymc_failed.json").exists()  # a later success clears it


def test_an_excluded_world_is_listed_with_why(h2h, tmp_path):
    w = tmp_path / "w1"
    w.mkdir()
    (w / "world.json").write_text(json.dumps({"world_id": "w1"}))
    (w / "pymc_failed.json").write_text(json.dumps({"status": "failed", "reason": "t"}))
    worlds, excluded = h2h.load_records(tmp_path)
    assert len(worlds) == 1
    why = excluded[0]["engines"]
    assert why["pymc"]["status"] == "failed"
    assert {why[e]["status"] for e in ("caliper", "caliper_converge", "pymc_promo")} == {"missing"}


def test_a_caliper_failure_is_recorded_and_the_other_worlds_still_run(h2h, tmp_path, monkeypatch):
    """D487: Caliper fits get PyMC-Marketing's failure policy. One raising fit and one
    timed-out fit are recorded with their reasons, and every other world is fitted."""
    import argparse

    import numpy as np

    from caliper_sim.lab import loop

    work, records = tmp_path / "work", tmp_path / "records"
    worlds = ["w1", "w2", "w3", "w4"]
    for w in worlds:
        (work / w).mkdir(parents=True)
        (work / w / "world.json").write_text("{}")
    monkeypatch.setattr(h2h, "set_dirs", lambda s: (work, records))

    class Spec:
        channels = [type("C", (), {"name": "tv"})()]
        controls = []
        geo_scale = None
        sampler = type("S", (), {"chains": 2, "warmup": 5, "draws": 5, "seed": 1})()

    monkeypatch.setattr(h2h, "load_world", lambda work, wid, data: (Spec, wid, {}))
    calls = []

    def fake_run(spec, wid):
        calls.append(wid)
        if wid == "w2":
            raise RuntimeError("the sampler blew up")
        if wid == "w3":
            raise loop.TooSlowError("stopped at its deadline of 3600 s", 3600.0)
        roi = np.full((2, 5, 1), 2.0)
        own = {
            "converged": False,
            "rhat_max": 1.0,
            "ess_bulk_min": 10.0,
            "ess_tail_min": 10.0,
            "problems": [],
        }
        return {"seconds": 1.0, "divergences": 0, "own": own, "roi": roi, "mroi": roi}

    monkeypatch.setattr(h2h, "run_caliper", fake_run)
    h2h.cmd_caliper(argparse.Namespace(set="main", arm="default", worlds="", force=False))
    assert calls == worlds  # the failures didn't stop the batch
    assert (records / "w1" / "caliper.json").exists() and (records / "w4" / "caliper.json").exists()
    f2 = json.loads((records / "w2" / "caliper_failed.json").read_text())
    assert f2["status"] == "failed" and "the sampler blew up" in f2["reason"]
    f3 = json.loads((records / "w3" / "caliper_failed.json").read_text())
    assert (
        f3["status"] == "failed" and f3["reason"].startswith("timeout") and f3["seconds"] == 3600.0
    )
    assert not (records / "w2" / "caliper.json").exists()
    # the report lists the failed worlds and leaves them out of every comparison
    for w in worlds:
        (records / w / "world.json").write_text(json.dumps({"world_id": w}))
    _, excluded = h2h.load_records(records)
    why = {x["world_id"]: x["engines"].get("caliper", {}).get("status") for x in excluded}
    assert why["w2"] == "failed" and why["w3"] == "failed"


def test_a_failed_rerun_replaces_the_earlier_success(h2h, tmp_path):
    """Codex, PR #48: a failed `--force` rerun (or a failed PyMC retry) must not leave the
    earlier success scored; the world is then excluded with the failure."""
    rec = tmp_path / "records"
    for engine in ("caliper", "pymc"):
        (rec / "w").mkdir(parents=True, exist_ok=True)
        (rec / "w" / f"{engine}.json").write_text(json.dumps({"status": "ok"}))
    h2h.record_failure(rec, "w", "caliper", "timeout: stopped", 3600.0)
    h2h.record_result(rec, tmp_path / "work", "w", "pymc", RuntimeError("container died"), 3600)
    assert not (rec / "w" / "caliper.json").exists() and not (rec / "w" / "pymc.json").exists()
    (rec / "w" / "world.json").write_text(json.dumps({"world_id": "w"}))
    _, excluded = h2h.load_records(rec)
    why = excluded[0]["engines"]
    assert why["caliper"]["status"] == why["pymc"]["status"] == "failed"


def test_caliper_runs_under_the_same_deadline_as_pymc(h2h):
    import sys

    sys.path.insert(0, str(BENCH))
    import h2h_modal

    assert h2h.CALIPER_TIMEOUT_S == h2h_modal.TIMEOUT_S == 3600

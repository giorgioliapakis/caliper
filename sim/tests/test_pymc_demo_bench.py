"""The PyMC-Marketing demo check (bench/pymc-head-to-head/demo.py, D488-D489): the committed
demo CSV is PyMC-Marketing's and its documented process reproduces it, the wrapper gets
the h2h's inputs, the study's $1 cap holds in the shared ledger, every remote result is
charged, and D488's rule reads the tests. Nothing here reaches Modal."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from caliper_sim.lab import budget

BENCH = Path(__file__).resolve().parents[2] / "bench" / "pymc-head-to-head"


@pytest.fixture
def demo():
    sys.path.insert(0, str(BENCH))
    spec = importlib.util.spec_from_file_location("pymc_demo_under_test", BENCH / "demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_documented_process_reproduces_the_committed_csv(demo):
    t = demo.truth()
    assert t["reproduces_csv_to"] < 1e-9
    # the example notebook's numbers: share 0.81 / 0.19 (cell 30), ROAS about 5.0 / 2.3
    assert t["share"] == pytest.approx([0.8066, 0.1934], abs=1e-4)
    assert t["roas"] == pytest.approx([4967.83, 2274.88], abs=0.01)
    assert t["adstock_alpha"] == [0.4, 0.2]
    assert t["saturation_beta"] == pytest.approx([3000 / t["y_max"], 2000 / t["y_max"]])


def test_a_changed_csv_is_refused(demo, tmp_path):
    p = tmp_path / "mmm_example.csv"
    p.write_bytes(demo.CSV.read_bytes().replace(b"3984.66", b"3984.67"))
    with pytest.raises(ValueError, match="pinned"):
        demo.read_csv(p)


def test_the_wrapper_gets_the_h2h_inputs(demo):
    d = demo.dataset()
    assert (d.kpi.shape, d.spend.shape, d.controls.shape) == ((1, 179), (1, 179, 2), (1, 179, 2))
    assert d.channels == ["x1", "x2"] and d.control_names == ["event_1", "event_2"]
    raw = demo.read_csv()
    assert np.array_equal(d.spend[0, :, 1], raw["x2"]) and np.array_equal(d.kpi[0], raw["y"])
    cfg = demo.wrapper_config("quickstart")
    # the keys `h2h.cmd_pymc` sends `fit_world`
    assert set(cfg) == {"channels", "controls", "revenue_per_kpi", "seed", "priors"}
    assert cfg["seed"] == 327 and cfg["revenue_per_kpi"] == 1.0


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -1.0, "x", 1.01, 6.0])
def test_a_bad_or_raised_study_cap_is_refused(demo, cap):
    with pytest.raises(budget.BudgetError):
        demo.check_study_cap(cap)


def _ledger(batches):
    budget.save_ledger({"cap_usd": budget.CAP_USD, "batches": batches})


def test_a_batch_over_the_study_cap_is_refused(demo):
    _ledger(
        [
            {"batch_id": "other", "measured_usd": 0, "actual_usd": 86.0, "billing_final": True},
            {
                "batch_id": "mine",
                "measured_usd": 0,
                "actual_usd": 0.6,
                "billing_final": True,
                demo.STUDY_TAG: True,
            },
        ]
    )
    with pytest.raises(budget.BudgetError):
        demo.reserve_batch({"batch_id": "new", "n_tasks": 1}, 0.41, demo.PYMC_DEMO_CAP_USD)
    demo.reserve_batch({"batch_id": "ok", "n_tasks": 1}, 0.39, demo.PYMC_DEMO_CAP_USD)
    assert demo.study_spent(budget.load_ledger()) == pytest.approx(0.99)


def test_chunks_are_sized_under_the_study_cap(demo):
    _ledger([{"batch_id": "other", "measured_usd": 0, "actual_usd": 86.0, "billing_final": True}])
    demo.reserve_batch({"batch_id": "b", "n_tasks": 4}, 0.1, demo.PYMC_DEMO_CAP_USD)
    worst = demo.worst_usd("fit_world", 1.5)
    assert worst == pytest.approx(0.3798, abs=1e-4)
    n, _ = budget.reserve_chunk(
        "b", 0.0, 4, worst, lambda n: 0.0, cap=budget.CAP_USD, limit=demo.study_limit(1.0)
    )
    assert n == 2  # two hour-long worst cases fit under $1, three don't


def _ok_result(n=8):
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        roi=rng.normal(1, 0.1, (2, n, 2)),
        **{f"p__{p}": rng.random((2, n, 1, 2)) for p in ("adstock_alpha", "saturation_lam")},
    )
    return {"status": "ok", "seconds": 30.0, "result": {"draws": buf.getvalue(), "divergences": 0}}


def test_every_remote_result_is_charged_and_recorded(demo, tmp_path):
    st, s = demo.save_record("wrapper_qs", "fit_world", TimeoutError("x"), tmp_path)
    assert (st, s) == ("failed", 3600.0) and (tmp_path / "wrapper_qs.failed.json").exists()
    st, s = demo.save_record("notebook", "fit_notebook", TimeoutError("x"), tmp_path)
    assert (st, s) == ("failed", 900.0)
    st, s = demo.save_record(
        "notebook", "fit_notebook", {"status": "error", "seconds": 4.0}, tmp_path
    )
    assert (st, s) == ("failed", 4.0)
    st, s = demo.save_record("wrapper_qs", "fit_world", _ok_result(), tmp_path)
    assert (st, s) == ("ok", 30.0)
    assert not (tmp_path / "wrapper_qs.failed.json").exists()  # a later success clears it
    draws = demo.load_arm("wrapper_qs", tmp_path)
    # (chain, draw, geo, channel) flattened to (chain x draw, channel)
    assert draws["p__adstock_alpha"].shape == (16, 2) and draws["roi"].shape == (16, 2)


class _FakeFn:
    """A Modal function stand-in: every call is a 10 s success; records each chunk."""

    def __init__(self, calls: list, name: str):
        self.calls, self.name = calls, name

    def starmap(self, inputs, **_kw):
        self.calls.append((self.name, [i[0] for i in inputs]))
        return [_ok_result() for _ in inputs]


def test_a_partial_chunk_does_not_drop_the_rest_of_its_group(demo, tmp_path, monkeypatch):
    """Review fix: under a cap that fits one hour-long worst case at a time, the two
    wrapper arms run one chunk each; before, the second was silently dropped."""
    import argparse
    import contextlib
    import types

    _ledger([])
    calls: list = []
    real = sys.modules.get("h2h_modal") or importlib.import_module("h2h_modal")
    fake_hm = types.SimpleNamespace(
        TIMEOUT_S=real.TIMEOUT_S,
        DEMO_TIMEOUT_S=real.DEMO_TIMEOUT_S,
        app=types.SimpleNamespace(app_id="ap-test", run=contextlib.nullcontext),
        fit_world=_FakeFn(calls, "fit_world"),
        fit_notebook=_FakeFn(calls, "fit_notebook"),
    )
    fake_modal = types.SimpleNamespace(enable_output=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, "h2h_modal", fake_hm)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(demo, "RECORDS", tmp_path)
    demo.cmd_run(argparse.Namespace(cap=0.5, force=False))
    assert calls == [
        ("fit_notebook", ["notebook", "notebook_tscaled"]),
        ("fit_world", ["wrapper_qs"]),
        ("fit_world", ["wrapper_default"]),
    ]
    assert {p.stem for p in tmp_path.glob("*.json")} == {a[0] for a in demo.ARMS}
    led = budget.load_ledger()
    (b,) = [b for b in led["batches"] if b.get(demo.STUDY_TAG)]
    assert (b["n_done"], b["n_failed"], b["reserved_usd"]) == (4, 0, 0.0)
    assert "stopped" not in b


def test_no_room_stops_every_group(demo, tmp_path, monkeypatch):
    """A cap that fits the notebook arms but no hour-long worst case stops the batch,
    recorded as stopped, without dispatching a wrapper arm."""
    import argparse
    import contextlib
    import types

    _ledger([])
    calls: list = []
    real = sys.modules.get("h2h_modal") or importlib.import_module("h2h_modal")
    fake_hm = types.SimpleNamespace(
        TIMEOUT_S=real.TIMEOUT_S,
        DEMO_TIMEOUT_S=real.DEMO_TIMEOUT_S,
        app=types.SimpleNamespace(app_id="ap-test", run=contextlib.nullcontext),
        fit_world=_FakeFn(calls, "fit_world"),
        fit_notebook=_FakeFn(calls, "fit_notebook"),
    )
    monkeypatch.setitem(sys.modules, "h2h_modal", fake_hm)
    monkeypatch.setitem(
        sys.modules, "modal", types.SimpleNamespace(enable_output=contextlib.nullcontext)
    )
    monkeypatch.setattr(demo, "RECORDS", tmp_path)
    demo.cmd_run(argparse.Namespace(cap=0.3, force=False))
    assert calls == [("fit_notebook", ["notebook", "notebook_tscaled"])]
    (b,) = [b for b in budget.load_ledger()["batches"] if b.get(demo.STUDY_TAG)]
    assert b["stopped"] == "cap" and b["n_done"] == 2


def _s(means, sds):
    return {"mean": list(means), "sd": list(sds)}


def test_the_reproduction_rule(demo):
    ref = {k: _s((1.0, 2.0), (0.1, 0.5)) for k in (*demo.PARAMS, "roas")}
    near = {k: _s((1.09, 1.6), (0.1, 0.5)) for k in (*demo.PARAMS, "roas")}
    assert demo.within(near, ref)["reproduces"]
    far = {**near, "roas": _s((1.0, 2.6), (0.1, 0.5))}
    w = demo.within(far, ref)
    assert not w["reproduces"] and w["gap_sd"]["roas"][1] == pytest.approx(1.2)


@pytest.mark.parametrize(
    ("t2", "t3b", "t4", "want"),
    [
        (True, True, True, "reproduces"),
        (False, True, True, "differs through the trend scaling only"),
        (False, False, True, "does not reproduce"),
        (True, True, False, "wrapper ROI arithmetic differs from the package's"),
    ],
)
def test_the_verdict_follows_d488(demo, t2, t3b, t4, want):
    tests = {
        "T2_wrapper_qs_vs_notebook": {"reproduces": t2},
        "T3b_wrapper_qs_vs_notebook_tscaled": {"reproduces": t3b},
        "T4_roi_formula": {"passes": t4},
    }
    assert demo.verdict(tests) == want


def test_committed_results_rescore_from_committed_records(demo):
    if not demo.RESULTS.exists():
        pytest.skip("no committed demo results yet")
    from caliper_sim.lab import loop

    committed = json.loads(demo.RESULTS.read_text())
    fresh = json.loads(json.dumps(loop._clean(demo.build_results())))
    for k in ("generated", "spend"):
        committed.pop(k)
    assert json.dumps(fresh, sort_keys=True) == json.dumps(committed, sort_keys=True)

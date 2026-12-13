"""The PyMC-Marketing multi-region check (bench/pymc-head-to-head/geo_demo.py, D490-D491):
the committed example data and true parameters are PyMC-Marketing's, the dataset keeps
every region and week in order, the study's $1 cap holds in the shared ledger, every arm
is charged and recorded, D490's rule reads the tests, and the wrapper's ROI arithmetic
sums over regions and applies revenue per KPI (the count-KPI path). Nothing here reaches
Modal."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from caliper_sim.lab import budget

BENCH = Path(__file__).resolve().parents[2] / "bench" / "pymc-head-to-head"


@pytest.fixture
def geo():
    sys.path.insert(0, str(BENCH))
    spec = importlib.util.spec_from_file_location("pymc_geo_under_test", BENCH / "geo_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_committed_files_are_pymc_marketings(geo):
    t = geo.truth()
    assert t["draw"] == {"chain": 0, "draw": 9}
    # (geo, channel); the file stores beta as (channel, geo)
    assert np.allclose(t["adstock_alpha"], [[0.4352, 0.5118], [0.0547, 0.3991]], atol=1e-4)
    assert np.allclose(t["saturation_beta"], [[0.2568, 0.1226], [0.2642, 0.1234]], atol=1e-4)
    assert np.allclose(t["saturation_lam"][0], [0.3377, 0.5898], atol=1e-4)


def test_a_changed_file_is_refused(geo, tmp_path, monkeypatch):
    p = tmp_path / "x.csv"
    p.write_bytes(geo.CSV.read_bytes() + b"\n")
    monkeypatch.setattr(geo, "CSV", p)
    with pytest.raises(ValueError, match="pinned"):
        geo.rows()


def test_the_dataset_keeps_every_region_and_week(geo):
    d = geo.dataset()
    assert d.geos == ["geo_a", "geo_b"] and d.channels == ["x1", "x2"]
    assert (d.kpi.shape, d.spend.shape, d.controls.shape) == ((2, 159), (2, 159, 2), (2, 159, 2))
    assert d.dates == sorted(d.dates)
    rows = geo.rows()
    r = next(r for r in rows if r["geo"] == "geo_b" and r["date"] == str(d.dates[10]))
    assert d.kpi[1, 10] == float(r["y"]) and d.spend[1, 10, 1] == float(r["x2"])
    # the notebook's printed scales are its per-region data maxima
    s = geo.scales(d)
    assert np.allclose(s["notebook_channel"], geo.DOCUMENTED_SCALES["channel"])
    assert np.allclose(s["notebook_target"], geo.DOCUMENTED_SCALES["target"])
    assert np.allclose(s["wrapper_target"], 13812.08025674)


def test_a_duplicated_or_missing_row_is_refused(geo):
    import geo_fit

    rows = geo.rows()
    with pytest.raises(ValueError, match="duplicate"):
        geo_fit.dataset_from_rows([*rows, rows[0]])
    with pytest.raises(ValueError, match="every region"):
        geo_fit.dataset_from_rows(rows[1:])


def test_the_study_cap_and_tag(geo):
    assert geo.STUDY_TAG == "pymc_geo" and geo.PYMC_GEO_CAP_USD == 1.0
    with pytest.raises(budget.BudgetError):
        geo.demo.check_study_cap(1.01)


class _FakeInc:
    """`mmm.incrementality` stand-in: contribution 100 x factor-weight per region."""

    def compute_incremental_contribution(self, frequency, counterfactual_spend_factor=0.0):
        import xarray as xr

        assert frequency == "all_time"
        base = np.array([[10.0, 20.0, 99.0], [30.0, 40.0, 99.0]])  # (geo, channel)
        if counterfactual_spend_factor:
            base = base * 0.01 * 0.5  # the extra 1% of spend brings half the average
        v = np.broadcast_to(base, (1, 2, 1, 2, 3))
        return xr.DataArray(
            v,
            dims=("chain", "draw", "date", "geo", "channel"),
            coords={"channel": ["x1", "x2", "x3"]},
        )


@pytest.mark.parametrize("rpk", [1.0, 2.5])
def test_roi_sums_over_regions_and_applies_revenue_per_kpi(rpk):
    """The wrapper's ROI: incremental KPI summed over regions, times revenue per KPI, over
    spend summed over regions and weeks. With rpk != 1 this is the count-KPI path (D490:
    PyMC-Marketing 1.3.0 has no count-KPI example to run it against)."""
    sys.path.insert(0, str(BENCH))
    import pymc_fit

    spend = np.zeros((2, 3, 3))
    spend[0, :, 0], spend[1, :, 0] = 1.0, 3.0  # x1: 3 + 9 = 12
    spend[0, :, 1], spend[1, :, 1] = 2.0, 2.0  # x2: 6 + 6 = 12
    spend[:, :, 2] = 5.0
    data = types.SimpleNamespace(spend=spend, channels=["x1", "x2", "x3"])
    roi, mroi = pymc_fit.roi_draws(_FakeInc(), data, ["x1", "x2"], rpk)
    assert roi.shape == (1, 2, 2)
    assert np.allclose(roi[0, 0], [rpk * 40 / 12, rpk * 60 / 12])
    assert np.allclose(mroi[0, 0], 0.5 * roi[0, 0])


def _rng_draws(shape_tail, rng, n=8):
    return rng.random((2, n, *shape_tail)) + 0.1


def _geo_result(rng, consistent=True, n=8):
    spend = np.asarray(_geo_spend(), float)
    roas_geo = _rng_draws((2, 2), rng, n)
    mroas_geo = roas_geo * 0.5
    w = spend / spend.sum(axis=0)
    roi = (roas_geo * w).sum(axis=2)
    mroi = (mroas_geo * w).sum(axis=2)
    if not consistent:
        roi = roi * 1.01
    arrays = {
        "roi": roi,
        "mroi": mroi,
        "roas_geo": roas_geo,
        "mroas_geo": mroas_geo,
        "p__adstock_alpha": _rng_draws((2, 2), rng, n),
        "p__saturation_lam": _rng_draws((2,), rng, n),
        "p__saturation_beta": _rng_draws((2, 2), rng, n),
        "p__unrecorded": _rng_draws((2,), rng, n),
    }
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return {
        "status": "ok",
        "seconds": 20.0,
        "result": {
            "draws": buf.getvalue(),
            "param_dims": {
                "adstock_alpha": ["geo", "channel"],
                "saturation_lam": ["channel"],
                "saturation_beta": ["channel", "geo"],
            },
            "divergences": 0,
        },
    }


_SPEND = None


def _geo_spend():
    global _SPEND
    if _SPEND is None:
        sys.path.insert(0, str(BENCH))
        spec = importlib.util.spec_from_file_location("_g", BENCH / "geo_demo.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SPEND = mod.dataset().spend.sum(axis=1)  # (G, C)
    return _SPEND


def test_records_keep_only_the_compared_arrays_in_float32(geo, tmp_path, monkeypatch):
    monkeypatch.setattr(geo, "RECORDS", tmp_path)
    st, s = geo.save("notebook", "fit_geo_notebook", _geo_result(np.random.default_rng(0)))
    assert (st, s) == ("ok", 20.0)
    draws, meta = geo.load("notebook")
    assert "p__unrecorded" not in draws
    assert draws["roas_geo"].shape == (16, 2, 2) and draws["roas_geo"].dtype == np.float32
    assert meta["param_dims"]["saturation_beta"] == ["channel", "geo"]
    st, s = geo.save("wrapper_qs", "fit_world", TimeoutError("x"))
    assert (st, s) == ("failed", 3600.0)
    st, s = geo.save("notebook_via_wrapper", "fit_geo_notebook", TimeoutError("x"))
    assert (st, s) == ("failed", 900.0)


def test_parameters_are_read_by_their_dims(geo):
    a = np.arange(8.0).reshape(2, 2, 2)  # (n, x, y)
    assert np.array_equal(geo.to_gc(a, ["geo", "channel"]), a)
    assert np.array_equal(geo.to_gc(a, ["channel", "geo"]), a.transpose(0, 2, 1))
    lam = np.array([[1.0, 2.0]])
    assert geo.to_gc(lam, ["channel"]).tolist() == [[[1.0, 2.0], [1.0, 2.0]]]
    assert geo.to_gc(lam, ["geo"]).tolist() == [[[1.0, 1.0], [2.0, 2.0]]]
    with pytest.raises(ValueError):
        geo.to_gc(a, ["date", "geo"])


def test_the_roi_formula_check(geo, tmp_path, monkeypatch):
    monkeypatch.setattr(geo, "RECORDS", tmp_path)
    rng = np.random.default_rng(1)
    geo.save("notebook", "fit_geo_notebook", _geo_result(rng))
    geo.save("notebook_via_wrapper", "fit_geo_notebook", _geo_result(rng, consistent=False))
    good = geo.roi_formula(geo.load("notebook")[0])
    bad = geo.roi_formula(geo.load("notebook_via_wrapper")[0])
    assert good["passes"] and good["max_rel_diff"]["roi"] < 1e-6
    assert not bad["passes"] and bad["max_rel_diff"]["roi"] == pytest.approx(0.01, rel=1e-3)


def _s(means, sds):
    return {"mean": list(means), "sd": list(sds)}


def test_the_reproduction_rule(geo):
    ref = {"roi": _s([1.0, 2.0], [0.1, 0.5])}
    assert geo.gaps({"roi": _s([1.09, 2.45], [9, 9])}, ref, ["roi"])["reproduces"]
    out = geo.gaps({"roi": _s([1.0, 2.6], [9, 9])}, ref, ["roi"])
    assert not out["reproduces"] and out["max_gap_sd"] == pytest.approx(1.2)


@pytest.mark.parametrize(
    ("t2", "t4", "want"),
    [
        (True, [True, True], "the multi-region plumbing reproduces"),
        (False, [True, True], "the multi-region plumbing does not reproduce"),
        (True, [True, False], "wrapper ROI arithmetic differs from the package's"),
        (None, [True, True], "incomplete"),
    ],
)
def test_the_verdict_follows_d490(geo, t2, t4, want):
    tests = {
        "T2_plumbing": None if t2 is None else {"reproduces": t2},
        "T4_roi_formula": {f"a{i}": {"passes": p} for i, p in enumerate(t4)},
    }
    assert geo.verdict(tests) == want


def _fake_modal(geo, monkeypatch, calls, tmp_path):
    real = sys.modules.get("h2h_modal") or importlib.import_module("h2h_modal")

    class Fn:
        def __init__(self, name):
            self.name = name

        def starmap(self, inputs, **_kw):
            calls.append((self.name, [i[0] for i in inputs]))
            return [_geo_result(np.random.default_rng(len(calls))) for _ in inputs]

    fake_hm = types.SimpleNamespace(
        TIMEOUT_S=real.TIMEOUT_S,
        DEMO_TIMEOUT_S=real.DEMO_TIMEOUT_S,
        app=types.SimpleNamespace(app_id="ap-test", run=contextlib.nullcontext),
        fit_world=Fn("fit_world"),
        fit_geo_notebook=Fn("fit_geo_notebook"),
    )
    monkeypatch.setitem(sys.modules, "h2h_modal", fake_hm)
    monkeypatch.setitem(
        sys.modules, "modal", types.SimpleNamespace(enable_output=contextlib.nullcontext)
    )
    monkeypatch.setattr(geo, "RECORDS", tmp_path)


def test_the_run_charges_every_arm_under_the_cap(geo, tmp_path, monkeypatch):
    budget.save_ledger({"cap_usd": budget.CAP_USD, "batches": []})
    calls: list = []
    _fake_modal(geo, monkeypatch, calls, tmp_path)
    geo.cmd_run(argparse.Namespace(cap=1.0, force=False))
    assert calls == [
        ("fit_geo_notebook", ["notebook", "notebook_via_wrapper"]),
        ("fit_world", ["wrapper_qs", "wrapper_default"]),
    ]
    (b,) = [b for b in budget.load_ledger()["batches"] if b.get("pymc_geo")]
    assert (b["n_done"], b["n_failed"], b["reserved_usd"]) == (4, 0, 0.0)
    assert b["batch_id"].startswith("pymcgeo_")
    # a second run has nothing to do
    geo.cmd_run(argparse.Namespace(cap=1.0, force=False))
    assert len(calls) == 2


def test_a_tight_cap_stops_before_the_wrapper_arms(geo, tmp_path, monkeypatch):
    budget.save_ledger({"cap_usd": budget.CAP_USD, "batches": []})
    calls: list = []
    _fake_modal(geo, monkeypatch, calls, tmp_path)
    geo.cmd_run(argparse.Namespace(cap=0.3, force=False))
    assert calls == [("fit_geo_notebook", ["notebook", "notebook_via_wrapper"])]
    (b,) = [b for b in budget.load_ledger()["batches"] if b.get("pymc_geo")]
    assert b["stopped"] == "cap" and b["n_done"] == 2


def test_the_wrapper_arms_get_the_h2h_inputs(geo):
    arm, cfg, npz = geo.make_inputs("wrapper_qs", "fit_world", "quickstart")
    assert set(cfg) == {"channels", "controls", "revenue_per_kpi", "seed", "priors"}
    assert cfg["priors"] == "quickstart" and cfg["revenue_per_kpi"] == 1.0
    assert cfg["seed"] == geo.SEED and isinstance(npz, bytes)
    arm, csv_bytes, via = geo.make_inputs("notebook_via_wrapper", "fit_geo_notebook", True)
    assert via is True and csv_bytes == geo.CSV.read_bytes()


def test_committed_results_rescore_from_committed_records(geo):
    if not geo.RESULTS.exists():
        pytest.skip("no committed run yet (D490 is pre-registered before the run)")
    from caliper_sim.lab import loop

    committed = json.loads(geo.RESULTS.read_text())
    fresh = json.loads(json.dumps(loop._clean(geo.build_results())))
    for k in ("generated", "spend"):
        committed.pop(k)
    assert json.dumps(fresh, sort_keys=True) == json.dumps(committed, sort_keys=True)


def test_identical_draws_covers_every_t2_array(geo):
    """Review fix: a change in any array behind T2 (here lam, then a missing ratio)
    breaks `identical_draws`, not only ROI and alpha."""
    rng = np.random.default_rng(3)
    a = {k: rng.random((4, 2)) for k in geo.T2_ARRAYS}
    b = {k: v.copy() for k, v in a.items()}
    assert geo.identical(a, b)
    b["p__saturation_lam"][0, 0] += 1e-9
    assert not geo.identical(a, b)
    b = {k: v.copy() for k, v in a.items() if k != "mroas_geo"}
    assert not geo.identical(a, b)

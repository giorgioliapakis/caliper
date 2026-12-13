"""The experiment-loop study (bench/exploop, D636): its product side hands the product only
what a brand would, its tests and picks are what was registered, its scorer reads the
final exam's definitions, and its committed results are what its records rescore to."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from caliper_sim.lab.same import assert_same

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "bench" / "exploop"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sc():
    return _load("exploop_score")


@pytest.fixture(scope="module")
def xw():
    return _load("exploop_world")


@pytest.fixture(scope="module")
def xp():
    # the product module blocks the simulator and the evaluator in its own process only;
    # importing it here must not install that block
    before = list(sys.meta_path)
    mod = _load("exploop_product")
    assert sys.meta_path == before
    return mod


# --- the product side ------------------------------------------------------------------------


def _job(**kw):
    return {"stage": "fit", "files_b64": "", "shipped": {}, "sampler_seed": 1, **kw}


def test_the_product_refuses_what_a_brand_would_not_hand_over(xp):
    xp.check_job(_job(experiments=[{"experiment_id": "e", "channel": "a", "estimate": 1.0,
                                    "ci_low": 0.5, "ci_high": 1.5, "ci_level": 0.9}], voi=True))  # fmt: skip
    with pytest.raises(ValueError, match="may not see"):
        xp.check_job(_job(truth={"a": 1.0}))
    with pytest.raises(ValueError, match="may not see"):
        xp.check_job(_job(experiments=[{"experiment_id": "e", "channel": "a", "estimate": 1.0,
                                        "ci_low": 0.5, "ci_high": 1.5, "true_iroas": 1.1}]))  # fmt: skip
    with pytest.raises(ValueError, match="lacks"):
        xp.check_job({"stage": "fit", "files_b64": ""})


def test_a_readout_is_dated_to_the_whole_fitted_window(xp):
    wk = SimpleNamespace(dates=[date(2026, 1, 5) + timedelta(days=7 * i) for i in range(10)])
    (row,) = xp.experiment_rows([{"experiment_id": "voi0_a", "channel": "a", "estimate": 2.0,
                                  "ci_low": 1.0, "ci_high": 3.0, "ci_level": 0.9}], wk)  # fmt: skip
    assert row["start_date"] == date(2026, 1, 5)
    assert row["end_date"] == date(2026, 1, 5) + timedelta(days=7 * 10 - 1)
    assert row["unit"] == "roi" and row["kpi_name"] == xp.KPI_NAME and row["channel_id"] == "a"


# --- the picks and the tests ------------------------------------------------------------------


def test_voi_picks_the_first_ranked_channel_a_test_can_hold_out(xw):
    rec = {"voi": {"ran": True, "order": [["tv"], ["social", "search"], ["search"], ["social"]]}}
    assert xw.voi_pick(rec, ["search", "social"]) == "social"
    assert xw.voi_pick(rec, ["search", "social"], exclude=("social",)) == "search"
    assert xw.voi_pick(rec, ["display"]) is None
    assert xw.voi_pick({"voi": {"ran": False}}, ["search"]) is None


def test_the_random_pick_is_seeded_by_the_world_and_uniform(xw):
    chans = ["a", "b", "c", "d"]
    assert xw.random_pick("s", "k", chans) == xw.random_pick("s", "k", list(reversed(chans)))
    picks = [xw.random_pick("s", f"k{i}", chans) for i in range(4000)]
    counts = np.array([picks.count(c) for c in chans])
    assert counts.min() > 900 and counts.max() < 1100
    assert xw.random_pick("s", "k", []) is None


def test_an_offsim_world_spreads_each_week_over_its_days(xw):
    ext = SimpleNamespace(
        geo_ids=["g1", "g2"],
        channels=["a", "b"],
        kpi=lambda s: s.sum(axis=1) * 2.0 + 10.0,  # (G, T)
    )
    spend = np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)
    w = xw.OffsimWorld(ext, spend)
    k = w.kpi.to_pandas()
    m = w.media.to_pandas()
    assert len(k) == 2 * 21
    weekly = ext.kpi(spend)
    for g, gid in enumerate(ext.geo_ids):
        d = k[k.geo_id == gid].value.to_numpy().reshape(3, 7).sum(axis=1)
        assert np.allclose(d, weekly[g])
    a = m[(m.geo_id == "g2") & (m.channel_id == "b")].spend.to_numpy().reshape(3, 7).sum(axis=1)
    assert np.allclose(a, spend[1, 1])


def test_a_readout_row_carries_no_truth(xw):
    test = {"channel": "a", "true_iroas": 9.0, "true_lift": 1.0,
            "readout": {"estimate": 2.0, "ci_low": 1.0, "ci_high": 3.0, "ci_level": 0.9,
                        "method": "ratio", "significant": True}}  # fmt: skip
    row = xw.readout_row(test, "voi0")
    assert set(row) == {"experiment_id", "channel", "estimate", "ci_low", "ci_high", "ci_level"}
    assert xw.readout_row({"channel": "a", "readout": None}, "voi0") is None


# --- the scorer ---------------------------------------------------------------------------------


def test_the_tested_widening_is_the_interval_tables_formula(sc):
    from caliper import interval_calibration as ic

    lo, hi = sc._widen(1.0, 4.0, 0.3, 0.5)
    c, h = math.log(2.0), math.log(2.0)
    assert lo == pytest.approx(math.exp(c - math.sqrt(h * h + (ic.Z90 * 0.3) ** 2)))
    assert hi == pytest.approx(math.exp(c + math.sqrt(h * h + (ic.Z90 * 0.5) ** 2)))
    assert sc._widen(0.0, 4.0, 0.3, 0.3) is None


TRUTH = {"a": 2.0, "b": 1.0, "c": 0.0}


def _claim(c, lo, hi, med):
    return {"channel": c, "median": med, "mean": med, "ci_low": lo, "ci_high": hi,
            "cal_low": lo / 2, "cal_high": hi * 2}  # fmt: skip


def _fit(claims, cal=None):
    return {"status": "ok", "claims": claims, "shape": [4, 52, 3], "calibration": cal,
            "fit": {"rhat_max": 1.0,
                    "evaluator_diagnostics": {"rhat_max": 1.001, "ess_bulk_min": 900.0}},
            "replan": None}  # fmt: skip


def _fixture(tmp: Path) -> Path:
    """Two worlds: one core with arms A and B (B tests `a`), one off-simulator whose test
    gave no readout (B falls back to A), `c` its zero-effect channel."""
    ws = [
        {"key": "core.x.dtc.0", "part": "core", "family": "caliper-sim",
         "business_model": "dtc", "index": 0, "seed": 1},
        {"key": "offsim.pmx.0", "part": "offsim", "family": "pmx",
         "business_model": "pmx", "index": 0, "seed": 2},
    ]  # fmt: skip
    d = tmp / "runs" / "tiny"
    (d / "records").mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"worlds": ws, "salt": "t"}))
    chans = {c: {"roi": t, "spend": 100.0} for c, t in TRUTH.items()}
    a_claims = [_claim("a", 0.5, 1.0, 0.7), _claim("b", 0.8, 1.25, 1.0), _claim("c", 0, 1, 0.1)]
    b_claims = [_claim("a", 1.8, 2.4, 2.1), *a_claims[1:]]
    cal = {"channels": [{"channel": "a", "roi": 2.1, "roi_se": 0.2}]}
    truth = {"status": "ok", "truth": {"fitted": {"channels": chans}}, "replan": {}}
    plan_a = {"shipped": {"regret_pct": 5.0, "true_profit": -50.0}, "ungated": None,
              "best_profit": 100.0, "planned_spend": 1000.0}  # fmt: skip
    recs = [
        {"key": ws[0]["key"], "status": "ok", "fits": {"A": _fit(a_claims), "B": _fit(b_claims, cal)},
         "truth": {**truth, "null_channel": None, "replan": {"A": plan_a}}, "tests": {},
         "choice": {}},
        {"key": ws[1]["key"], "status": "ok", "fits": {"A": _fit(a_claims)},
         "truth": {**truth, "null_channel": "c"}, "tests": {}, "choice": {}},
    ]  # fmt: skip
    for r in recs:
        (d / "records" / f"{r['key']}.json").write_text(json.dumps(r))
    return tmp / "runs"


def test_the_scorer_reads_the_exams_definitions(sc, tmp_path):
    root = _fixture(tmp_path)
    tbl = {"tested": {"tau_low": 0.0, "tau_high": 0.0}, "untested_table": None}
    res = sc.score("tiny", tbl, root=root)
    a, b, braw = res["arms"]["A/shipped"], res["arms"]["B/refit"], res["arms"]["B/raw"]
    # A's shipped interval (cal) holds a? [0.25, 2.0]: yes; b [0.4, 2.5]: yes
    assert a["coverage"]["mean"] == 1.0
    # B's tested channel with tau 0 is its raw interval [1.8, 2.4], holding 2.0
    assert b["coverage_tested"] == {"share": 1.0, "x": 1, "n": 1, "lo": pytest.approx(0.025),
                                    "hi": 1.0}  # fmt: skip
    assert b["width_tested"]["median"] == pytest.approx(2.4 / 1.8)
    # the off-simulator world's B is A's fit (no readout): counted, flagged
    assert b["fallback"] == 1 and braw["fallback"] == 1
    # world loss: B's estimate of a moved from 0.7 to 2.1 (truth 2)
    assert res["paired"]["B-A"]["tested_gain"]["mean"] < 0
    assert res["primary"]["P1_tested_width"]["pass"] is True
    assert res["completeness"]["complete"] and res["primary"]["verdict"] in ("PASS", "FAIL")
    # re-plan, the exam's rule: A's plan lost 5% of planned spend; B gave no valid plan, so
    # the brand kept its plan (regret 0, capture 0); D's re-plan is never scored
    assert res["arms"]["A/shipped"]["regret_shipped"]["mean"] == 5.0
    assert res["arms"]["B/raw"]["regret_shipped"]["mean"] == 0.0
    assert res["arms"]["A/shipped"]["capture_shipped"]["mean"] == -0.5
    assert res["arms"]["B/raw"]["capture_shipped"]["mean"] == 0.0
    assert res["arms"]["D/raw"]["regret_shipped"] is None


def test_an_incomplete_holdout_is_neither_a_pass_nor_a_fail(sc, tmp_path):
    root = _fixture(tmp_path)
    (root / "tiny" / "records" / "offsim.pmx.0.json").unlink()
    tbl = {"tested": {"tau_low": 0.0, "tau_high": 0.0}, "untested_table": None}
    res = sc.score("tiny", tbl, root=root)
    assert res["completeness"]["complete"] is False
    assert res["primary"]["verdict"] == "INCOMPLETE"


@pytest.mark.parametrize("path", sorted((HERE / "runs").glob("*/manifest.json")))
def test_committed_manifests_hold_dev_seeds_only(path):
    body = json.loads(path.read_text())
    assert body["worlds"] and all(w["seed"] < 2**31 for w in body["worlds"])


@pytest.mark.parametrize("path", sorted((HERE / "runs").glob("*/results.json")))
def test_committed_results_are_what_the_records_rescore_to(sc, path):
    want = json.loads(path.read_text())
    if "d639" in want:  # D639's confirmatory holdout, scored by its own registered scorer
        got = _load("hold2").score(path.parent.name)
        got = json.loads(json.dumps(got, sort_keys=True, default=float))
        assert_same(got, want)
        return
    ref = want.get("table_file")
    tbl = None if ref is None else json.loads((ROOT / ref["path"]).read_text())
    got = json.loads(json.dumps(sc.score(path.parent.name, tbl), sort_keys=True, default=float))
    want.pop("table_file", None)
    assert_same(got, want)  # D638: floats to 1e-9, all else exact


def test_a_run_the_budget_stopped_is_incomplete(sc, tmp_path):
    root = _fixture(tmp_path)
    (root / "tiny" / "stopped.json").write_text(json.dumps({"stopped": "cap"}))
    tbl = {"tested": {"tau_low": 0.0, "tau_high": 0.0}, "untested_table": None}
    res = sc.score("tiny", tbl, root=root)
    assert res["completeness"]["complete"] is True
    assert res["primary"]["verdict"] == "INCOMPLETE"


def test_an_unscored_run_is_incomplete_not_a_crash(sc, tmp_path):
    root = _fixture(tmp_path)
    for p in (root / "tiny" / "records").glob("*.json"):
        p.unlink()
    tbl = {"tested": {"tau_low": 0.0, "tau_high": 0.0}, "untested_table": None}
    assert sc.score("tiny", tbl, root=root)["primary"]["verdict"] == "INCOMPLETE"


def test_a_failed_calibrated_fit_keeps_its_tested_channel(sc, tmp_path):
    root = _fixture(tmp_path)
    p = root / "tiny" / "records" / "core.x.dtc.0.json"
    rec = json.loads(p.read_text())
    rec["fits"]["B"] = {"status": "timeout", "arm": "B"}
    rec["tests"] = {"voi": {"channel": "a", "true_iroas": 2.0, "design_method": "tbr",
                            "readout": {"estimate": 2.0, "ci_low": 1.0, "ci_high": 3.0,
                                        "significant": True}}}  # fmt: skip
    p.write_text(json.dumps(rec))
    assert sc.tested_channels(rec, "B") == ["a"] and sc.tested_channels(rec, "A") == []
    tbl = {"tested": {"tau_low": 0.0, "tau_high": 0.0}, "untested_table": None}
    b = sc.score("tiny", tbl, root=root)["arms"]["B/refit"]
    # the failure is in the tested denominator, uncovered and as wide as a missing interval
    assert b["coverage_tested"]["n"] == 1 and b["coverage_tested"]["x"] == 0
    assert b["width_tested"]["median"] == sc.MISSING_WIDTH


def test_hold2_reference_is_the_product_rule_on_an_in_range_fit():
    """D639's H5 reference (computed from the study's table) and the product's own path
    agree for a tested and an untested channel of a fit in cover-5's range."""
    from caliper import interval_calibration as ic

    h2 = _load("hold2")
    tbl = json.loads((HERE / "table.json").read_text())
    f = {"shape": [20, 104, 3], "fit": {"rhat_max": 1.0}}
    claim = {"ci_low": 1.2, "ci_high": 2.0}
    feats = ic.Features(20, 104, 3, 1.0, unsupported=(ic.EXPERIMENT_REASON,), tested=("a",))
    for ch, tested in (("a", True), ("b", False)):
        ref = h2.reference(claim, f, tested, tbl)
        iv = ic.calibrate("roi", 1.2, 2.0, 0.9, feats, channel=ch)
        assert h2._same(ref[0], iv.ci_low) and h2._same(ref[1], iv.ci_high), ch
    # out of cover-5's range: the widest, in both
    big = {"shape": [500, 104, 3], "fit": {"rhat_max": 1.0}}
    ref = h2.reference(claim, big, True, tbl)
    bf = ic.Features(500, 104, 3, 1.0, unsupported=(ic.EXPERIMENT_REASON,), tested=("a",))
    iv = ic.calibrate("roi", 1.2, 2.0, 0.9, bf, channel="a")
    assert not iv.in_range and h2._same(ref[0], iv.ci_low) and h2._same(ref[1], iv.ci_high)

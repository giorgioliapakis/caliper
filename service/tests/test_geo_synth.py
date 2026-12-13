"""caliper.geo's synthetic control readout and market selection (GeoLift's, D430-D439).

The numbers themselves are checked against GeoLift and augsynth in
oracles/test_geolift.py; this checks the readout's shape and signs on a simulated
go-dark test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caliper.contracts.geo import GeoMethod

pytest.importorskip("_caliper_engine")

import test_geo as tg  # noqa: E402

from caliper.contracts import Intervention  # noqa: E402
from caliper.geo import design, readout  # noqa: E402
from caliper.geo.synth import geolift, geolift_config, market_selection  # noqa: E402


@pytest.fixture(scope="module")
def go_dark():
    """test_geo's go-dark test: meta off in the design's treatment geos, days 120-150."""
    pre = tg._frame(5)
    pre = pre[pre["date"] < pd.Timestamp("2024-04-30")]
    best = design(pre, tg._request()).designs[0]
    iv = Intervention(
        channel_id="meta",
        geo_ids=best.cells[0].treatment_geos,
        start_day=120,
        end_day=150,
        spend_multiplier=0.0,
    )
    return best, tg._frame(5, [iv])


def test_synthetic_control_reads_a_go_dark_test(go_dark):
    best, full = go_dark
    ro = readout(full, tg._readout_request(best, methods=[GeoMethod.SYNTHETIC_CONTROL]))
    m = ro.cells[0].methods[0]
    assert m.method is GeoMethod.SYNTHETIC_CONTROL
    eff = {e.metric: e for e in m.effects}
    assert set(eff) == {"lift", "percent_lift", "iroas"}
    truth = tg._true_lost(best)
    lift = eff["lift"]
    assert truth > 0 and lift.estimate > 0  # go-dark lifts are the ads' effect, positive
    assert lift.ci_low < lift.estimate < lift.ci_high
    assert lift.ci_low < truth < lift.ci_high
    assert lift.ci_level == 0.9 and 0 <= lift.p_value <= 1
    assert eff["iroas"].estimate > 0 and eff["iroas"].ci_low < eff["iroas"].ci_high
    assert 0 < eff["percent_lift"].estimate < 1
    assert len(m.cumulative_lift) == 30
    assert m.cumulative_lift[-1].estimate == pytest.approx(lift.estimate)
    assert any("Scaled L2 imbalance" in n for n in m.notes)


def test_synthetic_control_options_and_one_sided(go_dark):
    best, full = go_dark
    ro = readout(
        full,
        tg._readout_request(
            best,
            methods=[GeoMethod.SYNTHETIC_CONTROL, GeoMethod.RATIO],
            synth_model="ridge",
            synth_permutation="block",
            synth_pretest_days=60,
            ratio_pretest_days=30,
            test_type="one_sided",
            alpha=0.05,
        ),
    )
    m = next(x for x in ro.cells[0].methods if x.method is GeoMethod.SYNTHETIC_CONTROL)
    lift = next(e for e in m.effects if e.metric == "lift")
    assert lift.estimate > 0 and lift.ci_high is None and lift.ci_low is not None
    assert lift.ci_level == 0.95
    assert any("model ridge" in n and "60 pre-test dates" in n for n in m.notes)
    # the two readouts tell the same story on a clean test
    assert ro.cells[0].agreement is not None and ro.cells[0].agreement.agree


def test_geolift_finds_a_planted_effect_and_holds_the_null():
    r = np.random.default_rng(3)
    t, n = 80, 15
    f = np.sin(np.arange(t) / 5.0)
    y = 500 + 60 * np.outer(f, r.uniform(0.5, 1.5, n)) + r.normal(0, 5, (t, n))
    treated = np.zeros(n, dtype=bool)
    treated[[2, 9]] = True
    cfg = geolift_config(permutation="block")
    null = geolift(y, treated, 65, cfg)
    assert null["p_value"] > 0.1 and null["ci_lower"] < 0 < null["ci_upper"]
    y2 = y.copy()
    y2[65:, treated] += 40.0
    hit = geolift(y2, treated, 65, cfg)
    assert hit["p_value"] < 0.1
    assert hit["ci_lower"] < 40.0 < hit["ci_upper"]
    assert hit["incremental"] == pytest.approx(hit["att_average"] * 15 * 2)
    w = np.asarray(hit["fit"]["weights"])
    assert w.min() >= -1e-12 and w.sum() == pytest.approx(1.0)


def test_market_selection_ranks_candidate_groups():
    r = np.random.default_rng(4)
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    geos = [f"g{i:02d}" for i in range(10)]
    level = r.uniform(100, 1000, len(geos))
    rows = [
        {"date": d, "geo": g, "kpi": lv * (1 + 0.1 * np.sin(k / 4)) + r.normal(0, lv * 0.02)}
        for k, d in enumerate(dates)
        for g, lv in zip(geos, level, strict=True)
    ]
    out = market_selection(
        pd.DataFrame(rows),
        treatment_periods=[7],
        effect_sizes=[0.0, 0.1, 0.2],
        sizes=[2],
        include=["g03"],
        lookback_window=2,
        permutation="block",
    )
    best = out["best_markets"]
    assert best and all(len(b["locations"]) == 2 and "g03" in b["locations"] for b in best)
    assert best[0]["rank"] == min(b["rank"] for b in best)
    assert all(0 <= b["power"] <= 1 for b in best)


def test_one_control_geo_is_refused():
    from caliper.contracts.geo import GeoExperimentType, GeoTestType
    from caliper.geo.data import GeoPanel
    from caliper.geo.synth import synthetic_control_method

    r = np.random.default_rng(1)
    pre = GeoPanel(dates=[], geos=["a", "b"], kpi=r.uniform(90, 110, (60, 2)))
    test = GeoPanel(
        dates=list(pd.date_range("2024-03-01", periods=10).date),
        geos=["a", "b"],
        kpi=r.uniform(90, 110, (10, 2)),
    )
    pre.dates = list(pd.date_range("2024-01-01", periods=60).date)
    m = synthetic_control_method(
        pre,
        test,
        np.array([1, 0]),
        1,
        GeoExperimentType.GO_DARK,
        test.dates,
        0.1,
        GeoTestType.TWO_SIDED,
        None,
    )
    assert m.effects == [] and "at least 2 control geos" in m.notes[0]


def test_unreadable_conformal_intervals_fall_back_to_jackknife(monkeypatch):
    from caliper.geo import synth

    calls = []

    def jk(y, tr, k, cfg, alpha, one_sided=False):
        calls.append((alpha, one_sided))
        return 100.0, 200.0

    monkeypatch.setattr(synth, "_jackknife", jk)
    cfg = {"ascm": {}}
    base = {"att_average": 150.0, "ci_method": "conformal"}
    # a single grid point, away from the estimate
    lo, hi, method, note = synth._interval(
        {**base, "ci_lower": -124.0, "ci_upper": -124.0}, None, None, 5, cfg, 0.1, False, 0.03
    )
    assert (lo, hi, method) == (100.0, 200.0, "jackknife+") and "single point" in note
    # contains zero although the p-value is below alpha
    lo, hi, method, note = synth._interval(
        {**base, "ci_lower": -10.0, "ci_upper": 300.0}, None, None, 5, cfg, 0.1, False, 0.048
    )
    assert method == "jackknife+" and "p-value" in note
    # a readable interval is kept
    assert synth._interval(
        {**base, "ci_lower": 50.0, "ci_upper": 250.0}, None, None, 5, cfg, 0.1, False, 0.02
    )[:3] == (50.0, 250.0, "conformal")
    # one-sided jackknife+ is recomputed at the one-sided level, keeping the tested bound
    calls.clear()
    out = synth._interval(
        {**base, "ci_method": "jackknife+", "ci_lower": 90.0, "ci_upper": 210.0},
        None,
        None,
        5,
        cfg,
        0.1,
        True,
        0.02,
    )
    assert calls == [(0.1, True)] and out[:3] == (100.0, None, "jackknife+")


def test_one_sided_jackknife_fallback_at_alpha_half_or_more():
    """2 alpha >= 1 at alpha >= 0.5: the one-sided fallback asks for its bound at the test's
    level, so a valid panel still gets one (it used to raise in the binding)."""
    from caliper.geo import synth

    r = np.random.default_rng(5)
    t, n, t0 = 60, 6, 50
    f = np.sin(np.arange(t) / 4.0)
    y = 300 + 40 * np.outer(f, r.uniform(0.5, 1.5, n)) + r.normal(0, 3, (t, n))
    tr = np.zeros(n, dtype=bool)
    tr[0] = True
    y[t0:, 0] += 5.0
    cfg = geolift_config(stat_test="positive", alpha=0.5)
    res = geolift(y, tr, t0, cfg)
    forced = {**res, "ci_method": "conformal", "ci_lower": res["att_average"] + 1.0}
    forced["ci_upper"] = forced["ci_lower"]  # a single point, so the fallback runs
    for a in (0.5, 0.7):
        for side in ("lower", "upper"):
            lo, hi, method, note = synth._interval(forced, y, tr, t0, cfg, a, True, None, side)
            assert method == "jackknife+", (a, side, note)
            bound = lo if side == "lower" else hi
            other = hi if side == "lower" else lo
            assert other is None and bound is not None
            att = res["att_average"]
            assert (bound <= att) if side == "lower" else (att <= bound)
    # the readout itself: one-sided at alpha 0.5 runs end to end
    from caliper.contracts.geo import GeoExperimentType, GeoTestType
    from caliper.geo.data import GeoPanel

    dates = list(pd.date_range("2024-01-01", periods=t).date)
    geos = [f"g{i}" for i in range(n)]
    pre = GeoPanel(dates=dates[:t0], geos=geos, kpi=y[:t0])
    test = GeoPanel(dates=dates[t0:], geos=geos, kpi=y[t0:])
    for kind in (GeoExperimentType.HEAVY_UP, GeoExperimentType.GO_DARK):
        m = synth.synthetic_control_method(
            pre, test, tr.astype(int), 1, kind, test.dates, 0.5, GeoTestType.ONE_SIDED, None
        )
        assert m.effects, m.notes


def test_lab_refuses_unknown_synth_options():
    from caliper_sim.lab import experiments

    with pytest.raises(ValueError, match="unknown synth_options"):
        experiments.Runner(
            None,
            None,
            0,
            None,
            None,
            0,
            extra_methods=("synthetic_control",),
            synth_options={"synth_modle": "ridge"},
        )
    with pytest.raises(ValueError, match="need extra_methods"):
        experiments.Runner(None, None, 0, None, None, 0, synth_options={"synth_model": "ridge"})


def test_market_selection_refuses_unknown_geos():
    df = pd.DataFrame(
        {
            "date": np.repeat(pd.date_range("2024-01-01", periods=30), 3),
            "geo": ["A", "B", "C"] * 30,
            "kpi": np.arange(90.0) + 1,
        }
    )
    with pytest.raises(ValueError, match="unknown geos"):
        market_selection(df, treatment_periods=[5], effect_sizes=[0.1], include=["zz"])


def test_one_sided_p_for_a_negative_iroas_factor_keeps_ties(monkeypatch):
    """A zero-effect test: every permutation ties the observed statistic, so both one-sided
    p-values are 1. Flipping the direction (iROAS with a negative spend change) must use the
    opposite tail with its ties, not 1 - p, which would publish p = 0."""
    from caliper.contracts.geo import GeoExperimentType, GeoTestType
    from caliper.geo import synth
    from caliper.geo.data import GeoPanel

    stats = []

    def fake(y, tr, t0, cfg):
        stats.append(cfg["stat_test"])
        return {
            "incremental": 0.0,
            "p_value": 1.0,  # all ties, in either direction
            "att_average": 0.0,
            "ci_lower": -1.0,
            "ci_upper": 1.0,
            "ci_method": "conformal",
            "att": [0.0] * y.shape[0],
            "fit": {"weights": [0.5, 0.5], "scaled_l2_imbalance": 0.0},
        }

    monkeypatch.setattr(synth, "geolift", fake)
    dates = list(pd.date_range("2024-01-01", periods=70).date)
    kpi = np.full((70, 3), 100.0)
    spend = np.full((70, 3), 10.0)
    spend[60:, 0] = 2.0  # the treated geo's spend falls in the test: a negative factor
    pre = GeoPanel(dates=dates[:60], geos=["a", "b", "c"], kpi=kpi[:60], spend={"s": spend[:60]})
    test = GeoPanel(dates=dates[60:], geos=["a", "b", "c"], kpi=kpi[60:], spend={"s": spend[60:]})
    m = synth.synthetic_control_method(
        pre,
        test,
        np.array([1, 0, 0]),
        1,
        GeoExperimentType.HEAVY_UP,
        test.dates,
        0.1,
        GeoTestType.ONE_SIDED,
        "s",
    )
    eff = {e.metric: e for e in m.effects}
    assert eff["lift"].p_value == 1.0
    assert eff["iroas"].p_value == 1.0  # 1 - p would say 0
    assert stats == ["positive", "negative"]  # the opposite test, from the same panel


def test_market_selection_rejects_missing_kpi_before_summing():
    rows = [
        {"date": d, "geo": g, "kpi": 100.0}
        for d in pd.date_range("2024-01-01", periods=30, freq="D")
        for g in ["a", "b", "c", "d"]
    ]
    rows[5]["kpi"] = float("nan")  # pivot_table(sum) would make this 0
    with pytest.raises(ValueError, match="kpi value on every row"):
        market_selection(pd.DataFrame(rows), treatment_periods=[5], effect_sizes=[0.0, 0.1])


def test_jackknife_binding_rejects_bad_alpha():
    import json

    import _caliper_engine as eng

    r = np.random.default_rng(2)
    comb = np.ascontiguousarray(500 + r.normal(0, 5, (40, 6)))
    tr = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    cfg = json.dumps({"progfunc": "none", "fixed_effects": True})
    for a in (-0.1, 0.0, 1.0, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            eng.geo_synth_jackknife(comb, tr, 30, cfg, a)
    eng.geo_synth_jackknife(comb, tr, 30, cfg, 0.1)

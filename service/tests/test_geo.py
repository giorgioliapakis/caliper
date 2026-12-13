"""caliper.geo: design and readout on simulated worlds (the numbers themselves
are checked against meridian-geox, matched_markets and trimmed_match in
oracles/test_geo.py)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from caliper.contracts import EXPORTED, Intervention
from caliper.contracts.geo import (
    GeoCell,
    GeoDesignRequest,
    GeoDesignSet,
    GeoEffect,
    GeoMethod,
    GeoMethodReadout,
    GeoReadout,
    GeoReadoutRequest,
)

pytest.importorskip("_caliper_engine")

from caliper.geo import check_quality, design, readout  # noqa: E402
from caliper.geo.data import add_cell_spend, normalise_frame  # noqa: E402
from caliper.geo.trimmed_match import pair_by_volume  # noqa: E402


def _frame(
    seed: int, interventions: list[Intervention] | None = None, n_days: int = 150
) -> pd.DataFrame:
    from caliper_sim.worlds import simulate
    from caliper_sim.worlds.presets import us_dtc

    world = simulate(us_dtc(seed=seed, n_days=n_days), interventions or [])
    kpi = world.kpi.to_pandas()
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(kpi["date"]),
            "geo": kpi["geo_id"].astype(str),
            "revenue": kpi["value"].to_numpy(),
        }
    )
    media = world.media.to_pandas()
    m = media[media["channel_id"] == "meta"]
    s = pd.Series(
        m["spend"].to_numpy(),
        index=pd.MultiIndex.from_arrays([pd.to_datetime(m["date"]), m["geo_id"].astype(str)]),
    )
    df["meta"] = (
        s.reindex(pd.MultiIndex.from_arrays([df["date"], df["geo"]])).fillna(0.0).to_numpy()
    )
    return df


@pytest.fixture(scope="module")
def world():
    return _frame(5)


def _request(**kw) -> GeoDesignRequest:
    base = dict(
        kpi="revenue",
        cells=[GeoCell(experiment_type="go_dark", channel_ids=["meta"])],
        experiment_duration_days=30,
        n_candidates=5000,
        design_output_count=5,
        min_r2=0.5,
    )
    base.update(kw)
    return GeoDesignRequest(**base)


def test_contract_validation():
    with pytest.raises(ValidationError, match="cost_per_incremental_conversion"):
        GeoCell(experiment_type="holdback")
    with pytest.raises(ValidationError, match="channel_ids"):
        GeoCell(experiment_type="go_dark")
    with pytest.raises(ValidationError, match="budget_pct"):
        GeoCell(experiment_type="heavy_up", channel_ids=["meta"], budget_pct=-0.5)
    with pytest.raises(ValidationError, match="both excluded"):
        _request(excluded_geos=["CA"], included_control_geos=["CA"])
    for name in ("geo_design_request", "geo_design_set", "geo_readout_request", "geo_readout"):
        assert name in EXPORTED


def test_design_is_ranked_deterministic_and_respects_constraints(world):
    pre = world[world["date"] < pd.Timestamp("2024-04-30")]
    req = _request(excluded_geos=["US-TX"], included_control_geos=["US-CA", "US-NY"])
    a, b = design(pre, req), design(pre, req)
    assert isinstance(a, GeoDesignSet) and a.designs
    assert [d.design_id for d in a.designs] == [d.design_id for d in b.designs]
    mdes = [d.max_mde for d in a.designs]
    assert mdes == sorted(mdes)
    for d in a.designs:
        treated = set(d.cells[0].treatment_geos)
        assert not treated & set(d.control_geos)
        assert "US-TX" not in treated | set(d.control_geos) and "US-TX" in d.excluded_geos
        assert {"US-CA", "US-NY"} <= set(d.control_geos)
        assert d.cells[0].p_value_aa >= req.alpha
        assert d.cells[0].r2 >= req.min_r2
        # One cell holds the whole limit (it is split between cells).
        assert 0 < d.cells[0].treatment_conversions_pct <= 100 * req.max_conversions_percent + 1e-9
    other = design(pre, req.model_copy(update={"seed": 7}))
    assert [d.design_id for d in other.designs] != [d.design_id for d in a.designs]


def test_readout_reports_three_methods_and_agreement():
    pre = _frame(5)
    pre = pre[pre["date"] < pd.Timestamp("2024-04-30")]
    best = design(pre, _request()).designs[0]
    treated = best.cells[0].treatment_geos
    iv = Intervention(
        channel_id="meta", geo_ids=treated, start_day=120, end_day=150, spend_multiplier=0.0
    )
    full = _frame(5, [iv])
    ro = readout(
        full,
        GeoReadoutRequest(
            design=best, analysis_start=date(2024, 4, 30), analysis_end=date(2024, 5, 29)
        ),
    )
    assert isinstance(ro, GeoReadout)
    cell = ro.cells[0]
    assert [m.method for m in cell.methods] == [
        GeoMethod.TBR,
        GeoMethod.CLASSIC_TBR,
        GeoMethod.TRIMMED_MATCH,
    ]
    lifts = {m.method: next(e for e in m.effects if e.metric == "lift") for m in cell.methods}
    for e in lifts.values():
        assert e.estimate > 0  # go-dark lifts are the ads' effect, positive
        assert e.ci_low <= e.estimate <= e.ci_high
    # Same regression, so the same point estimate (the pre-test slope is positive here).
    assert lifts[GeoMethod.TBR].estimate == pytest.approx(
        lifts[GeoMethod.CLASSIC_TBR].estimate, rel=1e-9
    )
    assert cell.agreement is not None and cell.agreement.summary
    assert len(cell.methods[0].cumulative_lift) == 30
    assert ro.n_placebos > 100


def test_readout_without_spend_skips_trimmed_match(world):
    pre = world[world["date"] < pd.Timestamp("2024-04-30")]
    req = _request(cells=[GeoCell(experiment_type="holdback", cost_per_incremental_conversion=1.0)])
    best = design(pre, req).designs[0]
    ro = readout(
        world,
        GeoReadoutRequest(
            design=best, analysis_start=date(2024, 4, 30), analysis_end=date(2024, 5, 29)
        ),
    )
    tm = ro.cells[0].methods[2]
    assert tm.method is GeoMethod.TRIMMED_MATCH and not tm.effects
    assert "channel_ids" in tm.notes[0]
    assert ro.cells[0].agreement is not None  # still compares TBR with classic TBR


def test_quality_checks_find_outliers(world):
    df = add_cell_spend(
        normalise_frame(world.copy(), "revenue"),
        [GeoCell(experiment_type="go_dark", channel_ids=["meta"])],
    )
    spike = pd.Timestamp("2024-02-14")
    df.loc[df["date"] == spike, "revenue"] *= 50
    df.loc[df["geo"] == "US-VT", "revenue"] = 0.0
    q = check_quality(
        df, "revenue", [GeoCell(experiment_type="go_dark", channel_ids=["meta"])], is_design=True
    )
    assert date(2024, 2, 14) in q.outlier_dates
    assert q.outlier_geos == ["US-VT"]
    pre = world[world["date"] < pd.Timestamp("2024-04-30")].copy()
    pre.loc[pre["geo"] == "US-VT", "revenue"] = 0.0
    ds = design(pre, _request())
    assert "US-VT" in ds.designs[0].excluded_geos


def test_pairing_is_one_to_one_and_nearest():
    pairs = pair_by_volume(np.array([100.0, 50.0, 10.0]), np.array([11.0, 49.0, 98.0, 500.0]))
    assert pairs == [(0, 2), (1, 1), (2, 0)]
    assert pair_by_volume(np.array([5.0, 4.0, 3.0]), np.array([4.5])) == [(0, 0)]


def test_meridian_geox_engine_matches_shape():
    """The reference engine runs behind the same interface (needs the geo-oracle group)."""
    pytest.importorskip("meridian_geox")
    from caliper.geo import MeridianGeoxEngine

    df = _frame(2)
    pre = df[df["date"] < pd.Timestamp("2024-04-30")]
    req = _request(n_candidates=1000, design_output_count=3)
    ref = MeridianGeoxEngine().design(pre, req)
    ours = design(pre, req)
    assert ref.designs and ours.designs
    assert set(ref.designs[0].control_geos) | set(ref.designs[0].cells[0].treatment_geos) == set(
        ours.designs[0].control_geos
    ) | set(ours.designs[0].cells[0].treatment_geos)
    # Different random candidates, similar quality (the tight comparison of
    # candidate generation is oracles/test_geo.py's distribution test).
    assert ours.designs[0].max_mde == pytest.approx(ref.designs[0].max_mde, rel=0.25)
    assert ours.quality.excluded_dates == ref.designs[0].excluded_dates


def _readout_request(best, **kw) -> GeoReadoutRequest:
    base = dict(design=best, analysis_start=date(2024, 4, 30), analysis_end=date(2024, 5, 29))
    base.update(kw)
    return GeoReadoutRequest(**base)


@pytest.fixture(scope="module")
def go_dark_test(world):
    pre = world[world["date"] < pd.Timestamp("2024-04-30")]
    best = design(pre, _request()).designs[0]
    iv = Intervention(
        channel_id="meta",
        geo_ids=best.cells[0].treatment_geos,
        start_day=120,
        end_day=150,
        spend_multiplier=0.0,
    )
    return best, _frame(5, [iv])


def test_contract_refuses_inconsistent_budgets_and_one_sided_alpha(go_dark_test):
    with pytest.raises(ValidationError, match="budget_pct, not budget"):
        GeoCell(experiment_type="go_dark", channel_ids=["meta"], budget=100.0)
    with pytest.raises(ValidationError, match="between -1 and 0"):
        GeoCell(experiment_type="go_dark", channel_ids=["meta"], budget_pct=-5.0)
    with pytest.raises(ValidationError, match="budget, not budget_pct"):
        GeoCell(experiment_type="holdback", cost_per_incremental_conversion=1.0, budget_pct=0.5)
    best, _ = go_dark_test
    with pytest.raises(ValidationError, match="alpha below 0.5"):
        _readout_request(best, test_type="one_sided", alpha=0.6)


def test_bad_values_are_refused_in_plain_words(world):
    pre = world[world["date"] < pd.Timestamp("2024-04-30")].copy()
    bad = pre.copy()
    bad.loc[bad.index[3], "revenue"] = np.inf
    with pytest.raises(ValueError, match="missing or infinite"):
        design(bad, _request())
    neg = pre.copy()
    neg["meta"] = -neg["meta"]
    with pytest.raises(ValueError, match="negative"):
        design(neg, _request())
    weekly = pre[pre["date"].dt.dayofweek == 0]
    with pytest.raises(ValueError, match="daily"):
        design(weekly, _request())


def test_dates_are_normalised_and_design_ids_depend_on_the_data(world):
    pre = world[world["date"] < pd.Timestamp("2024-04-30")]
    req = _request(n_candidates=2000, excluded_dates=[date(2024, 2, 1)])
    a = design(pre, req)
    tz = pre.copy()
    tz["date"] = (tz["date"] + pd.Timedelta(hours=9)).dt.tz_localize("UTC")
    b = design(tz, req)
    assert [d.design_id for d in a.designs] == [d.design_id for d in b.designs]
    # East of UTC: local midnight stays on its own calendar day.
    syd = pre.copy()
    syd["date"] = syd["date"].dt.tz_localize("Australia/Sydney")
    assert normalise_frame(syd, "revenue")["date"].equals(normalise_frame(pre, "revenue")["date"])
    # Numbers stored as text are read as numbers.
    txt = pre.copy()
    for col in ("meta", "revenue"):
        txt[col] = txt[col].map(lambda v: repr(float(v)))  # round-trips exactly
    t = design(txt, req)
    assert [d.design_id for d in a.designs] == [d.design_id for d in t.designs]
    assert date(2024, 2, 1) in a.designs[0].excluded_dates
    scaled = pre.copy()
    scaled["revenue"] *= 1.01
    c = design(scaled, req)
    assert a.designs[0].design_id not in {d.design_id for d in c.designs}


def test_readout_refuses_other_geos_and_short_pretests(go_dark_test):
    best, full = go_dark_test
    extra = full[full["geo"] == "US-CA"].assign(geo="ZZ-NEW")
    with pytest.raises(ValueError, match="geos don't match"):
        readout(pd.concat([full, extra]), _readout_request(best))
    short = full[full["date"] >= pd.Timestamp("2024-04-10")]
    with pytest.raises(ValueError, match="3 x the experiment"):
        readout(short, _readout_request(best))


def test_one_sided_readout_and_excluded_dates(go_dark_test):
    best, full = go_dark_test
    ro = readout(
        full,
        _readout_request(
            best, test_type="one_sided", alpha=0.05, excluded_dates=[date(2024, 5, 3)]
        ),
    )
    assert date(2024, 5, 3) in ro.quality.excluded_dates
    assert any("spans 30 days" in w for w in ro.warnings)
    cell = ro.cells[0]
    for m in cell.methods:
        lift = next(e for e in m.effects if e.metric == "lift")
        assert lift.ci_high is None and lift.ci_low is not None and lift.ci_level == 0.95
        assert any(e.metric == "iroas" for e in m.effects) or m.method is GeoMethod.CLASSIC_TBR
    assert len(cell.methods[0].cumulative_lift) == 29
    assert cell.agreement is not None and isinstance(cell.agreement.close, bool)
    # go-dark iROAS: the ads' extra revenue per unit of spend, positive here.
    tm = next(m for m in cell.methods if m.method is GeoMethod.TRIMMED_MATCH)
    assert next(e for e in tm.effects if e.metric == "iroas").estimate > 0


def test_restated_design_data_is_flagged(go_dark_test):
    best, full = go_dark_test
    restated = full.copy()
    restated.loc[restated["date"] == pd.Timestamp("2024-02-01"), "revenue"] *= 1.2
    ro = readout(restated, _readout_request(best, methods=[GeoMethod.TBR]))
    assert any("differs from what the design was made on" in w for w in ro.warnings)
    clean = readout(full, _readout_request(best, methods=[GeoMethod.TBR]))
    assert not any("differs" in w for w in clean.warnings)


def test_multi_cell_heavy_up_and_go_dark():
    df = _frame(3)
    rng = np.random.default_rng(0)
    df["tiktok"] = df["meta"] * rng.uniform(0.3, 0.6, len(df))
    pre = df[df["date"] < pd.Timestamp("2024-04-30")]
    req = _request(
        cells=[
            GeoCell(experiment_type="go_dark", channel_ids=["meta"]),
            GeoCell(experiment_type="heavy_up", channel_ids=["tiktok"], budget_pct=0.5),
        ],
        n_candidates=3000,
    )
    ds = design(pre, req)
    assert ds.designs
    d = ds.designs[0]
    a, b = set(d.cells[0].treatment_geos), set(d.cells[1].treatment_geos)
    assert a and b and not a & b and not (a | b) & set(d.control_geos)
    total = sum(c.treatment_conversions_pct for c in d.cells)
    assert total <= 100 * req.max_conversions_percent + 1e-9
    ro = readout(df, _readout_request(d, methods=[GeoMethod.TBR, GeoMethod.CLASSIC_TBR]))
    assert [c.cell for c in ro.cells] == ["cell_1", "cell_2"]
    for c in ro.cells:
        assert {e.metric for e in c.methods[0].effects} == {"lift", "percent_lift", "iroas"}


def test_agreement_leaves_out_methods_without_an_interval():
    from caliper.geo.service import agreement

    def method(name, est, lo, hi):
        effect = GeoEffect(metric="lift", estimate=est, ci_low=lo, ci_high=hi, ci_level=0.9)
        return GeoMethodReadout(method=name, effects=[effect], covers_all_treatment_geos=True)

    tbr = method(GeoMethod.TBR, 10.0, 5.0, 15.0)
    classic = method(GeoMethod.CLASSIC_TBR, -40.0, None, None)  # zero scale: no interval
    trimmed = method(GeoMethod.TRIMMED_MATCH, 30.0, 25.0, 35.0)
    assert agreement([tbr, classic]) is None
    ag = agreement([tbr, classic, trimmed])
    assert ag.methods == [GeoMethod.TBR, GeoMethod.TRIMMED_MATCH] and not ag.agree
    # One-sided: no upper bound is expected, so the method still counts.
    one = method(GeoMethod.CLASSIC_TBR, 9.0, 4.0, None)
    assert agreement([tbr, one], one_sided=True).agree
    assert agreement([tbr, one]) is None


# --- the ratio readout (D276) ---------------------------------------------------------


def _true_lost(best, seed: int = 5) -> float:
    """What the treated geos really lost in the go-dark test (common random numbers)."""
    from caliper_sim.worlds import simulate
    from caliper_sim.worlds.presets import us_dtc

    treated = set(best.cells[0].treatment_geos)
    iv = Intervention(
        channel_id="meta", geo_ids=sorted(treated), start_day=120, end_day=150, spend_multiplier=0.0
    )
    base = simulate(us_dtc(seed=seed, n_days=150)).kpi.to_pandas()
    test = simulate(us_dtc(seed=seed, n_days=150), [iv]).kpi.to_pandas()

    def total(k):
        sel = k["geo_id"].isin(treated) & (pd.to_datetime(k["date"]) >= pd.Timestamp("2024-04-30"))
        return float(k.loc[sel, "true_value"].sum())

    return total(base) - total(test)


def test_ratio_readout_reads_a_go_dark_test(go_dark_test):
    best, full = go_dark_test
    ro = readout(full, _readout_request(best, methods=[GeoMethod.RATIO], ratio_pretest_days=30))
    m = ro.cells[0].methods[0]
    assert m.method is GeoMethod.RATIO
    eff = {e.metric: e for e in m.effects}
    assert set(eff) == {"lift", "percent_lift", "iroas"}
    truth = _true_lost(best)
    lift = eff["lift"]
    assert truth > 0 and lift.estimate > 0  # go-dark lifts are the ads' effect, positive
    assert lift.ci_low < truth < lift.ci_high
    assert lift.ci_level == 0.9 and lift.standard_deviation > 0 and 0 <= lift.p_value <= 1
    assert eff["iroas"].estimate > 0 and eff["iroas"].ci_low < eff["iroas"].ci_high
    assert 0 < eff["percent_lift"].estimate < 1
    assert len(m.cumulative_lift) == 30
    assert m.cumulative_lift[-1].estimate == pytest.approx(lift.estimate)
    assert any("placebo windows" in n for n in m.notes)


def test_ratio_readout_without_room_for_placebos_has_no_interval(go_dark_test):
    """The default pre-test (3 x 30 days) leaves 120 - 90 days: one placebo window, too few."""
    best, full = go_dark_test
    ro = readout(full, _readout_request(best, methods=[GeoMethod.RATIO]))
    lift = next(e for e in ro.cells[0].methods[0].effects if e.metric == "lift")
    assert lift.estimate > 0 and lift.ci_low is None and lift.ci_high is None
    assert any("too short for placebo windows" in n for n in ro.cells[0].methods[0].notes)
    assert ro.cells[0].agreement is None or GeoMethod.RATIO not in ro.cells[0].agreement.methods


def test_ratio_readout_one_sided(go_dark_test):
    best, full = go_dark_test
    ro = readout(
        full,
        _readout_request(
            best,
            methods=[GeoMethod.RATIO],
            ratio_pretest_days=30,
            test_type="one_sided",
            alpha=0.05,
        ),
    )
    lift = next(e for e in ro.cells[0].methods[0].effects if e.metric == "lift")
    assert lift.ci_high is None and lift.ci_low is not None and lift.ci_level == 0.95


@pytest.mark.parametrize("business_model", ["saas", "plg"])
def test_ratio_aa_intervals_hold_their_level_on_noisy_growing_counts(business_model):
    """A/A truth test (D276): on small-count, growing worlds where classic TBR's line is
    flattened (D234), the ratio readout's 90% interval holds the true effect (zero: nothing
    changed) about 9 times in 10, and its estimate is centred."""
    import _caliper_engine as eng
    from caliper_sim.worlds import sample, simulate

    rng = np.random.default_rng(0)
    covered, z = [], []
    for seed in range(4):
        w = simulate(sample(business_model, "typical", seed).config)
        k = w.kpi.to_pandas()
        k["day"] = (pd.to_datetime(k["date"]) - pd.to_datetime(k["date"]).min()).dt.days
        geos = sorted(k["geo_id"].unique())
        panel = k.pivot_table(index="day", columns="geo_id", values="value", aggfunc="sum")
        n = len(panel)
        for _ in range(12):
            treated = rng.choice(geos, size=max(1, len(geos) // 4), replace=False)
            is_t = panel.columns.isin(treated)
            t = panel.loc[:, is_t].sum(axis=1).to_numpy(float)
            c = panel.loc[:, ~is_t].sum(axis=1).to_numpy(float)
            days = 28
            end = int(rng.integers(n // 2, n))
            r = eng.geo_ratio_readout(t[:end], c[:end], end - days, 3 * days, 0.9, 2, 2)
            lo, hi, est, sd = r["lower"][-1], r["upper"][-1], r["estimate"][-1], r["scale"][-1]
            covered.append(lo <= 0.0 <= hi)
            z.append(est / sd)
    share = float(np.mean(covered))
    assert 0.8 <= share <= 0.99, share
    assert abs(float(np.mean(z))) < 0.35


def _ratio_panels(n_pre=200, n_test=20, spend_test=1.0, lift=0.0, seed=0):
    """Two geos (treated, control) of noisy counts; spend in the treated geo only before
    the test, times `spend_test` during it; `lift` added to the treated geo's test days."""
    from caliper.geo.data import GeoPanel

    rng = np.random.default_rng(seed)
    n = n_pre + n_test
    kpi = rng.poisson(lam=[300.0, 900.0], size=(n, 2)).astype(float)
    kpi[n_pre:, 0] += lift
    spend = np.zeros((n, 2))
    spend[:, 0] = 100.0
    spend[:, 1] = 200.0
    spend[n_pre:, 0] *= spend_test
    dates = [date(2024, 1, 1) + pd.Timedelta(days=i) for i in range(n)]
    col = "__spend__meta"

    def panel(sl):
        return GeoPanel(dates=dates[sl], geos=["A", "B"], kpi=kpi[sl], spend={col: spend[sl]})

    return panel(slice(0, n_pre)), panel(slice(n_pre, n)), np.array([1, 0], dtype=np.uint32), col


def test_ratio_percent_lift_interval_maps_the_lift_interval():
    from caliper.contracts.geo import GeoExperimentType, GeoTestType
    from caliper.geo.engines import _ratio_method

    pre, test, mask, col = _ratio_panels(lift=60.0)
    m = _ratio_method(
        pre, test, mask, 1, GeoExperimentType.HEAVY_UP, test.dates, 0.1, GeoTestType.TWO_SIDED,
        col, 60,
    )  # fmt: skip
    eff = {e.metric: e for e in m.effects}
    observed = float(test.kpi[:, 0].sum())
    for b in ("estimate", "ci_low", "ci_high"):
        x = getattr(eff["lift"], b)
        assert getattr(eff["percent_lift"], b) == pytest.approx(x / (observed - x))
    assert eff["percent_lift"].ci_low < 0.2 < eff["percent_lift"].ci_high  # truth 60 / 300


def test_ratio_iroas_needs_a_spend_change_and_flips_a_one_sided_p_value():
    from caliper.contracts.geo import GeoExperimentType, GeoTestType
    from caliper.geo.engines import _ratio_method

    # spend didn't change against its counterfactual: no iROAS (a flight that had ended
    # leaves nothing to divide by), and the lab doesn't make one up (D278)
    pre, test, mask, col = _ratio_panels(spend_test=1.0)
    m = _ratio_method(
        pre, test, mask, 1, GeoExperimentType.GO_DARK, test.dates, 0.1, GeoTestType.TWO_SIDED,
        col, 60,
    )  # fmt: skip
    assert "iroas" not in {e.metric for e in m.effects}
    assert any("didn't change" in n for n in m.notes)
    # a heavy-up whose spend fell: the iROAS scale is negative, so its one-sided p-value
    # is of the other tail
    pre, test, mask, col = _ratio_panels(spend_test=0.5, lift=60.0)
    m = _ratio_method(
        pre, test, mask, 1, GeoExperimentType.HEAVY_UP, test.dates, 0.1, GeoTestType.ONE_SIDED,
        col, 60,
    )  # fmt: skip
    eff = {e.metric: e for e in m.effects}
    assert eff["lift"].p_value < 0.05 and eff["iroas"].estimate < 0
    assert eff["iroas"].p_value == pytest.approx(1 - eff["lift"].p_value)
    assert eff["iroas"].ci_low is None and eff["iroas"].ci_high is not None

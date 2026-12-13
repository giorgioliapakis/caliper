"""World generator through the Python API (`caliper_sim.worlds.simulate`)."""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from caliper.contracts import Intervention, WorldConfig
from caliper.contracts.world import Break
from caliper_sim.worlds import NATIONAL_GEO_ID, World, presets, simulate


def _config(seed: int = 1, **overrides) -> WorldConfig:
    data = {
        "world_id": "t",
        "seed": seed,
        "start_date": date(2024, 1, 1),
        "n_days": 150,
        "geos": [
            {"geo_id": f"G{i}", "name": f"Geo {i}", "population": 50_000 * (i + 1)}
            for i in range(6)
        ],
        "channels": [
            {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 2000, "true_roi": 1.5},
            {
                "channel_id": "search",
                "platform": "google",
                "mean_daily_spend": 1500,
                "true_roi": 2.5,
                "spend_policy": {"kind": "demand_following", "params": {"elasticity": 1.2}},
                "saturation": {"family": "michaelis_menten", "params": {"km": 0.7}},
                "launch_day": 10,
            },
            {
                "channel_id": "tv",
                "platform": "offline",
                "has_geo": False,
                "mean_daily_spend": 5000,
                "true_roi": 0.9,
                "spend_policy": {"kind": "random_flights", "params": {}},
                "adstock": {
                    "family": "weibull_pdf",
                    "params": {"shape": 2, "scale": 5},
                    "max_lag": 28,
                },
                "saturation": {"family": "tanh", "params": {"scale": 1.2}},
                "effect_noise_sd": 0.2,
            },
        ],
        "correlations": [{"channels": ["meta", "search"], "rho": 0.5}],
        "controls": [
            {"name": "price_index", "effect": -0.8, "observed": True},
            {"name": "weather", "effect": 0.05, "observed": False},
        ],
        "promos": [{"start_day": 40, "days": 7, "lift": 0.3}],
    }
    data.update(overrides)
    return WorldConfig.model_validate(data)


def _iv(channel: str, geos: list[str], start: int, end: int, m: float, leak: float = 0.0):
    return Intervention(
        channel_id=channel,
        geo_ids=geos,
        start_day=start,
        end_day=end,
        spend_multiplier=m,
        leak_fraction=leak,
    )


def _col(table: pa.Table, name: str) -> np.ndarray:
    return table[name].to_numpy()


def test_tables_have_contract_columns_and_types():
    w = simulate(_config())
    assert w.media.column_names == [
        "date",
        "geo_id",
        "channel_id",
        "spend",
        "impressions",
        "clicks",
    ]
    assert w.kpi.column_names == ["date", "geo_id", "value", "true_value", "baseline"]
    assert w.contributions.column_names == ["date", "geo_id", "channel_id", "value"]
    assert w.controls.column_names == ["date", "geo_id", "control_name", "value"]
    for t in (w.media, w.kpi, w.contributions, w.controls):
        assert t.schema.field("date").type == pa.date32()
    assert pc.min(w.kpi["date"]).as_py() == date(2024, 1, 1)
    # Only observed controls are reported.
    assert set(w.controls["control_name"].to_pylist()) == {"price_index"}
    # National-only TV: one media row per day under the national geo id.
    tv = w.media.filter(pc.equal(w.media["channel_id"], "tv"))
    assert set(tv["geo_id"].to_pylist()) == {NATIONAL_GEO_ID}
    assert tv.num_rows == 150
    # Launch day: no search media rows before day 10.
    search = w.media.filter(pc.equal(w.media["channel_id"], "search"))
    assert pc.min(search["date"]).as_py() == date(2024, 1, 11)
    assert w.truth.world_hash == _config().world_hash()


def test_same_seed_gives_identical_tables():
    a, b = simulate(_config(7)), simulate(_config(7))
    for name in ("media", "kpi", "contributions", "controls"):
        assert getattr(a, name).equals(getattr(b, name)), name
    assert a.truth == b.truth


def test_different_seed_changes_the_world():
    a, b = simulate(_config(1)), simulate(_config(2))
    assert not a.kpi.equals(b.kpi)
    assert not a.media.equals(b.media)


def test_realised_roi_equals_true_roi():
    cfg = _config(3)
    w = simulate(cfg)
    for ch in cfg.channels:
        spend = pc.sum(w.media.filter(pc.equal(w.media["channel_id"], ch.channel_id))["spend"])
        contrib = pc.sum(
            w.contributions.filter(pc.equal(w.contributions["channel_id"], ch.channel_id))["value"]
        )
        assert contrib.as_py() / spend.as_py() == pytest.approx(ch.true_roi, rel=1e-12)
        truth = next(t for t in w.truth.channels if t.channel_id == ch.channel_id)
        assert truth.roi == pytest.approx(ch.true_roi, rel=1e-12)
    assert w.truth.kpi_total == pytest.approx(pc.sum(w.kpi["true_value"]).as_py(), rel=1e-12)
    assert w.truth.baseline_total == pytest.approx(pc.sum(w.kpi["baseline"]).as_py(), rel=1e-12)


def _contrib_by_row(w: World) -> np.ndarray:
    """Sum of contributions per KPI row (rows are geo-major, then day)."""
    n_rows = w.kpi.num_rows
    v = _col(w.contributions, "value")
    return v.reshape(-1, n_rows).sum(axis=0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_common_random_numbers(seed):
    rng = np.random.default_rng(seed)
    cfg = _config(seed)
    geos = [g.geo_id for g in cfg.geos]
    ivs = []
    for _ in range(rng.integers(1, 4)):
        start = int(rng.integers(0, 140))
        ivs.append(
            _iv(
                str(rng.choice(["meta", "search", "tv"])),
                list(rng.choice(geos, size=int(rng.integers(1, 4)), replace=False)),
                start,
                start + int(rng.integers(1, 30)),
                float(rng.uniform(0, 2)),
                float(rng.uniform(0, 0.5)),
            )
        )
    base, w = simulate(cfg), simulate(cfg, ivs)
    np.testing.assert_array_equal(_col(w.kpi, "baseline"), _col(base.kpi, "baseline"))
    d_kpi = _col(w.kpi, "true_value") - _col(base.kpi, "true_value")
    d_contrib = _contrib_by_row(w) - _contrib_by_row(base)
    np.testing.assert_allclose(d_kpi, d_contrib, rtol=0, atol=1e-9)
    assert w.controls.equals(base.controls)
    assert w.interventions == ivs


def test_zero_leak_holdout_removes_exactly_that_channels_contribution():
    data = _config(5).model_dump(mode="json")
    data["channels"][0]["adstock"] = {"family": "none", "params": {}, "max_lag": 0}
    cfg = WorldConfig.model_validate(data)
    base = simulate(cfg)
    w = simulate(cfg, [_iv("meta", ["G1", "G4"], 30, 60, 0.0)])

    c, b = w.contributions, base.contributions
    day = (_col(c, "date") - np.datetime64("2024-01-01")).astype(int)
    held = (
        (_col(c, "channel_id") == "meta")
        & np.isin(_col(c, "geo_id"), ["G1", "G4"])
        & (day >= 30)
        & (day < 60)
    )
    assert held.sum() == 2 * 30
    assert (_col(c, "value")[held] == 0).all()
    assert (_col(b, "value")[held] > 0).all()
    np.testing.assert_array_equal(_col(c, "value")[~held], _col(b, "value")[~held])
    # The KPI drops by exactly the removed contribution, and only there.
    removed = _col(b, "value")[held].sum()
    lost = pc.sum(base.kpi["true_value"]).as_py() - pc.sum(w.kpi["true_value"]).as_py()
    assert lost == pytest.approx(removed, rel=1e-9)
    spend = w.media.filter(
        pc.and_(
            pc.equal(w.media["channel_id"], "meta"),
            pc.is_in(w.media["geo_id"], pa.array(["G1", "G4"])),
        )
    )
    sdays = (_col(spend, "date") - np.datetime64("2024-01-01")).astype(int)
    assert (_col(spend, "spend")[(sdays >= 30) & (sdays < 60)] == 0).all()


def test_leak_fraction_keeps_that_share_of_delivery():
    cfg = _config(6)
    base = simulate(cfg)
    w = simulate(cfg, [_iv("meta", ["G2"], 20, 80, 0.0, leak=0.1)])
    m, mb = w.media, base.media
    day = (_col(m, "date") - np.datetime64("2024-01-01")).astype(int)
    inside = (
        (_col(m, "channel_id") == "meta") & (_col(m, "geo_id") == "G2") & (day >= 20) & (day < 80)
    )
    for col in ("spend", "impressions", "clicks"):
        np.testing.assert_allclose(_col(m, col)[inside], 0.1 * _col(mb, col)[inside], rtol=1e-12)
        np.testing.assert_array_equal(_col(m, col)[~inside], _col(mb, col)[~inside])
    # A leaky holdout loses less than a clean one.
    clean = simulate(cfg, [_iv("meta", ["G2"], 20, 80, 0.0)])
    total = lambda x: pc.sum(x.kpi["true_value"]).as_py()  # noqa: E731
    assert total(base) > total(w) > total(clean)


def test_tracking_change_moves_value_not_true_value():
    plain = _config(8)
    broken = _config(8, breaks=[{"kind": "tracking_change", "day": 70, "magnitude": -0.25}])
    a, b = simulate(plain), simulate(broken)
    np.testing.assert_array_equal(_col(a.kpi, "true_value"), _col(b.kpi, "true_value"))
    day = (_col(b.kpi, "date") - np.datetime64("2024-01-01")).astype(int)
    ratio = _col(b.kpi, "value") / _col(b.kpi, "true_value")
    np.testing.assert_allclose(ratio[day >= 70], 0.75, rtol=1e-12)
    np.testing.assert_allclose(ratio[day < 70], 1.0, rtol=1e-12)
    assert a.truth.kpi_total == b.truth.kpi_total


def test_mroi_reflects_diminishing_returns():
    w = simulate(_config(9))
    meta = next(t for t in w.truth.channels if t.channel_id == "meta")
    assert 0 < meta.mroi < meta.roi  # concave Hill (slope 1)


def test_save_load_round_trip(tmp_path):
    cfg = _config(10)
    w = simulate(cfg, [_iv("meta", ["G0"], 5, 25, 0.5, 0.2)])
    loaded = World.load(w.save(tmp_path / "world"))
    assert loaded.config == w.config
    assert loaded.truth == w.truth
    assert loaded.interventions == w.interventions
    for name in ("media", "kpi", "contributions", "controls"):
        assert getattr(loaded, name).equals(getattr(w, name)), name


def test_bad_interventions_are_rejected():
    with pytest.raises(ValueError, match="unknown geo"):
        simulate(_config(), [_iv("meta", ["NOPE"], 0, 5, 0.0)])
    with pytest.raises(ValueError, match="unknown channel"):
        simulate(_config(), [_iv("nope", ["G0"], 0, 5, 0.0)])


# --- presets ------------------------------------------------------------------


def _daily_spend(w: World, channel: str) -> np.ndarray:
    t = w.media.filter(pc.equal(w.media["channel_id"], channel))
    agg = t.group_by("date").aggregate([("spend", "sum")]).sort_by("date")
    return agg["spend_sum"].to_numpy()


@pytest.mark.parametrize("name", sorted(presets.DEMO_BRANDS))
def test_demo_brands_validate_and_generate(name):
    cfg = presets.DEMO_BRANDS[name](seed=3)
    assert WorldConfig.model_validate_json(cfg.model_dump_json()) == cfg
    w = simulate(cfg)
    for ch, t in zip(cfg.channels, w.truth.channels, strict=True):
        assert t.roi == pytest.approx(ch.true_roi, rel=1e-9)
    assert pc.min(w.kpi["true_value"]).as_py() > 0


def test_demo_brand_shapes():
    us = presets.us_dtc()
    assert len(us.geos) == 51 and {"meta", "google_search", "tiktok"} <= {
        c.channel_id for c in us.channels
    }
    assert all(c.has_geo for c in us.channels) and len(us.channels) >= 4
    au = presets.au_brand()
    assert len(au.geos) == 8 and au.currency == "AUD"
    assert sum(g.population for g in au.geos) == pytest.approx(27_100_000, rel=0.02)
    ent = presets.enterprise()
    national = {c.channel_id for c in ent.channels if not c.has_geo}
    assert national == {"tv", "ooh"}
    assert len({g.geo_id.split("-")[0] for g in ent.geos}) >= 3


def test_adversarial_meta_and_tiktok_move_together():
    w = simulate(presets.adversarial(seed=4))
    rho = np.corrcoef(_daily_spend(w, "meta"), _daily_spend(w, "tiktok"))[0, 1]
    assert rho >= 0.97
    policies = {c.channel_id: c.spend_policy.kind for c in w.config.channels}
    assert policies["meta"] == policies["tiktok"] == "demand_following"
    # Spend follows demand: correlated with the media-free baseline.
    base = w.kpi.group_by("date").aggregate([("baseline", "sum")]).sort_by("date")
    assert np.corrcoef(_daily_spend(w, "meta"), base["baseline_sum"].to_numpy())[0, 1] > 0.7


def test_simmmulator_and_meridian_presets_generate():
    s = presets.simmmulator(seed=2, years=1)
    assert s.preset == "simmmulator" and s.n_days == 365
    w = simulate(s)
    assert all(
        t.roi == pytest.approx(c.true_roi, rel=1e-9)
        for c, t in zip(s.channels, w.truth.channels, strict=True)
    )
    m = presets.meridian_like(seed=2)
    assert 40 <= len(m.geos) <= 50 and m.n_days % 7 == 0
    assert all(
        c.adstock.family == "geometric" and c.saturation.family == "hill" for c in m.channels
    )
    simulate(m)


def test_off_model_variants():
    base = presets.us_dtc(seed=1)
    variants = presets.off_model_variants(base)
    assert set(variants) == {"tanh", "demand_following", "weibull", "tanh_demand"}
    assert all(c.saturation.family == "tanh" for c in variants["tanh"].channels)
    assert all(
        c.spend_policy.kind == "demand_following" for c in variants["demand_following"].channels
    )
    for v in variants.values():
        assert v.world_id != base.world_id and v.seed == base.seed
        simulate(v)


# --- speed --------------------------------------------------------------------


def test_two_year_51_geo_6_channel_world_is_fast():
    cfg = presets.us_dtc(seed=0, n_days=730)
    data = cfg.model_dump(mode="json")
    data["channels"] += [
        {**data["channels"][0], "channel_id": "snap", "platform": "snap"},
        {**data["channels"][0], "channel_id": "tv", "platform": "offline", "has_geo": False},
    ]
    cfg = WorldConfig.model_validate(data)
    assert len(cfg.geos) == 51 and len(cfg.channels) == 6
    simulate(cfg)  # warm up
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        simulate(cfg)
        times.append(time.perf_counter() - t0)
    # Release build: ~20-40 ms on the M5 Pro. A debug build is ~10x slower.
    assert min(times) < 1.0, times


def test_season_drift_fields_default_off_and_shift_the_peak():
    """D701: the baseline's season drift fields are absent from the canonical JSON at 0 (so
    every earlier config hashes as before), and when set they move the yearly peak."""
    flat = {"weekly_amplitude": 0.0, "noise_sd": 0.0, "trend_per_year": 0.0}
    cfg = _config(
        controls=[], promos=[], n_days=3 * 365, baseline={**flat, "yearly_amplitude": 0.4}
    )
    assert "yearly_peak_drift_per_year" not in cfg.canonical_json()
    drift = cfg.model_copy(
        update={"baseline": cfg.baseline.model_copy(update={"yearly_peak_drift_per_year": 60.0})}
    )
    assert drift.world_hash() != cfg.world_hash()

    def peak_day(c: WorldConfig, year: int) -> int:
        k = simulate(c).kpi.group_by("date").aggregate([("baseline", "sum")]).sort_by("date")
        b = np.asarray(k["baseline_sum"])
        return int(np.argmax(b[365 * year : 365 * (year + 1)]))

    assert abs(peak_day(cfg, 2) - peak_day(cfg, 0)) <= 2
    moved = (peak_day(drift, 2) - peak_day(drift, 0)) % 365
    assert 100 <= moved <= 140  # 60 days a year, two years on
    fade = cfg.model_copy(
        update={
            "baseline": cfg.baseline.model_copy(update={"yearly_amplitude_change_per_year": -0.4})
        }
    )
    k = simulate(fade).kpi.group_by("date").aggregate([("baseline", "sum")]).sort_by("date")
    b = np.asarray(k["baseline_sum"])
    assert np.ptp(b[730:1095]) < 0.5 * np.ptp(b[:365])


def test_regional_level_shift_moves_only_its_geos():
    """D703: a level_shift with geo_ids changes the baseline in those geos only, and a
    break without geo_ids keeps its canonical JSON (and so every earlier world's hash)."""
    cfg = _config(controls=[], promos=[], breaks=[])
    plain = cfg.model_copy(update={"breaks": [Break(kind="level_shift", day=60, magnitude=-0.3)]})
    assert "geo_ids" not in plain.canonical_json()
    regional = cfg.model_copy(
        update={"breaks": [Break(kind="level_shift", day=60, magnitude=-0.3, geo_ids=["G1"])]}
    )
    assert regional.world_hash() != plain.world_hash()

    def base(c: WorldConfig) -> dict[str, np.ndarray]:
        k = simulate(c).kpi.to_pydict()
        out: dict[str, list[float]] = {}
        for g, b in zip(k["geo_id"], k["baseline"], strict=True):
            out.setdefault(g, []).append(b)
        return {g: np.asarray(v) for g, v in out.items()}

    b0, b1 = base(cfg), base(regional)
    np.testing.assert_allclose(b1["G1"][60:], 0.7 * b0["G1"][60:], rtol=1e-9)
    np.testing.assert_allclose(b1["G1"][:60], b0["G1"][:60], rtol=1e-12)
    for g in ("G0", "G2", "G5"):
        np.testing.assert_allclose(b1[g], b0[g], rtol=1e-12)
    with pytest.raises(ValueError, match="level_shift only"):
        _config(breaks=[{"kind": "tracking_change", "day": 5, "magnitude": 0.1, "geo_ids": ["G1"]}])
    with pytest.raises(ValueError, match="unknown geos"):
        _config(breaks=[{"kind": "level_shift", "day": 5, "magnitude": 0.1, "geo_ids": ["X"]}])

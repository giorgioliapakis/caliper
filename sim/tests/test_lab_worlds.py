"""Scenario-lab worlds (brief 7.6, D180-D186): the business-model sampler, world
version 2 through the Python contract, and `caliper-sim export` of funnel worlds."""

from __future__ import annotations

import json
import time
from datetime import timedelta

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from caliper.contracts import WorldConfig
from caliper.data import validate
from caliper_sim.backend import SimulatedWorldBackend
from caliper_sim.export import export_world
from caliper_sim.serve import load_brand, main
from caliper_sim.worlds import sample, simulate
from caliper_sim.worlds.business import (
    BUSINESS_MODELS,
    CHANNEL_TYPES,
    PROFILES,
    SOURCES,
    preset,
    value_per_unit,
)

MODELS = sorted(BUSINESS_MODELS)


# --- the sampler ------------------------------------------------------------------------


def test_sample_is_deterministic_per_seed_and_differs_across_seeds() -> None:
    for bm in MODELS:
        a, b = sample(bm, "typical", 3), sample(bm, "typical", 3)
        assert a.config.canonical_json() == b.config.canonical_json()
        assert a.knobs == b.knobs and a.params == b.params
        assert simulate(a.config).truth == simulate(b.config).truth
        c = sample(bm, "typical", 4)
        assert c.config.world_hash() != a.config.world_hash()
        # the profile is part of the seed
        assert sample(bm, "hard", 3).config.world_hash() != a.config.world_hash()


def test_the_package_level_sample_is_the_business_sampler() -> None:
    from caliper_sim.worlds.business import sample as business_sample

    assert sample("saas", "clean", 1).config == business_sample("saas", "clean", 1).config


@pytest.mark.parametrize("bm", MODELS)
@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_every_business_model_and_profile_simulates(bm: str, profile: str) -> None:
    s = sample(bm, profile, 0)
    cfg = s.config
    assert cfg.world_version == "2" and cfg.uses_v2()
    k = s.knobs
    prof = PROFILES[profile]
    assert prof.history_days.contains(cfg.n_days)
    assert 1 <= len(cfg.geos) <= min(200, BUSINESS_MODELS[bm].max_geos)
    assert 3 <= len(cfg.channels) <= 15 and len(cfg.channels) == int(k["n_channels"])
    w = simulate(cfg)
    tr = w.truth
    assert tr.truth_version == "2"
    stages = BUSINESS_MODELS[bm].stages
    assert [st.stage for st in tr.stages] == list(stages)
    assert cfg.kpi_name == stages[0]
    assert (tr.long_run is not None) == (cfg.funnel is not None)
    for st in tr.stages:
        assert st.kpi_total > 0 and st.baseline_total > 0
        assert all(np.isfinite(c.roi) and c.contribution >= -1e-6 for c in st.channels)
    # the KPI is a count for everything but the two retail models
    kpi = w.kpi.to_pandas()
    if stages[0] not in ("revenue", "total_sales"):
        assert np.array_equal(kpi["value"], np.round(kpi["value"]))
    # every channel was given a type and ROI target (supply channels: no target)
    assert set(s.channel_types) == {c.channel_id for c in cfg.channels}
    assert all(t in CHANNEL_TYPES for t in s.channel_types.values())


def test_overrides_fix_knobs_and_params_and_unknowns_are_refused() -> None:
    s = sample("saas", "any", 0, history_days=200, n_geos=5, trial=1.0, trial_to_paid=0.2)
    assert s.config.n_days == 200 and len(s.config.geos) == 5
    paid = next(st for st in s.config.funnel.stages if st.name == "paid")
    assert paid.rate == pytest.approx(0.2) and paid.lag.family == "erlang"
    with pytest.raises(ValueError, match="unknown overrides"):
        sample("saas", "any", 0, not_a_knob=1)
    with pytest.raises(ValueError, match="unknown business model"):
        sample("crypto", "any", 0)
    assert preset("qsr", seed=2, n_days=300).n_days == 300


def test_the_grid_covers_the_brief() -> None:
    # 6 months to 3 years, 1-200 geos, 3-15 channels (brief 7.6)
    p = PROFILES["any"]
    assert (p.history_days.lo, p.history_days.hi) == (182, 1095)
    assert (p.n_geos.lo, p.n_geos.hi) == (1, 200)
    assert (p.n_channels.lo, p.n_channels.hi) == (3, 15)
    big = sample("dtc", "large", 0, n_geos=200, n_channels=15)
    assert len(big.config.geos) == 200 and len(big.config.channels) == 15
    one = sample("qsr", "small", 0, n_geos=1)
    assert [g.geo_id for g in one.config.geos] == ["US-ALL"]
    # global SaaS: real countries, capped by the list
    saas = sample("saas", "large", 0, n_geos=200)
    assert len(saas.config.geos) == BUSINESS_MODELS["saas"].max_geos
    assert all(g.geo_id.endswith("-ALL") for g in saas.config.geos)


def test_every_range_is_labelled_and_sourced_ranges_cite_a_source() -> None:
    def ranges():
        for bm in BUSINESS_MODELS.values():
            yield from bm.params.values()
            yield from bm.realism.values()
            for m in bm.menu:
                yield m.weight
                if m.roi:
                    yield m.roi
        for t in CHANNEL_TYPES.values():
            yield from (t.roi, t.half_life_days, t.cpm, t.half_sat)

    for r in ranges():
        assert r.basis in ("sourced", "assumed") and r.source
        if r.basis == "sourced":
            assert all(k in SOURCES for k in r.source.split("+")), r


def test_no_company_names_in_the_presets() -> None:
    from pathlib import Path

    import caliper_sim.worlds.business as mod

    text = Path(mod.__file__).read_text().lower()
    # sources may name the publishers of benchmarks; worlds must not name brands
    for name in ("salesforce", "slack", "uber", "airbnb", "mcdonald", "duolingo", "spotify",
                 "hubspot", "doordash", "walmart", "target corp", "shopify plus"):  # fmt: skip
        assert name not in text, name


def test_sampling_is_fast(capsys: pytest.CaptureFixture[str]) -> None:
    t0 = time.perf_counter()
    n = 0
    for bm in MODELS:
        for seed in range(20):
            sample(bm, "any", seed)
            n += 1
    rate = n / (time.perf_counter() - t0)
    # measured ~3,000-7,000 configs/s on an M-series laptop; a loose floor for CI
    assert rate > 100, rate
    t0 = time.perf_counter()
    simulate(sample("saas", "typical", 0).config)
    assert time.perf_counter() - t0 < 5.0


# --- world version 2 through the contract ---------------------------------------------------


def _v1_dict() -> dict:
    return json.loads(preset("dtc", seed=0).canonical_json()) | {"world_version": "1"}


def test_version_2_fields_need_version_2_and_vanish_from_v1_hashes() -> None:
    v2 = preset("saas", seed=0)
    data = json.loads(v2.canonical_json())
    data["world_version"] = "1"
    with pytest.raises(ValidationError, match="need world_version"):
        WorldConfig.model_validate(data)
    # a plain v1 config: no v2 keys in its canonical JSON, so its hash is unchanged
    plain = {
        k: v
        for k, v in _v1_dict().items()
        if k not in ("funnel", "halos", "marketplace", "kpi_gaps")
    }
    plain["baseline"].pop("normalize_geo_multipliers", None)
    for c in plain["channels"]:
        c.pop("side", None)
        c["spend_policy"]["params"] = {
            k: v
            for k, v in c["spend_policy"]["params"].items()
            if k not in ("geo_on_prob", "geo_flight_days")
        }
    cfg = WorldConfig.model_validate(plain)
    assert not cfg.uses_v2()
    canon = json.loads(cfg.canonical_json())
    for key in ("funnel", "halos", "marketplace", "kpi_gaps"):
        assert key not in canon
    assert "normalize_geo_multipliers" not in canon["baseline"]
    assert all(
        "stage_roi" not in c and "side" not in c and "reporting" not in c for c in canon["channels"]
    )


def test_funnel_validators_refuse_bad_references() -> None:
    data = json.loads(preset("saas", seed=0).canonical_json())
    bad = json.loads(json.dumps(data))
    bad["kpi_name"] = "nope"
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(bad)
    bad = json.loads(json.dumps(data))
    bad["funnel"]["organic"]["source_stage"] = "nope"
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(bad)
    bad = json.loads(json.dumps(data))
    bad["kpi_is_revenue"] = True  # signups are a count
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(bad)


def test_cohort_revenue_is_warm_started_not_ramping_from_zero() -> None:
    s = sample("saas", "clean", 0, history_days=730, trend_per_year=0.0, yearly_amplitude=0.05)
    w = simulate(s.config)
    st = w.stages.to_pandas()
    rev = st[st["stage"] == "revenue"].groupby("date")["value"].sum().to_numpy()
    first, later = rev[:30].mean(), rev[300:330].mean()
    # media-driven cohorts start empty (5-25% of signups) but the baseline's do not
    assert first / later > 0.7, (first, later)


def test_value_per_unit_matches_the_long_run_truth() -> None:
    # Planned ROI targets are long-run revenue per unit of spend; truth reports it.
    s = sample("b2b", "clean", 1)
    w = simulate(s.config)
    lr = {c.channel_id: c.roi for c in w.truth.long_run.channels}
    for cid, target in s.roi_targets.items():
        assert lr[cid] == pytest.approx(target, rel=1e-6)
    lead_to_sql = next(st.rate for st in s.config.funnel.stages if st.name == "sqls")
    assert value_per_unit(s.config, "leads") == pytest.approx(
        lead_to_sql * value_per_unit(s.config, "sqls")
    )
    assert value_per_unit(s.config, "revenue") is None


# --- export ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def saas():  # noqa: ANN201
    brand, backend = load_brand("saas", 200, seed=1, profile="clean")
    return brand, backend.world


@pytest.mark.parametrize("kpi", ["signups", "paid", "revenue"])
def test_funnel_worlds_export_any_stage_as_the_kpi(saas, tmp_path, kpi) -> None:  # noqa: ANN001
    brand, w = saas
    export_world(brand, w, tmp_path / kpi, kpi=kpi, warts=False)
    report, _ = validate(tmp_path / kpi)
    assert report.ok, [f.as_dict() for f in report.errors]
    manifest = yaml.safe_load((tmp_path / kpi / "dataset.yaml").read_text())
    assert manifest["geo_unit"] == "country"
    kpi_def = manifest["kpi"]
    assert kpi_def["name"] == kpi
    assert kpi_def["is_revenue"] is (kpi == "revenue")
    if kpi != "revenue":
        assert kpi_def["revenue_per_kpi"] == pytest.approx(value_per_unit(w.config, kpi), rel=1e-3)


def test_unsettled_lagged_stages_are_unobserved_not_zero(saas, tmp_path) -> None:  # noqa: ANN001
    import pyarrow.parquet as pq

    brand, w = saas
    export_world(brand, w, tmp_path / "s", kpi="signups", warts=False)
    rows = pq.read_table(tmp_path / "s" / "kpi_daily.parquet").to_pandas()
    cfg = w.config
    last = cfg.start_date + timedelta(days=cfg.n_days - 1)
    lags = {st.name: st.report_lag_days for st in cfg.funnel.stages}
    for name, lag in lags.items():
        mine = rows[rows["kpi_name"] == name]
        unsettled = mine[mine["date"] > last - timedelta(days=lag)]
        settled = mine[mine["date"] <= last - timedelta(days=lag)]
        assert len(unsettled) == lag * len(cfg.geos), name
        assert (~unsettled["observed"]).all() and unsettled["value"].isna().all()
        assert settled["observed"].all() and settled["value"].notna().all()
        if name != "revenue":
            v = settled["value"].to_numpy()
            assert np.array_equal(v, np.round(v)), "counts are integers"
    assert any(lag > 0 for lag in lags.values()), "pick a seed with a lagged stage"


def test_kpi_gaps_are_left_out_of_the_export(tmp_path) -> None:  # noqa: ANN001
    import pyarrow.parquet as pq

    brand, backend = load_brand("saas", 300, seed=0, profile="hard")
    w = backend.world
    cfg = w.config
    assert cfg.kpi_gaps
    export_world(brand, w, tmp_path / "g", warts=False)
    rows = pq.read_table(tmp_path / "g" / "kpi_daily.parquet").to_pandas()
    have = set(zip(rows["date"], rows["geo_id"], rows["kpi_name"], strict=True))
    settle_from = min(
        cfg.start_date + timedelta(days=cfg.n_days - st.report_lag_days) for st in cfg.funnel.stages
    )
    for g in cfg.kpi_gaps:
        for i in range(g.days):
            d = cfg.start_date + timedelta(days=g.start_day + i)
            if d >= settle_from:
                continue
            for geo in [x.geo_id for x in cfg.geos] if g.geo_ids is None else g.geo_ids:
                for st in [x.name for x in cfg.funnel.stages] if g.stages is None else g.stages:
                    assert (d, geo, st) not in have, (d, geo, st)
    report, _ = validate(tmp_path / "g")
    assert report.ok, [f.as_dict() for f in report.errors]


def test_cli_exports_a_business_model(tmp_path, capsys) -> None:  # noqa: ANN001
    out = tmp_path / "lab"
    assert main(["export", "--world", "b2b", "--seed", "2", "--profile", "clean", "--kpi", "won",
                 "--n-days", "200", "--out", str(out)]) == 0  # fmt: skip
    info = json.loads(capsys.readouterr().out)
    assert info
    report, _ = validate(out)
    assert report.ok, [f.as_dict() for f in report.errors]
    with pytest.raises(ValueError, match="not a stage"):
        brand, backend = load_brand("b2b", 200, seed=2, profile="clean")
        export_world(brand, backend.world, tmp_path / "x", kpi="clicks")


def test_saved_business_worlds_reload(tmp_path) -> None:  # noqa: ANN001
    cfg = preset("marketplace", seed=0, n_days=120)
    backend = SimulatedWorldBackend(cfg)
    assert backend.world.truth.truth_version == "2"


@pytest.mark.parametrize("bm", MODELS)
def test_every_business_model_serves(bm: str) -> None:
    from caliper_sim import serve
    from caliper_sim.testing import sim_client

    env = serve.make_env(bm, n_days=120)
    sc = sim_client(env)
    info = sc.http.get("/_sim/info")
    assert info.status_code == 200
    money = {"shopify", "stripe"}
    served = set(info.json()["platforms"])
    assert (served & money == set()) == (not env.config.kpi_is_revenue)
    end = env.clock.today - timedelta(days=2)
    start = end - timedelta(days=6)
    tr = json.dumps({"since": start.isoformat(), "until": end.isoformat()})
    act = f"act_{env.meta.account.id}"
    r = sc.http.get(
        sc.url("meta", f"/v25.0/{act}/insights"),
        params={
            "access_token": sc.token("meta"),
            "level": "campaign",
            "time_increment": "1",
            "time_range": tr,
            "breakdowns": "region",
        },  # fmt: skip
    )
    assert r.status_code == 200
    core = env.google
    r = sc.http.post(
        sc.url("google", f"/v21/customers/{core.cid}/googleAds:search"),
        headers={
            "Authorization": f"Bearer {sc.token('google')}",
            "developer-token": core.developer_token,
        },
        json={
            "query": "SELECT campaign.id, metrics.cost_micros, segments.date, segments.geo_target_region "
            f"FROM geographic_view WHERE segments.date BETWEEN '{start}' AND '{end}'"
        },  # fmt: skip
    )
    assert r.status_code == 200 and r.json()["results"]


# --- review of PR #23 -----------------------------------------------------------------------


@pytest.mark.parametrize("bm", MODELS)
def test_mroi_matches_a_one_percent_intervention(bm: str) -> None:
    """mROI is what +1% of a channel's spend actually does to the KPI, with every
    calibrated scale fixed: halo targets it moves (brand search), the marketplace
    match and the funnel (word of mouth, stage effects) included."""
    from caliper.contracts import Intervention

    s = sample(bm, "typical", 0)
    cfg = s.config
    w = simulate(cfg)
    base = w.kpi.to_pandas()["true_value"].sum()
    for ch in cfg.channels:
        geos = [g.geo_id for g in cfg.geos] if ch.has_geo else ["NATIONAL"]
        iv = Intervention(channel_id=ch.channel_id, geo_ids=geos, start_day=0,
                          end_day=cfg.n_days, spend_multiplier=1.01)  # fmt: skip
        moved = simulate(cfg, [iv]).kpi.to_pandas()["true_value"].sum() - base
        t = next(c for c in w.truth.channels if c.channel_id == ch.channel_id)
        assert t.mroi == pytest.approx(moved / (0.01 * t.spend), rel=1e-6, abs=1e-12), ch.channel_id


def test_mroi_matches_an_intervention_with_duplicate_halos() -> None:
    """Review of PR #23 (round 2): two halos from one source to one target add
    their strengths before saturation, in the world and in its mROI."""
    from caliper.contracts import Intervention, WorldConfig

    data = sample("saas", "typical", 0).config.model_dump()
    first = data["halos"][0]
    data["halos"].append({**first, "strength": 0.35})
    cfg = WorldConfig.model_validate(data)
    w = simulate(cfg)
    base = w.kpi.to_pandas()["true_value"].sum()
    for cid in {h["source"] for h in data["halos"]}:
        ch = next(c for c in cfg.channels if c.channel_id == cid)
        geos = [g.geo_id for g in cfg.geos] if ch.has_geo else ["NATIONAL"]
        iv = Intervention(channel_id=cid, geo_ids=geos, start_day=0, end_day=cfg.n_days,
                          spend_multiplier=1.01)  # fmt: skip
        moved = simulate(cfg, [iv]).kpi.to_pandas()["true_value"].sum() - base
        t = next(c for c in w.truth.channels if c.channel_id == cid)
        assert t.mroi == pytest.approx(moved / (0.01 * t.spend), rel=1e-6), cid


def test_halo_sources_mroi_includes_the_brand_search_they_create() -> None:
    s = sample("saas", "typical", 0)
    assert any(h.source == "audio" for h in s.config.halos)
    with_halos = next(c for c in simulate(s.config).truth.channels if c.channel_id == "audio")
    cfg = s.config.model_copy(update={"halos": []})
    without = next(c for c in simulate(cfg).truth.channels if c.channel_id == "audio")
    assert with_halos.mroi > without.mroi * 1.05


def test_halo_strength_override_is_used() -> None:
    assert sample("dtc", "typical", 0, halo_strength=0).config.halos == []
    halos = sample("dtc", "typical", 0, halo_strength=0.3).config.halos
    assert halos and {h.strength for h in halos} == {0.3}
    drawn = sample("dtc", "typical", 0)
    assert {h.strength for h in drawn.config.halos} == {drawn.params["halo_strength"]}


def test_zero_monthly_churn_is_supported() -> None:
    from caliper_sim.worlds.business import _ltv

    assert _ltv(30.0, 0.0, 0.0, 365) == pytest.approx(30.0 / 30.4375 * 365)
    s = sample("saas", "clean", 0, monthly_churn=0.0, early_churn=0.0)
    assert np.isfinite(value_per_unit(s.config, "signups"))
    tr = simulate(s.config).truth
    assert all(np.isfinite(c.roi) for c in tr.long_run.channels)


@pytest.mark.parametrize("seed", range(6))
def test_black_friday_promos_land_on_black_friday(seed: int) -> None:
    from caliper_sim.worlds.business import black_friday

    cfg = sample("dtc", "typical", seed).config
    fives = [p for p in cfg.promos if p.days == 5]
    end = cfg.start_date + timedelta(days=cfg.n_days)
    expected = [
        black_friday(y)
        for y in range(cfg.start_date.year, end.year + 1)
        if cfg.start_date <= black_friday(y) and black_friday(y) + timedelta(days=5) <= end
    ]
    got = [cfg.start_date + timedelta(days=p.start_day) for p in fives]
    assert got == expected and got, (cfg.start_date, cfg.n_days)
    for d in got:
        assert d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29


# --- the PLG world (D230-D233) --------------------------------------------------------------


def _one_percent(cfg, ch):
    from caliper.contracts import Intervention

    geos = [g.geo_id for g in cfg.geos] if ch.has_geo else ["NATIONAL"]
    return Intervention(channel_id=ch.channel_id, geo_ids=geos, start_day=0, end_day=cfg.n_days,
                        spend_multiplier=1.01)  # fmt: skip


@pytest.mark.parametrize("seed", [0, 1])
def test_plg_long_run_mroi_including_the_loop_matches_a_one_percent_intervention(
    seed: int,
) -> None:
    """D230: the long-run mROI (direct plus loop) and the direct mROI (loop switched off
    for the channel's own units) are what +1% of spend actually does to long-run revenue,
    to the tolerance of the KPI-stage check above."""
    cfg = sample("plg", "typical", seed).config
    w = simulate(cfg)
    lr = w.truth.long_run
    loop = lr.growth_loop
    assert loop is not None and 0 < loop.gain < 1
    total = sum(c.contribution for c in lr.channels)
    direct = sum(c.direct for c in loop.channels)
    for ch in cfg.channels:
        up = simulate(cfg, [_one_percent(cfg, ch)]).truth.long_run
        t = next(c for c in lr.channels if c.channel_id == ch.channel_id)
        moved = sum(c.contribution for c in up.channels) - total
        assert t.mroi == pytest.approx(moved / (0.01 * t.spend), rel=1e-6), ch.channel_id
        lt = next(c for c in loop.channels if c.channel_id == ch.channel_id)
        moved_d = sum(c.direct for c in up.growth_loop.channels) - direct
        assert lt.direct_mroi == pytest.approx(moved_d / (0.01 * t.spend), rel=1e-6)
        assert lt.direct + lt.looped == pytest.approx(t.contribution, rel=1e-9)
        assert lt.direct_mroi < t.mroi


def test_plg_loop_value_is_what_the_loop_adds() -> None:
    """Switching the loop off leaves each channel exactly its direct value, and the
    realised multiplier sits at the steady state 1 / (1 - k) over a 3-year horizon."""
    cfg = sample("plg", "typical", 0).config
    loop = simulate(cfg).truth.long_run.growth_loop
    data = cfg.model_dump()
    data["funnel"]["organic"]["strength"] = 0.0
    off = simulate(WorldConfig.model_validate(data)).truth.long_run
    for c in off.channels:
        lt = next(x for x in loop.channels if x.channel_id == c.channel_id)
        assert c.contribution == pytest.approx(lt.direct, rel=1e-9)
        assert lt.multiplier == pytest.approx(loop.multiplier, rel=0.02)
    k = sample("plg", "typical", 0).params["viral_k"]
    assert loop.gain == pytest.approx(k, rel=1e-12)


def test_plg_viral_coefficient_and_growth_confounding_are_configurable() -> None:
    lo = sample("plg", "typical", 3, viral_k=0.2, growth_confounding=0.0)
    hi = sample("plg", "typical", 3, viral_k=0.7, growth_confounding=1.5)
    assert simulate(lo.config).truth.long_run.growth_loop.gain == pytest.approx(0.2)
    assert simulate(hi.config).truth.long_run.growth_loop.gain == pytest.approx(0.7)
    flat = [c for c in lo.config.channels if "growth_per_year" in c.spend_policy.params]
    assert flat == []
    grow = {
        c.channel_id: c.spend_policy.params["growth_per_year"]
        for c in hi.config.channels
        if "growth_per_year" in c.spend_policy.params
    }
    assert "paid_social" in grow and "city_ooh" not in grow and "organic_social" not in grow
    assert all(g == pytest.approx(1.5 * hi.params["trend_per_year"]) for g in grow.values())
    with pytest.raises(ValidationError):
        bad = hi.config.model_dump()
        bad["channels"][0]["geo_ids"] = ["NOWHERE"]
        WorldConfig.model_validate(bad)


def test_plg_exports_through_the_data_contract(tmp_path) -> None:
    from caliper_sim.brands.presets import Brand

    cfg = sample("plg", "typical", 0).config
    brand = Brand(brand_id="plg", name="plg", timezone="UTC", world=cfg)
    export_world(brand, simulate(cfg), tmp_path, warts=False)
    report, _ = validate(tmp_path)
    assert report.ok, [e.code for e in report.errors]
    m = yaml.safe_load((tmp_path / "dataset.yaml").read_text())
    assert m["kpi"]["name"] == "signups" and m["reporting_currency"] == "AUD"

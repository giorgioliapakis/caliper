"""The spec's `geo_scale` (D381) and `sampler.target_accept` (D384)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from caliper.contracts import ModelSpec
from caliper.engines import KPI_SCALE_FLOOR, MMMDataset, model_population
from caliper.engines.errors import UnsupportedSpecError


def _spec(**kw) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "channels": [
                {"name": "meta", "spend_column": "meta", "adstock": {"max_lag": 4}},
                {"name": "tv", "spend_column": "tv", "adstock": {"max_lag": 4}},
            ],
            "knots": 8,
            **kw,
        }
    )


def _data(geos: int = 5, weeks: int = 52) -> MMMDataset:
    rng = np.random.default_rng(7)
    pop = rng.uniform(2e4, 1e5, geos)
    level = rng.lognormal(0, 0.3, geos)  # regions differ in more than size
    shape = 1 + 0.3 * np.sin(np.arange(weeks) / 52 * 2 * np.pi)
    spend = rng.uniform(0.5, 2, (geos, weeks, 2)) * pop[:, None, None] * 0.01
    kpi = pop[:, None] * level[:, None] * shape * 0.05 + spend.sum(-1) * 2.0
    return MMMDataset(
        dates=[date(2024, 1, 1) + timedelta(weeks=t) for t in range(weeks)],
        geos=[f"g{i}" for i in range(geos)],
        channels=["meta", "tv"],
        kpi=kpi,
        spend=spend,
        population=pop,
    )


def test_unset_options_keep_the_spec_hash() -> None:
    plain = _spec()
    body = plain.canonical_json()
    assert "geo_scale" not in body and "target_accept" not in body
    assert _spec(geo_scale="kpi").spec_hash() != plain.spec_hash()
    assert _spec(sampler={"target_accept": 0.95}).spec_hash() != plain.spec_hash()
    with pytest.raises(ValueError):
        _spec(geo_scale="households")
    with pytest.raises(ValueError):
        _spec(sampler={"target_accept": 1.0})


def test_model_population_is_the_regions_mean_kpi_rescaled() -> None:
    d = _data()
    np.testing.assert_array_equal(model_population(None, d), d.population)
    np.testing.assert_array_equal(model_population("population", d), d.population)
    p = model_population("kpi", d)
    np.testing.assert_allclose(p.sum(), d.population.sum())
    np.testing.assert_allclose(p / p.sum(), d.kpi.mean(1) / d.kpi.mean(1).sum())
    # unobserved cells are left out of the level; a region with none gets the median
    # region's KPI per person, times its own population
    d.kpi_observed = np.ones_like(d.kpi, dtype=bool)
    d.kpi_observed[0, :10] = False
    d.kpi[0, :10] = 1e12
    d.kpi_observed[1] = False
    p = model_population("kpi", d)
    lvl = np.array(
        [d.kpi[g][d.kpi_observed[g]].mean() if d.kpi_observed[g].any() else 0 for g in range(5)]
    )
    rate = lvl / d.population
    rate[1] = np.median(rate[[0, 2, 3, 4]])
    want = rate * d.population
    np.testing.assert_allclose(p, want / want.sum() * d.population.sum())


def test_kpi_scale_ignores_the_holdout() -> None:
    """The review's repro (D390): a region whose KPI jumps in the held-out weeks must get
    the same scale as if those weeks didn't exist."""
    d = _data(geos=3, weeks=20)
    d.kpi[:] = 100.0
    d.population[:] = 1e4
    d.kpi[0, -4:] = 1e6
    np.testing.assert_allclose(model_population("kpi", d, holdout_periods=4), [1e4] * 3)
    assert model_population("kpi", d)[0] > 1e4  # without the holdout it is read, as it should
    from caliper.engines.caliper_rust import arrays

    a = arrays(_spec(geo_scale="kpi", holdout={"last_n_periods": 4}), d)
    np.testing.assert_allclose(a["population"], [1e4] * 3)


def test_kpi_scale_has_a_floor() -> None:
    d = _data(geos=4, weeks=10)
    d.population[:] = 1e4
    d.kpi[:] = 100.0
    d.kpi[3] = 1e-6  # a region that barely sells
    p = model_population("kpi", d)
    rate = np.array([100.0, 100.0, 100.0, 100.0 * KPI_SCALE_FLOOR])
    np.testing.assert_allclose(p, rate / rate.sum() * 4e4)


def test_explicit_population_scaling_keeps_the_default_hash() -> None:
    assert _spec(geo_scale="population").spec_hash() == _spec().spec_hash()


def test_geo_invariance_check_uses_the_engines_scale() -> None:
    """Under geo_scale kpi the check divides by the KPI scale, as the engine does (D390):
    a channel spent in proportion to sales is invariant, and a national buy spread by
    population is not."""
    from caliper.engines.checks import geo_invariant_inputs

    d = _data(geos=5, weeks=52)
    t = np.linspace(1, 3, 52)
    d.spend[:, :, 0] = d.kpi.mean(1)[:, None] * t * 0.01  # follows each region's sales
    d.spend[:, :, 1] = d.population[:, None] * t * 0.01  # national, by population
    by_pop = geo_invariant_inputs(_spec(knots=None), d)["channels"]
    by_kpi = geo_invariant_inputs(_spec(knots=None, geo_scale="kpi"), d)["channels"]
    assert by_pop == ["tv"]
    assert by_kpi == ["meta"]


def test_rust_engine_fits_with_kpi_scaling_and_target_accept() -> None:
    pytest.importorskip("_caliper_engine")
    from caliper.engines.caliper_rust import CaliperRustEngine, arrays, sampler_config

    d = _data()
    spec = _spec(geo_scale="kpi", sampler={"chains": 2, "warmup": 200, "draws": 100})
    np.testing.assert_allclose(arrays(spec, d)["population"], model_population("kpi", d))
    # Unset in the spec: the product's default, 0.9 (D623; it was nuts-rs' 0.85 before).
    assert sampler_config(spec)["target_accept"] == 0.9
    fast = _spec(sampler={"chains": 2, "warmup": 200, "draws": 100, "target_accept": 0.95})
    assert sampler_config(fast)["target_accept"] == 0.95
    out = CaliperRustEngine().fit(spec, d)
    assert np.isfinite(out.draws["roi"]).all()
    b = CaliperRustEngine().fit(fast, d)
    assert b.extra["config"]["sampler"]["target_accept"] == 0.95
    assert np.isfinite(b.draws["roi"]).all()


def test_reference_adapters_refuse_caliper_only_sampler_settings() -> None:
    from caliper_adapters.meridian.convert import plan

    with pytest.raises(UnsupportedSpecError, match="target_accept"):
        plan(_spec(sampler={"target_accept": 0.95}), _data())
    plan(_spec(geo_scale="kpi"), _data())  # Meridian takes any per-region scale
    from caliper_adapters.pymc import PymcMarketingEngine

    with pytest.raises(UnsupportedSpecError, match="geo_scale"):
        PymcMarketingEngine().validate(_spec(geo_scale="kpi"), _data())

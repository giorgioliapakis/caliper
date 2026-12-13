"""Count KPIs through the Caliper engine: the spec's `likelihood` (D204)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset
from caliper.engines.errors import UnsupportedSpecError


def _spec(**kw) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "orders",
            "kpi_is_revenue": False,
            "channels": [
                {"name": "meta", "spend_column": "meta", "adstock": {"max_lag": 4}},
                {"name": "tv", "spend_column": "tv", "adstock": {"max_lag": 4}},
            ],
            "knots": 8,
            **kw,
        }
    )


def _data(geos: int = 4, weeks: int = 52) -> MMMDataset:
    rng = np.random.default_rng(3)
    pop = rng.uniform(2e4, 1e5, geos)
    spend = rng.uniform(0, 2, (geos, weeks, 2)) * pop[:, None, None] * 0.01
    a = np.zeros_like(spend)
    for t in range(weeks):
        a[:, t] = spend[:, t] + (0.5 * a[:, t - 1] if t else 0)
    mu = pop[:, None] * 0.004 + (a / (a + pop[:, None, None] * 0.02)).sum(-1) * pop[:, None] * 0.004
    return MMMDataset(
        dates=[date(2024, 1, 1) + timedelta(weeks=t) for t in range(weeks)],
        geos=[f"g{i}" for i in range(geos)],
        channels=["meta", "tv"],
        kpi=rng.poisson(mu).astype(float),
        spend=spend,
        population=pop,
        revenue_per_kpi=30.0,
    )


def test_unset_likelihood_keeps_the_spec_hash() -> None:
    plain = _spec()
    assert "likelihood" not in plain.canonical_json()
    assert _spec(likelihood="poisson").spec_hash() != plain.spec_hash()
    with pytest.raises(ValueError):
        _spec(likelihood="binomial")


def test_rust_engine_maps_and_fits_count_likelihoods() -> None:
    pytest.importorskip("_caliper_engine")
    from caliper.engines.caliper_rust import CaliperRustEngine, model_config

    assert "likelihood" not in model_config(_spec())
    assert model_config(_spec(likelihood="negative_binomial"))["likelihood"] == "negative_binomial"
    sampler = {"chains": 2, "warmup": 200, "draws": 100}
    out = CaliperRustEngine().fit(_spec(likelihood="negative_binomial", sampler=sampler), _data())
    assert np.isfinite(out.draws["roi"]).all()
    assert "dispersion" in out.draws and "sigma" not in out.draws


def test_non_count_kpis_and_other_engines_are_refused() -> None:
    pytest.importorskip("_caliper_engine")
    from caliper.engines.caliper_rust import CaliperRustEngine

    d = _data()
    d.kpi[0, 3] = 2.5
    with pytest.raises(UnsupportedSpecError, match="whole, non-negative"):
        CaliperRustEngine().validate(_spec(likelihood="poisson"), d)
    from caliper_adapters.meridian import MeridianEngine

    with pytest.raises(UnsupportedSpecError, match="likelihood"):
        MeridianEngine().validate(_spec(likelihood="poisson"), _data())

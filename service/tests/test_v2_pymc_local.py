"""End-to-end test for local PyMC-Marketing + nutpie engine and PyMCResponseSurface (D716)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from caliper.contracts import ChannelSpec, ModelSpec
from caliper.contracts.spec import (
    Adstock,
    AdstockFamily,
    SamplerSettings,
    Saturation,
    SaturationFamily,
)
from caliper.engines import MMMDataset
from caliper.engines.pymc_local import PyMCLocalEngine
from caliper.engines.response import (
    GroupCap,
    ResponseSurface,
    optimize_risk_adjusted_budget,
    summarize_profit_gain,
)

pytest.importorskip("pymc_marketing")
pytest.importorskip("nutpie")


def _tiny_panel(n_geos: int = 2, n_weeks: int = 28) -> MMMDataset:
    rng = np.random.default_rng(19)
    start = date(2025, 1, 6)
    dates = [start + timedelta(days=7 * i) for i in range(n_weeks)]
    pop = np.array([100_000.0 * (i + 1) for i in range(n_geos)])
    spend = rng.uniform(500.0, 2_500.0, size=(n_geos, n_weeks, 2))
    # True signal: meta strong, tiktok weak.
    kpi = (
        20_000.0
        + 3.0 * spend[:, :, 0]
        + 0.4 * spend[:, :, 1]
        + rng.normal(0.0, 600.0, size=(n_geos, n_weeks))
    )
    return MMMDataset(
        dates=dates,
        geos=[f"g{i}" for i in range(n_geos)],
        channels=["meta", "tiktok"],
        kpi=kpi,
        spend=spend,
        population=pop,
        kpi_observed=np.ones((n_geos, n_weeks), dtype=bool),
    )


def test_pymc_local_nutpie_fit_and_response_surface():
    ds = _tiny_panel()
    spec = ModelSpec(
        kpi="revenue",
        kpi_is_revenue=True,
        time_grain="week",
        geo_level="region",
        channels=[
            ChannelSpec(
                name="meta",
                spend_column="meta",
                adstock=Adstock(family=AdstockFamily.GEOMETRIC, max_lag=4),
                saturation=Saturation(family=SaturationFamily.LOGISTIC),
            ),
            ChannelSpec(
                name="tiktok",
                spend_column="tiktok",
                adstock=Adstock(family=AdstockFamily.GEOMETRIC, max_lag=4),
                saturation=Saturation(family=SaturationFamily.LOGISTIC),
            ),
        ],
        seasonality="none",
        sampler=SamplerSettings(chains=2, warmup=100, draws=100, seed=7),
    )

    eng = PyMCLocalEngine()
    out, surface = eng.fit(spec, ds, pooled_geo_beta=True, return_surface=True)

    assert out.extra["sampler"] == "nutpie"
    assert out.extra["pooled_geo_beta"] is True
    assert "roi" in out.draws and "mroi" in out.draws
    assert any(e.metric == "roi" and e.channel == "meta" for e in out.estimates)
    assert isinstance(surface, ResponseSurface)

    # Zero move -> exact 0 profit gain.
    zero = summarize_profit_gain(surface, {"meta": 1.0, "tiktok": 1.0})
    assert zero["delta_spend"] == pytest.approx(0.0)
    assert zero["mean_profit_gain"] == pytest.approx(0.0, abs=1e-6)

    # Group-constrained risk-adjusted optimization runs cleanly on PyMCResponseSurface.
    opt = optimize_risk_adjusted_budget(
        surface,
        total_mult=1.0,
        bounds=(0.6, 1.4),
        group_caps=[GroupCap(name="all_paid", channels=("meta", "tiktok"), max_share=1.0)],
        risk_quantile=0.20,
        max_iters=5,
    )
    assert set(opt["multipliers"].keys()) == {"meta", "tiktok"}
    assert "mean_profit_gain" in opt["summary"]

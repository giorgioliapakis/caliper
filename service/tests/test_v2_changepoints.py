"""Regression tests for native Rust partially-pooled channel changepoints
(Meridian-style time-varying media effects in `engine/core`)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from caliper.contracts import ChannelSpec, ModelSpec
from caliper.contracts.spec import SamplerSettings
from caliper.engines import MMMDataset
from caliper.engines.caliper_rust import CaliperRustEngine
from caliper.engines.response import CaliperResponseSurface


def _make_shift_dataset(
    *,
    h1_meta_roi: float,
    h2_meta_roi: float,
    seed: int = 77,
    g: int = 12,
    t: int = 52,
) -> MMMDataset:
    rng = np.random.default_rng(seed)
    dates = [date(2025, 1, 5) + timedelta(days=7 * i) for i in range(t)]
    pop = rng.uniform(80_000.0, 220_000.0, size=g)
    spend_meta = rng.uniform(500.0, 2500.0, size=(g, t)) * (pop[:, None] / 120_000.0)
    spend_search = rng.uniform(400.0, 1800.0, size=(g, t)) * (pop[:, None] / 120_000.0)
    spend = np.stack([spend_meta, spend_search], axis=-1)

    t_idx = np.arange(t, dtype=float)
    season = 1.0 + 0.12 * np.sin(2.0 * np.pi * t_idx / 52.0)
    meta_mult = np.where(t_idx >= t // 2, h2_meta_roi, h1_meta_roi)

    kpi = (
        25_000.0 * (pop[:, None] / 120_000.0) * season[None, :]
        + meta_mult[None, :] * spend_meta
        + 2.0 * spend_search
        + rng.normal(0.0, 400.0, size=(g, t))
    )
    return MMMDataset(
        dates=dates,
        geos=[f"G{i:02d}" for i in range(g)],
        channels=["meta", "search"],
        kpi=kpi,
        spend=spend,
        population=pop,
        controls=np.zeros((g, t, 0)),
        control_names=[],
    )


def test_changepoints_spec_validation_and_hash_compat() -> None:
    s1 = ModelSpec(
        kpi="revenue",
        channels=[ChannelSpec(name="meta", spend_column="meta")],
    )
    assert '"changepoints"' not in s1.canonical_json()

    with pytest.raises(ValidationError, match="unknown channels"):
        ModelSpec(
            kpi="revenue",
            channels=[ChannelSpec(name="meta", spend_column="meta")],
            changepoints={"nonexistent": [date(2025, 7, 6)]},
        )


def test_changepoints_recovers_midyear_shift_and_updates_response_surface() -> None:
    ds = _make_shift_dataset(h1_meta_roi=1.0, h2_meta_roi=3.0, seed=77)
    cp_date = ds.dates[len(ds.dates) // 2]

    common = dict(
        kpi="revenue",
        kpi_is_revenue=True,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=[],
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(chains=2, warmup=200, draws=200, seed=42, init_radius=0.5),
    )
    static_spec = ModelSpec(**common)
    cp_spec = ModelSpec(**common, changepoints={"meta": [cp_date]})

    eng = CaliperRustEngine()
    fit_static = eng.fit(static_spec, ds, log_lik=True)
    fit_cp = eng.fit(cp_spec, ds, log_lik=True)

    # Latest-interval multiplier for meta should reflect H2 > H1 (> 1.25), while search stays 1.0
    cp_mult = np.asarray(fit_cp.draws["cp_latest_mult"], dtype=float).reshape(-1, 2)
    meta_latest_med = float(np.median(cp_mult[:, 0]))
    search_latest_med = float(np.median(cp_mult[:, 1]))
    assert meta_latest_med > 1.25, f"expected meta H2 multiplier > 1.25, got {meta_latest_med:.3f}"
    assert np.allclose(search_latest_med, 1.0)

    # Log-likelihood should improve dramatically when capturing the real shift
    ll_static = float(np.nanmean(fit_static.draws["log_lik"]))
    ll_cp = float(np.nanmean(fit_cp.draws["log_lik"]))
    assert ll_cp > ll_static + 0.1, f"expected changepoint LL ({ll_cp:.3f}) > static ({ll_static:.3f})"

    # CaliperResponseSurface should automatically project higher future revenue for scaling meta
    surf_static = CaliperResponseSurface.from_fit(static_spec, ds, fit_static.draws, horizon_weeks=13)
    surf_cp = CaliperResponseSurface.from_fit(cp_spec, ds, fit_cp.draws, horizon_weeks=13)
    assert surf_cp.model.factors is not None
    base_plan = surf_cp.baseline_plan.copy()
    up_plan = base_plan.copy()
    up_plan[:, 0, :] *= 1.3  # +30% meta spend
    delta_static = float(np.median(surf_static.evaluate_plan(up_plan) - surf_static.evaluate_plan(base_plan)))
    delta_cp = float(np.median(surf_cp.evaluate_plan(up_plan) - surf_cp.evaluate_plan(base_plan)))
    assert delta_cp > delta_static * 1.15, (
        f"expected changepoint surface to project higher H2 meta lift ({delta_cp:,.0f} vs {delta_static:,.0f})"
    )


def test_changepoints_partial_pooling_shrinks_null_shift_toward_static() -> None:
    ds = _make_shift_dataset(h1_meta_roi=2.0, h2_meta_roi=2.0, seed=91)
    cp_date = ds.dates[len(ds.dates) // 2]

    cp_spec = ModelSpec(
        kpi="revenue",
        kpi_is_revenue=True,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=[],
        seasonality="knots",
        geo_scale="kpi",
        changepoints={"meta": [cp_date]},
        sampler=SamplerSettings(chains=2, warmup=200, draws=200, seed=42, init_radius=0.5),
    )
    fit_cp = CaliperRustEngine().fit(cp_spec, ds)
    cp_mult = np.asarray(fit_cp.draws["cp_latest_mult"], dtype=float).reshape(-1, 2)
    meta_latest_med = float(np.median(cp_mult[:, 0]))
    assert 0.85 <= meta_latest_med <= 1.15, (
        f"expected partial pooling to shrink null changepoint near 1.0, got {meta_latest_med:.3f}"
    )

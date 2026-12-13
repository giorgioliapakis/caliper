"""Regression tests for Haus-parity geo extensions (cooldown, multi-cell, halo)
and the safe autonomous model-improvement loop (`caliper.iterate`)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from caliper.contracts import ChannelSpec, ModelSpec
from caliper.contracts.geo import (
    GeoCell,
    GeoDesignRequest,
    GeoExperimentType,
    GeoMethod,
    GeoReadoutRequest,
)
from caliper.contracts.spec import SamplerSettings
from caliper.engines import MMMDataset
from caliper.geo import (
    design,
    design_multicell,
    readout,
    readout_halo,
    readout_with_cooldown,
    summarize_multicell_curve,
)
from caliper.iterate import iterate_model


def _make_geo_panel(
    *,
    n_geos: int = 24,
    n_days: int = 120,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = date(2026, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    geos = [f"G{i:02d}" for i in range(n_geos)]
    geo_scale = rng.uniform(0.6, 1.8, size=n_geos)
    t_idx = np.arange(n_days, dtype=float)
    season = 1.0 + 0.12 * np.sin(2 * np.pi * t_idx / 7.0) + 0.05 * np.sin(2 * np.pi * t_idx / 30.0)

    rows = []
    for gi, g in enumerate(geos):
        base = 200.0 * geo_scale[gi] * season
        noise = rng.normal(0.0, 2.5 * geo_scale[gi], size=n_days)
        conv = np.maximum(1.0, base + noise)
        organic = np.maximum(1.0, 120.0 * geo_scale[gi] * season + rng.normal(0.0, 1.5, size=n_days))
        unrelated = np.maximum(1.0, 80.0 * geo_scale[gi] * season + rng.normal(0.0, 1.5, size=n_days))
        spend = np.maximum(5.0, 50.0 * geo_scale[gi] * season * (1.0 + 0.03 * rng.normal(size=n_days)))
        for ti, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "geo": g,
                    "conversions": float(conv[ti]),
                    "organic_signups": float(organic[ti]),
                    "unrelated_kpi": float(unrelated[ti]),
                    "meta": float(spend[ti]),
                }
            )
    return pd.DataFrame(rows)


def test_readout_with_cooldown_captures_delayed_carryover() -> None:
    df = _make_geo_panel(n_geos=24, n_days=120, seed=11)
    pre_df = df[df["date"] < date(2026, 3, 20)].copy()

    ds = design(
        pre_df,
        GeoDesignRequest(
            kpi="conversions",
            cells=[GeoCell(experiment_type=GeoExperimentType.HEAVY_UP, channel_ids=["meta"], budget_pct=0.5)],
            experiment_duration_days=21,
            n_candidates=2_000,
            n_ranked_candidates=25,
            design_output_count=1,
            seed=11,
        ),
    )
    chosen = ds.designs[0]
    treated = set(chosen.cells[0].treatment_geos)

    test_start = date(2026, 3, 20)
    test_end = test_start + timedelta(days=20)
    cooldown_end = test_end + timedelta(days=10)

    # Plant +30/day/geo lift during active test AND +15/day/geo delayed carryover in cooldown
    in_test_mask = df["geo"].isin(treated) & (df["date"] >= test_start) & (df["date"] <= test_end)
    cool_mask = df["geo"].isin(treated) & (df["date"] > test_end) & (df["date"] <= cooldown_end)
    df.loc[in_test_mask, "meta"] *= 1.5
    df.loc[in_test_mask, "conversions"] += 30.0
    df.loc[cool_mask, "conversions"] += 15.0

    req = GeoReadoutRequest(
        design=chosen,
        analysis_start=test_start,
        analysis_end=test_end,
        methods=[GeoMethod.TBR_HAC, GeoMethod.SYNTHDID],
        n_placebo_candidates=500,
        n_top_placebos=50,
    )
    res = readout_with_cooldown(df, req, cooldown_days=10)
    assert res.cooldown_days == 10
    assert len(res.breakdowns) >= 2
    for b in res.breakdowns:
        assert b.in_test_lift > 0
        assert b.cooldown_lift > 0
        assert b.total_lift > b.in_test_lift
        assert b.carryover_share is not None and 0.05 < b.carryover_share < 0.6


def test_readout_halo_detects_positive_halo_and_null_spillover() -> None:
    df = _make_geo_panel(n_geos=24, n_days=120, seed=19)
    pre_df = df[df["date"] < date(2026, 3, 25)].copy()

    ds = design(
        pre_df,
        GeoDesignRequest(
            kpi="conversions",
            cells=[GeoCell(experiment_type=GeoExperimentType.HEAVY_UP, channel_ids=["meta"], budget_pct=0.5)],
            experiment_duration_days=21,
            n_candidates=2_000,
            n_ranked_candidates=25,
            design_output_count=1,
            seed=19,
        ),
    )
    chosen = ds.designs[0]
    treated = set(chosen.cells[0].treatment_geos)

    test_start = date(2026, 3, 25)
    test_end = test_start + timedelta(days=20)
    mask = df["geo"].isin(treated) & (df["date"] >= test_start) & (df["date"] <= test_end)
    df.loc[mask, "meta"] *= 1.5
    df.loc[mask, "conversions"] += 25.0
    # Strong halo on organic_signups, zero spillover on unrelated_kpi
    df.loc[mask, "organic_signups"] += 20.0

    req = GeoReadoutRequest(
        design=chosen,
        analysis_start=test_start,
        analysis_end=test_end,
        methods=[GeoMethod.SYNTHDID],
        n_placebo_candidates=500,
        n_top_placebos=50,
    )
    halo = readout_halo(df, req, ["organic_signups", "unrelated_kpi"])
    by_kpi = {s.kpi: s for s in halo.summaries}
    assert by_kpi["organic_signups"].verdict == "positive_halo"
    assert by_kpi["unrelated_kpi"].verdict == "no_significant_spillover"


def test_design_multicell_and_saturation_curve_summary() -> None:
    df = _make_geo_panel(n_geos=28, n_days=120, seed=23)
    pre_df = df[df["date"] < date(2026, 3, 25)].copy()

    ds = design_multicell(
        pre_df,
        channel_id="meta",
        kpi="conversions",
        cells=[("go_dark", -1.0), ("heavy_up", 0.5)],
        experiment_duration_days=21,
        max_conversions_percent=0.4,
        n_candidates=3_000,
        seed=23,
    )
    chosen = ds.designs[0]
    assert len(chosen.cells) == 2

    test_start = date(2026, 3, 25)
    test_end = test_start + timedelta(days=20)
    # Plant diminishing returns: go_dark loses 2.0 conv per $1 cut; heavy_up gains 0.8 conv per $1 added
    for cell in chosen.cells:
        mask = df["geo"].isin(set(cell.treatment_geos)) & (df["date"] >= test_start) & (df["date"] <= test_end)
        if cell.experiment_type == GeoExperimentType.GO_DARK:
            delta_spend = -df.loc[mask, "meta"].copy()
            df.loc[mask, "meta"] = 0.0
            df.loc[mask, "conversions"] += 2.0 * delta_spend
        else:
            delta_spend = 0.5 * df.loc[mask, "meta"].copy()
            df.loc[mask, "meta"] *= 1.5
            df.loc[mask, "conversions"] += 0.8 * delta_spend

    req = GeoReadoutRequest(
        design=chosen,
        analysis_start=test_start,
        analysis_end=test_end,
        methods=[GeoMethod.SYNTHDID],
        n_placebo_candidates=500,
        n_top_placebos=50,
    )
    res = readout(df, req)
    curve = summarize_multicell_curve(res, preferred_method=GeoMethod.SYNTHDID)
    assert len(curve.points) == 2
    assert curve.saturation_ratio is not None
    assert 0.1 < curve.saturation_ratio < 0.75
    assert "diminishing returns" in curve.interpretation.lower()


def test_iterate_model_runs_safe_loop_and_emits_data_requests() -> None:
    rng = np.random.default_rng(101)
    G, T, C = 8, 40, 2
    geos = [f"G{i}" for i in range(G)]
    channels = ["meta", "search"]
    dates = [date(2025, 1, 5) + timedelta(days=7 * t) for t in range(T)]
    pop = np.full(G, 100_000.0)
    spend = rng.uniform(500.0, 2500.0, size=(G, T, C))
    t_norm = np.linspace(-1.0, 1.0, T)
    geo_slopes = rng.normal(0.0, 4000.0, size=G)
    kpi = (
        25_000.0
        + geo_slopes[:, None] * t_norm[None, :]
        + 2.0 * spend[:, :, 0]
        + 1.5 * spend[:, :, 1]
        + rng.normal(0.0, 400.0, size=(G, T))
    )
    # Plant a sharp unexplained anomaly on week 30
    kpi[:, 30] += 8_000.0

    ds = MMMDataset(
        geos=geos,
        dates=dates,
        channels=channels,
        kpi=kpi,
        spend=spend,
        population=pop,
        control_names=[],
        controls=np.zeros((G, T, 0)),
    )
    base_spec = ModelSpec(
        kpi="revenue",
        kpi_is_revenue=True,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in channels],
        controls=[],
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(chains=2, warmup=120, draws=120, seed=42, init_radius=0.5),
    )

    out = iterate_model(
        base_spec,
        ds,
        validation_warnings=[
            {"code": "W_DATA_UNKNOWN_GEO_SPEND", "message": "4% of meta spend has UNKNOWN geo"}
        ],
        verify_spikein=False,
    )
    d = out.to_dict()
    assert len(d["candidates"]) >= 4
    assert d["winning_candidate"] in {c["name"] for c in d["candidates"]}
    # Should emit at least the anomaly control request and data quality request
    cats = {r["category"] for r in d["data_requests"]}
    assert "control_column" in cats
    assert "data_quality" in cats

"""Tests for Rust GeoMethod.SYNTHDID (D717) and generic residual anomaly detection (D718)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from caliper.anomalies import detect_anomalies
from caliper.contracts.geo import (
    GeoCell,
    GeoCellDesign,
    GeoDesign,
    GeoDesignRequest,
    GeoExperimentType,
    GeoMethod,
    GeoReadoutRequest,
)
from caliper.engines import MMMDataset
from caliper.geo import readout


def test_synthdid_readout_recovers_lift_and_iroas():
    rng = np.random.default_rng(717)
    start = date(2025, 1, 1)
    n_pre, n_test = 60, 20
    n_total = n_pre + n_test
    dates = [start + timedelta(days=i) for i in range(n_total)]
    geos = [f"g{i}" for i in range(12)]
    treated = {"g0", "g1", "g2"}
    true_daily_per_geo = 50.0  # total lift = 50 * 3 * 20 = 3000

    rows = []
    for g_idx, g in enumerate(geos):
        alpha_i = 500.0 + 40.0 * g_idx
        for i, dt in enumerate(dates):
            beta_t = 30.0 * np.sin(2 * np.pi * i / 7.0) + 1.2 * i
            y = alpha_i + beta_t + rng.normal(0.0, 8.0)
            spend = 100.0
            if i >= n_pre and g in treated:
                y += true_daily_per_geo
                spend = 125.0
            rows.append({"date": dt, "geo": g, "revenue": y, "meta": spend})
    df = pd.DataFrame(rows)

    cell = GeoCell(
        experiment_type=GeoExperimentType.HEAVY_UP, channel_ids=["meta"], budget_pct=0.25
    )
    req_d = GeoDesignRequest(kpi="revenue", cells=[cell], experiment_duration_days=n_test)
    design_obj = GeoDesign(
        design_id="sdid-test-1",
        rank=1,
        max_mde=0.05,
        control_geos=[f"g{i}" for i in range(3, 12)],
        excluded_geos=[],
        data_start=dates[0],
        data_end=dates[n_pre - 1],
        request=req_d,
        cells=[
            GeoCellDesign(
                cell="1",
                experiment_type=GeoExperimentType.HEAVY_UP,
                treatment_geos=["g0", "g1", "g2"],
                mde=0.05,
                mde_abs=500.0,
                p_value_aa=0.5,
                r2=0.95,
                budget=1500.0,
                design_implied_cpic=0.5,
                treatment_conversions_pct=0.25,
                treatment_geo_count=3,
            )
        ],
    )
    ro = readout(
        df,
        GeoReadoutRequest(
            design=design_obj,
            analysis_start=dates[n_pre],
            analysis_end=dates[-1],
            methods=[GeoMethod.SYNTHDID],
        ),
    )
    sdid = ro.cells[0].methods[0]
    assert sdid.method == GeoMethod.SYNTHDID
    lift = next(e for e in sdid.effects if e.metric == "lift")
    iroas = next(e for e in sdid.effects if e.metric == "iroas")

    assert abs(lift.estimate - 3000.0) < 200.0
    assert lift.ci_low is not None and lift.ci_high is not None
    assert lift.ci_low <= 3000.0 <= lift.ci_high
    assert abs(iroas.estimate - 2.0) < 0.2
    assert len(sdid.cumulative_lift) == n_test


def test_detect_anomalies_finds_national_spike_and_geo_drop_without_flagging_trends():
    rng = np.random.default_rng(718)
    n_geos, n_weeks = 8, 60
    start = date(2025, 1, 6)
    dates = [start + timedelta(days=7 * i) for i in range(n_weeks)]
    geos = [f"g{i}" for i in range(n_geos)]
    pop = np.full(n_geos, 100_000.0)
    spend = rng.uniform(500.0, 1500.0, size=(n_geos, n_weeks, 2))

    # Smooth seasonal baseline + distinct linear growth per geo (should NOT trigger anomalies).
    t = np.arange(n_weeks, dtype=float)
    kpi = np.zeros((n_geos, n_weeks))
    for g in range(n_geos):
        slope = -8.0 + 3.5 * g
        kpi[g] = (
            10_000.0
            + slope * t
            + 800.0 * np.sin(2 * np.pi * t / 52.0)
            + 0.5 * spend[g, :, 0]
            + rng.normal(0.0, 120.0, size=n_weeks)
        )

    # Plant one national spike on week 25 (+30%) and one regional drop in g3 on week 42 (-25%).
    kpi[:, 25] += 3000.0
    kpi[3, 42] -= 2500.0

    ds = MMMDataset(
        dates=dates,
        geos=geos,
        channels=["meta", "search"],
        kpi=kpi,
        spend=spend,
        population=pop,
        kpi_observed=np.ones((n_geos, n_weeks), dtype=bool),
    )
    res = detect_anomalies(ds, z_threshold=3.5, top_n=20)
    rows = res["anomalies"]

    nat_hits = [r for r in rows if r["scope"] == "national" and r["date"] == dates[25].isoformat()]
    geo_hits = [
        r
        for r in rows
        if r["scope"] == "geo" and r["geo"] == "g3" and r["date"] == dates[42].isoformat()
    ]
    assert len(nat_hits) == 1 and nat_hits[0]["direction"] == "spike"
    assert len(geo_hits) == 1 and geo_hits[0]["direction"] == "drop"

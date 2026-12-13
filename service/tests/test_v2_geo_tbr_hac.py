"""Tests for autocorrelation- and selection-robust TBR-HAC geo readout (D714)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from caliper.contracts.geo import (
    GeoCell,
    GeoCellDesign,
    GeoDesign,
    GeoDesignRequest,
    GeoExperimentType,
    GeoMethod,
    GeoReadoutRequest,
)
from caliper.geo import readout


def _synthetic_geo_frame(
    n_pre: int = 120,
    n_test: int = 30,
    lift_per_day: float = 200.0,
    ar_rho: float = 0.7,
    seed: int = 11,
) -> tuple[pd.DataFrame, date, date]:
    rng = np.random.default_rng(seed)
    start = date(2025, 1, 1)
    n_total = n_pre + n_test
    dates = [start + timedelta(days=i) for i in range(n_total)]
    geos = [f"g{i}" for i in range(10)]
    treated = {"g0", "g1", "g2"}

    t = np.arange(n_total, dtype=float)
    base_wave = 1000.0 + 200.0 * np.sin(2 * np.pi * t / 7.0)
    rows = []
    for g in geos:
        e = np.zeros(n_total)
        for i in range(n_total):
            e[i] = (ar_rho * e[i - 1] if i > 0 else 0.0) + rng.normal(0.0, 25.0)
        for i, dt in enumerate(dates):
            y = base_wave[i] + e[i]
            spend = 100.0
            if i >= n_pre and g in treated:
                y += lift_per_day / len(treated)
                spend = 150.0
            rows.append({"date": dt, "geo": g, "revenue": y, "meta": spend})
    df = pd.DataFrame(rows)
    return df, dates[n_pre], dates[-1]


def test_tbr_hac_recovers_lift_and_iroas_with_wider_se_under_autocorrelation():
    cell = GeoCell(experiment_type=GeoExperimentType.HEAVY_UP, channel_ids=["meta"], budget_pct=0.5)
    req_d = GeoDesignRequest(kpi="revenue", cells=[cell], experiment_duration_days=30)
    true_lift = 200.0 * 30.0  # 6000

    hac_cov = 0
    cls_cov = 0
    se_ratios = []
    for seed in range(25):
        df, t_start, t_end = _synthetic_geo_frame(lift_per_day=200.0, ar_rho=0.7, seed=seed)
        design_obj = GeoDesign(
            design_id=f"test-d-{seed}",
            rank=1,
            max_mde=0.05,
            control_geos=[f"g{i}" for i in range(3, 10)],
            excluded_geos=[],
            data_start=date(2025, 1, 1),
            data_end=t_start - timedelta(days=1),
            request=req_d,
            cells=[
                GeoCellDesign(
                    cell="1",
                    experiment_type=GeoExperimentType.HEAVY_UP,
                    treatment_geos=["g0", "g1", "g2"],
                    mde=0.05,
                    mde_abs=1500.0,
                    p_value_aa=0.5,
                    r2=0.95,
                    budget=4500.0,
                    design_implied_cpic=1.0,
                    treatment_conversions_pct=0.3,
                    treatment_geo_count=3,
                )
            ],
        )
        ro = readout(
            df,
            GeoReadoutRequest(
                design=design_obj,
                analysis_start=t_start,
                analysis_end=t_end,
                methods=[GeoMethod.CLASSIC_TBR, GeoMethod.TBR_HAC],
            ),
        )
        by_m = {m.method: m for m in ro.cells[0].methods}
        hac = by_m[GeoMethod.TBR_HAC]
        classic = by_m[GeoMethod.CLASSIC_TBR]

        hac_lift = next(e for e in hac.effects if e.metric == "lift")
        cls_lift = next(e for e in classic.effects if e.metric == "lift")
        hac_iroas = next(e for e in hac.effects if e.metric == "iroas")

        assert abs(hac_lift.estimate - cls_lift.estimate) < 1e-6
        assert hac_lift.ci_low is not None and hac_lift.ci_high is not None
        assert hac_iroas.estimate > 0.0
        assert len(hac.cumulative_lift) == 30
        hac_cov += int(hac_lift.ci_low <= true_lift <= hac_lift.ci_high)
        cls_cov += int(cls_lift.ci_low <= true_lift <= cls_lift.ci_high)
        se_ratios.append(hac_lift.standard_deviation / cls_lift.standard_deviation)

    # Under strong AR(1) residuals (rho=0.7), HAC SE is strictly larger and achieves higher coverage.
    assert float(np.median(se_ratios)) > 1.4
    assert hac_cov >= cls_cov
    assert hac_cov >= 19  # >= 76% on 25 strongly autocorrelated trials

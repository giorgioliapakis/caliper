"""Unit tests for Caliper v2 foundations: geo_trend, proper scoring, spike-in, and MCP advisor (D712)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from caliper.contracts import ChannelSpec, ModelSpec
from caliper.engines import MMMDataset
from caliper.engines.caliper_rust import _season_term, geo_seasonality
from caliper.mcp.advisor import build_diagnosis
from caliper.multiverse.scoring import crps_samples, evaluate_roi_posterior, winkler_interval_score
from caliper.multiverse.stack import default_multiverse_specs
from caliper.spikein import PROBE_CHANNEL, inject_spikein_channel


def _tiny_spec(**kwargs) -> ModelSpec:
    return ModelSpec(
        kpi="revenue",
        channels=[
            ChannelSpec(name="meta", spend_column="meta"),
            ChannelSpec(name="search", spend_column="search"),
        ],
        **kwargs,
    )


def _tiny_dataset(n_geos: int = 4, n_weeks: int = 40) -> MMMDataset:
    rng = np.random.default_rng(7)
    start = date(2025, 1, 6)
    dates = [start + timedelta(days=7 * i) for i in range(n_weeks)]
    pop = np.array([100_000.0 * (i + 1) for i in range(n_geos)])
    spend = rng.uniform(1_000.0, 5_000.0, size=(n_geos, n_weeks, 2))
    kpi = rng.uniform(20_000.0, 80_000.0, size=(n_geos, n_weeks))
    return MMMDataset(
        dates=dates,
        geos=[f"g{i}" for i in range(n_geos)],
        channels=["meta", "search"],
        kpi=kpi,
        spend=spend,
        population=pop,
        kpi_observed=np.ones((n_geos, n_weeks), dtype=bool),
    )


def test_geo_trend_spec_hash_and_basis():
    sp_default = _tiny_spec()
    sp_none = _tiny_spec(geo_trend=None)
    sp_on = _tiny_spec(geo_trend=True)
    assert sp_default.spec_hash() == sp_none.spec_hash()
    assert sp_on.spec_hash() != sp_default.spec_hash()

    # Short window (<78 weeks): Fourier seasonality is off, but geo_trend still activates 1 term.
    short_dates = [date(2025, 1, 6) + timedelta(days=7 * i) for i in range(40)]
    assert geo_seasonality(sp_default, short_dates) is None
    gs_short = geo_seasonality(sp_on, short_dates)
    assert gs_short is not None
    assert gs_short["n_terms"] == 1
    assert len(gs_short["basis"]) == 40
    assert gs_short["basis"][0] == pytest.approx(-1.0)
    assert gs_short["basis"][-1] == pytest.approx(1.0)
    assert _season_term("1", has_season=False, has_trend=True) == "trend"

    # Long window (>=78 weeks): 4 Fourier terms + 1 trend term = 5 terms.
    long_dates = [date(2024, 1, 1) + timedelta(days=7 * i) for i in range(90)]
    gs_long = geo_seasonality(sp_on, long_dates)
    assert gs_long is not None
    assert gs_long["n_terms"] == 5
    assert _season_term("5", has_season=True, has_trend=True) == "trend"


def test_proper_scoring_penalizes_wide_intervals():
    # Both intervals cover truth=2.0, but the 25x wide interval has a much worse Winkler score.
    tight = winkler_interval_score(1.5, 2.7, 2.0, alpha=0.10)
    wide = winkler_interval_score(0.2, 5.0, 2.0, alpha=0.10)
    assert tight < wide

    # Missing truth is penalized sharply by 2/alpha = 20x log distance.
    missed = winkler_interval_score(0.5, 0.9, 2.0, alpha=0.10)
    assert missed > wide

    # CRPS on tight samples centered at truth beats wide noisy samples.
    rng = np.random.default_rng(1)
    sharp_draws = np.exp(rng.normal(np.log(2.0), 0.1, size=500))
    diffuse_draws = np.exp(rng.normal(np.log(2.0), 1.0, size=500))
    assert crps_samples(sharp_draws, 2.0) < crps_samples(diffuse_draws, 2.0)

    scores = evaluate_roi_posterior({"meta": sharp_draws}, {"meta": 2.0})
    assert len(scores) == 1
    assert scores[0].covered is True
    assert scores[0].abs_log_err < 0.1


def test_default_multiverse_specs_structure():
    sp = _tiny_spec(knots=10)
    grid = default_multiverse_specs(sp, n_weeks=40)
    assert set(grid.keys()) == {
        "baseline",
        "geo_trend",
        "long_carryover",
        "smoother_baseline",
        "sceptical_prior",
    }
    assert grid["geo_trend"].geo_trend is True
    assert all(c.adstock.max_lag == 16 for c in grid["long_carryover"].channels)
    assert grid["smoother_baseline"].knots == 5


def test_spikein_conserves_exact_planted_roi():
    sp = _tiny_spec()
    ds = _tiny_dataset()
    sp_new, ds_new = inject_spikein_channel(sp, ds, true_roi=2.5, spend_share=0.10, seed=99)
    assert PROBE_CHANNEL in ds_new.channels
    assert sp_new.channels[-1].name == PROBE_CHANNEL

    added_kpi = float(np.sum(ds_new.kpi - ds.kpi))
    probe_spend = float(np.sum(ds_new.spend[:, :, -1]))
    assert probe_spend > 0
    assert added_kpi / probe_spend == pytest.approx(2.5, rel=1e-6)


def test_mcp_advisor_splits_agent_and_human_actions():
    diag = build_diagnosis(
        data_health={
            "snapshot_id": "snap-1",
            "kpi_observed_share": 0.88,
            "warnings": [
                {"code": "W_DATA_REGIONAL_TREND", "message": "regions trending apart"},
                {"code": "W_DATA_KPI_LEVEL_SHIFT", "message": "step jump"},
            ],
            "channels": [{"name": "meta", "geo_coverage": 0.75}],
        },
        answers=[
            {"channel": "search", "decision_ready": False, "trust_grade": "C"},
            {"channel": "meta", "decision_ready": True, "trust_grade": "B"},
        ],
        fit_meta={
            "run_id": "run-1",
            "engine": "caliper",
            "converged": False,
            "geo_trend": False,
            "controls": [],
            "has_trust_report": False,
        },
        pending_proposals=1,
    )
    agent_ids = {a["id"] for a in diag["agent_executable"]}
    human_ids = {a["id"] for a in diag["human_or_external_required"]}

    assert "spec:enable_geo_trend" in agent_ids
    assert "fit:resolve_convergence" in agent_ids
    assert "diag:run_multiverse_and_spikein" in agent_ids
    assert "agent:design_test:search" in agent_ids

    assert "data:verify_tracking_break" in human_ids
    assert "data:fill_missing_kpi_days" in human_ids
    assert "data:geo_coverage:meta" in human_ids
    assert "experiment:geo_test:search" in human_ids
    assert "data:add_controls" in human_ids
    assert "governance:review_proposals" in human_ids

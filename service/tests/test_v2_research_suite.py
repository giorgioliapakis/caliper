"""End-to-end regression tests for the four v2.1 research modules:
1. Proactive control screening with mediator guard (`caliper.controls_screen`)
2. Time-varying ROI & creative fatigue decomposition (`caliper.time_varying`)
3. Rotating pulsed geo-experiment scheduler (`caliper.geo.design_pulsed_geo`)
4. Full-funnel joint trial-to-paid propagation (`caliper.funnel`)
5. Multi-quarter sequential Value of Information (`caliper.voi_multi`)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from caliper.contracts import ChannelSpec, ModelSpec
from caliper.contracts.spec import SamplerSettings
from caliper.controls_screen import screen_controls
from caliper.engines import MMMDataset
from caliper.funnel import analyze_funnel
from caliper.geo import design_pulsed_geo
from caliper.time_varying import estimate_time_varying_roi
from caliper.voi_multi import compute_multi_quarter_voi


def test_screen_controls_accepts_true_confounder_and_rejects_mediator_and_noise() -> None:
    rng = np.random.default_rng(77)
    G, T, C = 10, 52, 2
    dates = [date(2025, 1, 5) + timedelta(days=7 * t) for t in range(T)]
    spend = rng.uniform(500.0, 2500.0, size=(G, T, C))

    # True exogenous confounder (promo calendar uncorrelated with spend)
    promo = rng.binomial(1, 0.25, size=(G, T)).astype(float)
    # Post-treatment mediator caused by lagged meta spend
    mediator = np.zeros((G, T), dtype=float)
    mediator[:, 1:] = 0.9 * spend[:, :-1, 0] + rng.normal(0.0, 60.0, size=(G, T - 1))
    mediator[:, 0] = 0.9 * spend[:, 0, 0]
    # Pure noise candidate
    noise = rng.normal(0.0, 1.0, size=(G, T))

    kpi = (
        20_000.0
        + 2.0 * spend[:, :, 0]
        + 1.5 * spend[:, :, 1]
        + 4_500.0 * promo
        + rng.normal(0.0, 300.0, size=(G, T))
    )
    ds = MMMDataset(
        dates=dates,
        geos=[f"G{i}" for i in range(G)],
        channels=["meta", "search"],
        kpi=kpi,
        spend=spend,
        population=np.full(G, 100_000.0),
        controls=np.zeros((G, T, 0)),
        control_names=[],
    )

    res = screen_controls(
        ds,
        candidates={
            "promo_calendar": promo,
            "post_meta_visits": mediator,
            "random_noise": noise,
        },
    )
    by_name = {i.name: i for i in res.items}
    assert by_name["promo_calendar"].verdict == "accept"
    assert by_name["promo_calendar"].oos_gain_pct > 0.05
    assert by_name["post_meta_visits"].verdict == "reject_mediator_risk"
    assert by_name["random_noise"].verdict == "reject_no_gain"
    assert "promo_calendar" in res.accepted
    assert "post_meta_visits" in res.rejected


def test_time_varying_roi_separates_creative_fatigue_from_stable_channel() -> None:
    rng = np.random.default_rng(88)
    G, T = 10, 52
    dates = [date(2025, 1, 5) + timedelta(days=7 * t) for t in range(T)]
    spend_meta = rng.uniform(1000.0, 2000.0, size=(G, T))
    spend_search = rng.uniform(800.0, 1600.0, size=(G, T))
    spend = np.stack([spend_meta, spend_search], axis=-1)

    # Meta ROI decays from 3.2 -> 1.1 alongside falling creative freshness (spend stays flat)
    freshness = np.linspace(0.95, 0.20, T)
    true_meta_roi_t = 0.7 + 2.6 * freshness
    kpi = (
        18_000.0
        + spend_meta * true_meta_roi_t[None, :]
        + spend_search * 2.0
        + rng.normal(0.0, 250.0, size=(G, T))
    )
    ds = MMMDataset(
        dates=dates,
        geos=[f"G{i}" for i in range(G)],
        channels=["meta", "search"],
        kpi=kpi,
        spend=spend,
        population=np.full(G, 100_000.0),
        controls=np.zeros((G, T, 0)),
        control_names=[],
    )

    res = estimate_time_varying_roi(ds, n_knots=5, creative_freshness={"meta": freshness})
    by_ch = {c.channel: c for c in res.channels}
    assert by_ch["meta"].early_roi > by_ch["meta"].late_roi + 0.8
    assert by_ch["meta"].diagnosis == "creative_fatigue_likely"
    assert by_ch["meta"].creative_freshness_corr is not None and by_ch["meta"].creative_freshness_corr > 0.7
    assert by_ch["search"].diagnosis == "stable"


def test_design_pulsed_geo_rotates_disjoint_waves_and_enforces_guardrails() -> None:
    rng = np.random.default_rng(31)
    n_geos, n_days = 30, 90
    start = date(2026, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    t_idx = np.arange(n_days, dtype=float)
    season = 1.0 + 0.12 * np.sin(2 * np.pi * t_idx / 7.0)
    rows = []
    for gi in range(n_geos):
        scale = rng.uniform(0.7, 1.5)
        conv = np.maximum(1.0, 200.0 * scale * season + rng.normal(0.0, 2.0 * scale, size=n_days))
        sp = np.maximum(5.0, 50.0 * scale * season * (1.0 + 0.03 * rng.normal(size=n_days)))
        for ti, d in enumerate(dates):
            rows.append({"date": d, "geo": f"G{gi:02d}", "conversions": float(conv[ti]), "meta": float(sp[ti])})
    df = pd.DataFrame(rows)

    with pytest.raises(ValueError, match="learning phase"):
        design_pulsed_geo(df, channel_id="meta", start_date="2026-04-01", pulse_days=7)
    with pytest.raises(ValueError, match="carryover"):
        design_pulsed_geo(df, channel_id="meta", start_date="2026-04-01", cooldown_days=5)

    sched = design_pulsed_geo(
        df,
        channel_id="meta",
        start_date="2026-04-01",
        budget_pct=0.35,
        n_waves=3,
        pulse_days=21,
        cooldown_days=14,
        n_candidates=2_000,
        seed=31,
    )
    assert len(sched.waves) == 3
    seen: set[str] = set()
    for w in sched.waves:
        overlap = seen & set(w.treatment_geos)
        assert not overlap, f"Wave {w.wave} reused treated geos {overlap}"
        seen.update(w.treatment_geos)


def test_analyze_funnel_recovers_lagged_trial_to_paid_bridge() -> None:
    rng = np.random.default_rng(55)
    G, T, C = 8, 44, 2
    dates = [date(2025, 1, 5) + timedelta(days=7 * t) for t in range(T)]
    spend = rng.uniform(400.0, 2000.0, size=(G, T, C))
    upper_trials = (
        400.0
        + 0.08 * spend[:, :, 0]
        + 0.05 * spend[:, :, 1]
        + rng.normal(0.0, 12.0, size=(G, T))
    )
    # 7-day trial lag: 5% convert same week, 15% convert next week -> 20% total rate
    downstream_paid = np.zeros((G, T), dtype=float)
    for t in range(T):
        w0 = 0.05 * upper_trials[:, t]
        w1 = 0.15 * upper_trials[:, t - 1] if t >= 1 else 0.15 * upper_trials[:, 0]
        downstream_paid[:, t] = 20.0 + w0 + w1 + rng.normal(0.0, 1.5, size=G)

    ds_up = MMMDataset(
        dates=dates,
        geos=[f"G{i}" for i in range(G)],
        channels=["meta", "search"],
        kpi=upper_trials,
        spend=spend,
        population=np.full(G, 100_000.0),
        controls=np.zeros((G, T, 0)),
        control_names=[],
    )
    spec = ModelSpec(
        kpi="trial_starts",
        kpi_is_revenue=True,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ["meta", "search"]],
        controls=[],
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(chains=2, warmup=120, draws=120, seed=42, init_radius=0.5),
    )

    res = analyze_funnel(
        spec,
        ds_up,
        downstream_paid,
        downstream_name="paid_subs",
        ltv_per_downstream=100.0,
        max_lag_periods=2,
        compare_direct=False,
    )
    assert 0.16 < res.bridge.total_rate_median < 0.24
    assert res.bridge.lag_shares[1] > res.bridge.lag_shares[0]
    assert len(res.channels) == 2
    assert all(c.funnel_roi_median > 0 for c in res.channels)


@dataclass
class _StubLinearSurface:
    """Minimal ResponseSurface stub with known per-draw channel ROI slopes."""

    _channels: list[str]
    _base_plan: np.ndarray  # (G, M, F)
    _roi_draws: dict[str, np.ndarray]  # ch -> (N,)

    @property
    def channels(self) -> list[str]:
        return self._channels

    @property
    def geos(self) -> list[str]:
        return ["G0"]

    @property
    def n_draws(self) -> int:
        return len(next(iter(self._roi_draws.values())))

    @property
    def baseline_plan(self) -> np.ndarray:
        return self._base_plan

    def evaluate_plan(self, spend_plan: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_draws, dtype=float)
        for j, ch in enumerate(self._channels):
            sp = float(spend_plan[:, j, :].sum())
            # Mild concavity so scale/cut plans have interior optimum
            base_sp = float(self._base_plan[:, j, :].sum())
            ratio = sp / max(base_sp, 1e-9)
            eff_sp = base_sp * (ratio**0.85)
            out += self._roi_draws[ch] * eff_sp
        return out


def test_multi_quarter_voi_runs_uncertain_channel_and_skips_certain_channel() -> None:
    rng = np.random.default_rng(123)
    n_draws = 600
    # Search: huge uncertainty straddling break-even (0.3 to 2.5) -> huge VOI!
    roi_search = np.clip(rng.normal(1.2, 0.85, size=n_draws), 0.1, 4.0)
    # Meta: tight, clearly profitable (3.0 +/- 0.05) -> expensive holdout, ~0 VOI -> skip_test!
    roi_meta = rng.normal(3.0, 0.05, size=n_draws)

    # 13-week quarterly plan: $1.3M each ($100k/wk)
    base_plan = np.full((1, 2, 13), 100_000.0, dtype=float)
    surf = _StubLinearSurface(
        _channels=["search", "meta"],
        _base_plan=base_plan,
        _roi_draws={"search": roi_search, "meta": roi_meta},
    )
    res = compute_multi_quarter_voi(
        surf,
        {"search": roi_search, "meta": roi_meta},
        horizon_quarters=4,
        test_weeks=4,
        holdout_share=0.20,
        n_sim=200,
        seed=42,
    )
    by_ch = {i.channel: i for i in res.items}
    assert res.items[0].channel == "search"
    assert by_ch["search"].recommendation == "run_test"
    assert by_ch["search"].net_voi_dollars > 0
    assert by_ch["meta"].recommendation == "skip_test"
    assert by_ch["meta"].net_voi_dollars < 0

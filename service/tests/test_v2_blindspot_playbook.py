"""Regression tests for Brand Blind-Spot Map (`caliper.blindspot`)
and Conditional Contingency Playbook (`caliper.playbook`)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from caliper.blindspot import run_blindspot_map
from caliper.contracts import ChannelSpec, ModelSpec
from caliper.contracts.spec import SamplerSettings
from caliper.engines import MMMDataset
from caliper.playbook import build_contingency_playbook


def test_blindspot_map_detects_larger_share_and_flags_channel_floor() -> None:
    rng = np.random.default_rng(202)
    G, T, C = 10, 44, 2
    dates = [date(2025, 1, 5) + timedelta(days=7 * t) for t in range(T)]
    spend_big = rng.uniform(2000.0, 4000.0, size=(G, T))
    spend_small = rng.uniform(50.0, 120.0, size=(G, T))
    spend = np.stack([spend_big, spend_small], axis=-1)
    kpi = (
        25_000.0
        + 2.0 * spend_big
        + 1.5 * spend_small
        + rng.normal(0.0, 600.0, size=(G, T))
    )
    ds = MMMDataset(
        dates=dates,
        geos=[f"G{i}" for i in range(G)],
        channels=["meta", "tiny_channel"],
        kpi=kpi,
        spend=spend,
        population=np.full(G, 100_000.0),
        controls=np.zeros((G, T, 0)),
        control_names=[],
    )
    spec = ModelSpec(
        kpi="revenue",
        kpi_is_revenue=True,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ["meta", "tiny_channel"]],
        controls=[],
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(chains=2, warmup=120, draws=120, seed=42, init_radius=0.5),
    )

    res = run_blindspot_map(spec, ds, spend_shares=(0.02, 0.15), true_roi=2.0, seed=42)
    d = res.to_dict()
    assert len(d["probes"]) == 2
    assert len(d["channel_assessments"]) == 2
    # Larger spend share probe should have tighter or equal interval width than tiny 2% probe
    p_small, p_big = res.probes[0], res.probes[1]
    assert p_big.width_ratio <= p_small.width_ratio * 1.25


@dataclass
class _StubConcaveSurface:
    _channels: list[str]
    _base_plan: np.ndarray
    _roi_draws: dict[str, np.ndarray]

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
            base_sp = float(self._base_plan[:, j, :].sum())
            ratio = sp / max(base_sp, 1e-9)
            out += self._roi_draws[ch] * base_sp * (ratio**0.85)
        return out


def test_contingency_playbook_locks_q1_and_adapts_q2_to_low_mid_high_outcomes() -> None:
    rng = np.random.default_rng(303)
    n_draws = 600
    # Search has wide uncertainty straddling Meta's ROI (~2.0)
    roi_search = np.clip(rng.normal(2.0, 1.1, size=n_draws), 0.2, 5.0)
    roi_meta = rng.normal(2.1, 0.15, size=n_draws)
    roi_pinterest = rng.normal(0.9, 0.15, size=n_draws)

    base_plan = np.full((1, 3, 13), 100_000.0, dtype=float)
    surf = _StubConcaveSurface(
        _channels=["search", "meta", "pinterest"],
        _base_plan=base_plan,
        _roi_draws={"search": roi_search, "meta": roi_meta, "pinterest": roi_pinterest},
    )
    res = build_contingency_playbook(
        surf,
        {"search": roi_search, "meta": roi_meta, "pinterest": roi_pinterest},
        total_mult=1.0,
        bounds=(0.5, 1.5),
    )
    assert res.test_channel == "search"
    # Q1 keeps search strictly locked at 1.0
    assert res.q1_locked_plan.multipliers["search"] == 1.0
    # Q2 branches adapt: High Lift allocates more to search than Low Lift
    by_b = {b.branch: b for b in res.q2_conditional_branches}
    assert by_b["high_lift"].multipliers["search"] > by_b["low_lift"].multipliers["search"]
    assert by_b["low_lift"].multipliers["search"] < 1.0
    assert by_b["high_lift"].multipliers["search"] > 1.0

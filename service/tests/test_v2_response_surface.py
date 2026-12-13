"""Unit tests for engine-neutral ResponseSurface, StackedResponseSurface, and GroupCap optimization (D713)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from caliper.engines.response import (
    GroupCap,
    ResponseSurface,
    StackedResponseSurface,
    apply_multipliers,
    optimize_risk_adjusted_budget,
    summarize_profit_gain,
)


@dataclass
class _LinearConcaveSurface:
    """Deterministic synthetic ResponseSurface: rev_n = sum_j beta_{n,j} * sqrt(spend_j)."""

    _channels: list[str]
    _geos: list[str]
    _plan: np.ndarray  # (G, M, F)
    _beta: np.ndarray  # (N, M)

    @property
    def channels(self) -> list[str]:
        return self._channels

    @property
    def geos(self) -> list[str]:
        return self._geos

    @property
    def n_draws(self) -> int:
        return int(self._beta.shape[0])

    @property
    def baseline_plan(self) -> np.ndarray:
        return self._plan

    def evaluate_plan(self, spend_plan: np.ndarray) -> np.ndarray:
        # Total spend per channel over (G, F).
        sp = spend_plan.sum(axis=(0, 2))  # (M,)
        return self._beta @ np.sqrt(np.maximum(sp, 0.0))


def _make_surface(betas: np.ndarray) -> _LinearConcaveSurface:
    plan = np.ones((2, len(betas[0]), 4), dtype=float) * 100.0  # 800 per channel
    return _LinearConcaveSurface(
        _channels=["search", "meta", "tiktok"],
        _geos=["g0", "g1"],
        _plan=plan,
        _beta=betas,
    )


def test_response_surface_protocol_and_crn():
    rng = np.random.default_rng(1)
    # High ROI on meta, weak ROI on tiktok, moderate on search.
    b1 = rng.normal([40.0, 120.0, 10.0], [2.0, 5.0, 2.0], size=(400, 3))
    b2 = rng.normal([80.0, 110.0, 12.0], [2.0, 5.0, 2.0], size=(400, 3))
    s1 = _make_surface(b1)
    s2 = _make_surface(b2)
    assert isinstance(s1, ResponseSurface)

    stacked = StackedResponseSurface(
        members={"spec_a": s1, "spec_b": s2},
        weights={"spec_a": 0.6, "spec_b": 0.4},
        n_mixture_draws=1000,
        seed=7,
    )
    assert isinstance(stacked, ResponseSurface)

    # Zero-move baseline has exact 0.0 profit gain under common random numbers.
    zero = summarize_profit_gain(stacked, {"search": 1.0, "meta": 1.0, "tiktok": 1.0})
    assert zero["delta_spend"] == pytest.approx(0.0)
    assert zero["mean_profit_gain"] == pytest.approx(0.0)
    assert zero["p05"] == pytest.approx(0.0)
    assert zero["p95"] == pytest.approx(0.0)

    # Shifting from tiktok (low ROI) to meta (high ROI) yields positive profit gain.
    shift = summarize_profit_gain(stacked, {"meta": 1.4, "tiktok": 0.6})
    assert shift["delta_spend"] == pytest.approx(0.0)
    assert shift["mean_profit_gain"] > 0.0
    assert shift["prob_gain"] > 0.99


def test_optimize_risk_adjusted_budget_respects_group_caps():
    rng = np.random.default_rng(2)
    # Meta strongly beats tiktok; search is also strong.
    betas = rng.normal([100.0, 140.0, 10.0], [3.0, 4.0, 2.0], size=(400, 3))
    surf = _make_surface(betas)

    cap = GroupCap(name="paid_social_max", channels=("meta", "tiktok"), max_share=0.65)
    opt = optimize_risk_adjusted_budget(
        surf,
        total_mult=1.0,
        bounds=(0.5, 1.5),
        group_caps=[cap],
        risk_quantile=0.20,
    )
    m = opt["multipliers"]
    # Should move spend out of tiktok into meta/search.
    assert m["tiktok"] < 1.0
    assert m["meta"] > 1.0
    assert opt["summary"]["p20"] > 0.0

    # Verify group cap holds on resulting spend.
    cand = apply_multipliers(surf.baseline_plan, surf.channels, m)
    total = float(cand.sum())
    social = float(cand[:, 1, :].sum() + cand[:, 2, :].sum())
    assert social / total <= 0.65 + 1e-5

"""Conditional Contingency Playbook (`caliper playbook` / MCP `contingency_playbook`).

Simulates a transparent two-stage budget scenario tree across a year without
prescribing arbitrary heuristics:
- Stage 1 (Q1, while geo test runs): Locks the target test channel and computes
  the risk-adjusted optimal allocation across the remaining channels.
- Stage 2 (Q2+, after geo test finishes): Conditions the posterior draws on three
  geo-test outcome regimes for the target channel (Low Lift bottom 25%, Expected
  Lift middle 50%, High Lift top 25%), unlocks the channel, and computes the
  risk-adjusted optimal allocation and profit distribution for each branch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from caliper.engines.response import (
    ResponseSurface,
    optimize_risk_adjusted_budget,
)


class _FilteredResponseSurface:
    """Thin `ResponseSurface` view restricted to a boolean/integer subset of posterior draws."""

    def __init__(self, base: ResponseSurface, indices: np.ndarray) -> None:
        self._base = base
        self._idx = np.asarray(indices, dtype=int)

    @property
    def channels(self) -> list[str]:
        return self._base.channels

    @property
    def geos(self) -> list[str]:
        return self._base.geos

    @property
    def n_draws(self) -> int:
        return int(self._idx.size)

    @property
    def baseline_plan(self) -> np.ndarray:
        return self._base.baseline_plan

    def evaluate_plan(self, spend_plan: np.ndarray) -> np.ndarray:
        return np.asarray(self._base.evaluate_plan(spend_plan), dtype=float)[self._idx]


@dataclass(frozen=True)
class PlaybookBranch:
    branch: str
    condition: str
    probability: float
    branch_roi_median: float
    multipliers: dict[str, float]
    quarterly_spend: dict[str, float]
    median_profit_gain: float
    p20_profit_gain: float
    prob_gain: float


@dataclass(frozen=True)
class ContingencyPlaybookResult:
    test_channel: str
    total_mult: float
    risk_quantile: float
    baseline_quarterly_spend: dict[str, float]
    q1_locked_plan: PlaybookBranch
    q2_conditional_branches: list[PlaybookBranch]
    expected_q2_profit_gain: float
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_channel": self.test_channel,
            "total_mult": self.total_mult,
            "risk_quantile": self.risk_quantile,
            "baseline_quarterly_spend": self.baseline_quarterly_spend,
            "q1_locked_plan": asdict(self.q1_locked_plan),
            "q2_conditional_branches": [asdict(b) for b in self.q2_conditional_branches],
            "expected_q2_profit_gain": round(self.expected_q2_profit_gain, 2),
            "summary": self.summary,
        }


def build_contingency_playbook(
    surface: ResponseSurface,
    roi_draws: dict[str, np.ndarray],
    *,
    test_channel: str | None = None,
    total_mult: float = 1.0,
    bounds: tuple[float, float] = (0.5, 1.5),
    risk_quantile: float = 0.20,
    step: float = 0.05,
) -> ContingencyPlaybookResult:
    """Build a Q1 (test-locked) -> Q2 (conditional on test readout) scenario tree."""
    channels = list(surface.channels)
    base_plan = surface.baseline_plan
    n_draws = surface.n_draws
    base_spend = {ch: round(float(base_plan[:, j, :].sum()), 2) for j, ch in enumerate(channels)}

    aligned_draws: dict[str, np.ndarray] = {}
    for ch in channels:
        arr = np.asarray(roi_draws[ch], dtype=float).ravel()
        if arr.size != n_draws:
            idx = np.linspace(0, arr.size - 1, n_draws, dtype=int)
            arr = arr[idx]
        aligned_draws[ch] = arr

    if test_channel is None:
        # Pick channel with largest spend-weighted ROI uncertainty
        test_channel = max(
            channels,
            key=lambda c: base_spend[c] * float(np.std(aligned_draws[c])),
        )
    if test_channel not in channels:
        raise ValueError(f"test_channel {test_channel!r} not in surface channels {channels}")

    def _spend_from_mults(mults: dict[str, float]) -> dict[str, float]:
        return {c: round(base_spend[c] * float(mults[c]), 2) for c in channels}

    # 1. Q1: lock `test_channel` at 1.0 while the geo holdout runs
    q1_opt = optimize_risk_adjusted_budget(
        surface,
        total_mult=total_mult,
        bounds=bounds,
        channel_bounds={test_channel: (1.0, 1.0)},
        risk_quantile=risk_quantile,
        step=step,
    )
    q1_sum = q1_opt["summary"]
    q1_branch = PlaybookBranch(
        branch="q1_pre_test",
        condition=f"Lock {test_channel} at 1.0x while running geo holdout",
        probability=1.0,
        branch_roi_median=round(float(np.median(aligned_draws[test_channel])), 4),
        multipliers=q1_opt["multipliers"],
        quarterly_spend=_spend_from_mults(q1_opt["multipliers"]),
        median_profit_gain=round(float(q1_sum["median_profit_gain"]), 2),
        p20_profit_gain=round(float(q1_sum["p20"]), 2),
        prob_gain=round(float(q1_sum["prob_gain"]), 4),
    )

    # 2. Q2+: partition `test_channel` posterior into 3 outcome branches (bottom 25%, middle 50%, top 25%)
    ch_draws = aligned_draws[test_channel]
    q25, q75 = np.quantile(ch_draws, [0.25, 0.75])
    branch_defs = [
        ("low_lift", f"{test_channel} geo-test ROI < ${q25:.2f} (bottom 25%)", np.where(ch_draws < q25)[0]),
        (
            "expected_lift",
            f"{test_channel} geo-test ROI ${q25:.2f} to ${q75:.2f} (middle 50%)",
            np.where((ch_draws >= q25) & (ch_draws <= q75))[0],
        ),
        ("high_lift", f"{test_channel} geo-test ROI > ${q75:.2f} (top 25%)", np.where(ch_draws > q75)[0]),
    ]

    q2_branches: list[PlaybookBranch] = []
    expected_q2_profit = 0.0
    for b_name, cond, idx in branch_defs:
        if idx.size < 5:
            idx = np.arange(n_draws)
        prob = float(idx.size) / float(n_draws)
        sub_surf = _FilteredResponseSurface(surface, idx)
        opt = optimize_risk_adjusted_budget(
            sub_surf,
            total_mult=total_mult,
            bounds=bounds,
            risk_quantile=risk_quantile,
            step=step,
        )
        s = opt["summary"]
        med_gain = float(s["median_profit_gain"])
        expected_q2_profit += prob * med_gain
        q2_branches.append(
            PlaybookBranch(
                branch=b_name,
                condition=cond,
                probability=round(prob, 4),
                branch_roi_median=round(float(np.median(ch_draws[idx])), 4),
                multipliers=opt["multipliers"],
                quarterly_spend=_spend_from_mults(opt["multipliers"]),
                median_profit_gain=round(med_gain, 2),
                p20_profit_gain=round(float(s["p20"]), 2),
                prob_gain=round(float(s["prob_gain"]), 4),
            )
        )

    low_b, mid_b, high_b = q2_branches[0], q2_branches[1], q2_branches[2]
    summary = (
        f"Q1 (lock {test_channel}, run geo test): median profit {q1_branch.median_profit_gain:+,.0f} "
        f"(p20 {q1_branch.p20_profit_gain:+,.0f}). "
        f"Q2 conditional on {test_channel} readout: "
        f"Low (<${q25:.2f}) -> set {test_channel} to {low_b.multipliers[test_channel]:.2f}x; "
        f"Mid (${q25:.2f}-${q75:.2f}) -> {mid_b.multipliers[test_channel]:.2f}x; "
        f"High (>${q75:.2f}) -> {high_b.multipliers[test_channel]:.2f}x "
        f"(probability-weighted Q2 profit gain {expected_q2_profit:+,.0f})."
    )

    return ContingencyPlaybookResult(
        test_channel=test_channel,
        total_mult=total_mult,
        risk_quantile=risk_quantile,
        baseline_quarterly_spend=base_spend,
        q1_locked_plan=q1_branch,
        q2_conditional_branches=q2_branches,
        expected_q2_profit_gain=round(expected_q2_profit, 2),
        summary=summary,
    )

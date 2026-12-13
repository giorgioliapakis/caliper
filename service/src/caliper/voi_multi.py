"""Multi-quarter sequential Value of Information (EVSI / VOI) experiment roadmap.

Computes the exact net expected dollar value of running a geo holdout on each
channel over a multi-quarter planning horizon (`horizon_quarters`, default 4):

1. Evaluates a structured menu of budget-reallocation plans on any `ResponseSurface`
   (including `StackedResponseSurface` from `run_multiverse` so both data noise
   and structural model disagreement drive VOI).
2. For each channel, simulates hypothetical geo-test readouts from the current
   posterior, updates posterior draw weights via exact importance weighting, and
   re-optimizes the quarterly budget plan under each hypothetical readout.
3. Discounts the per-quarter profit gain over `horizon_quarters`, subtracts the
   direct revenue-at-risk cost of the holdout, and outputs `net_voi_dollars` plus
   a clear `run_test` vs `skip_test` verdict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from caliper.engines.response import ResponseSurface, apply_multipliers


@dataclass(frozen=True)
class ChannelVoiItem:
    rank: int
    channel: str
    recommendation: Literal["run_test", "skip_test"]
    net_voi_dollars: float
    gross_voi_dollars: float
    holdout_cost_dollars: float
    roi_median: float
    roi_sd: float
    quarterly_spend: float
    summary: str


@dataclass(frozen=True)
class MultiQuarterVoiResult:
    horizon_quarters: int
    discount_factor: float
    test_weeks: int
    holdout_share: float
    n_candidate_plans: int
    items: list[ChannelVoiItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_quarters": self.horizon_quarters,
            "discount_factor": self.discount_factor,
            "test_weeks": self.test_weeks,
            "holdout_share": self.holdout_share,
            "n_candidate_plans": self.n_candidate_plans,
            "items": [asdict(i) for i in self.items],
        }


def _candidate_budget_plans(
    channels: list[str],
    base_spend: np.ndarray,
    *,
    shift_fracs: tuple[float, ...] = (-0.4, -0.2, 0.2, 0.4),
) -> list[dict[str, float]]:
    """Build a diverse, budget-preserving + total-scaling menu of quarterly plans."""
    plans: list[dict[str, float]] = [{c: 1.0 for c in channels}]
    # Single-channel scale / cut plans
    for ch in channels:
        for df in shift_fracs:
            p = {c: 1.0 for c in channels}
            p[ch] = max(0.0, 1.0 + df)
            plans.append(p)
    # Pairwise budget-preserving transfers between channels
    for i, ci in enumerate(channels):
        if base_spend[i] <= 0:
            continue
        for j, cj in enumerate(channels):
            if i == j or base_spend[j] <= 0:
                continue
            for step in (0.25, 0.50):
                delta = step * base_spend[i]
                p = {c: 1.0 for c in channels}
                p[ci] = max(0.0, 1.0 - step)
                p[cj] = min(2.0, 1.0 + delta / base_spend[j])
                plans.append(p)
    return plans


def compute_multi_quarter_voi(
    surface: ResponseSurface,
    roi_draws: dict[str, np.ndarray],
    *,
    horizon_quarters: int = 4,
    discount_factor: float = 0.92,
    test_weeks: int = 4,
    holdout_share: float = 0.20,
    relative_test_se: float = 0.15,
    n_sim: int = 250,
    seed: int = 42,
) -> MultiQuarterVoiResult:
    """Compute net expected dollar VOI for geo-testing each channel over `horizon_quarters`.

    `roi_draws` maps each channel name to a 1D array of `surface.n_draws` posterior
    ROI draws aligned with `surface.evaluate_plan(...)`.
    """
    channels = list(surface.channels)
    base_plan = surface.baseline_plan
    n_draws = surface.n_draws
    horizon_weeks = base_plan.shape[2]
    base_spend = np.array([float(base_plan[:, j, :].sum()) for j in range(len(channels))])

    # 1. Pre-evaluate candidate quarterly budget plans on the response surface -> (K, N) profit matrix
    plans = _candidate_budget_plans(channels, base_spend)
    rev_base = np.asarray(surface.evaluate_plan(base_plan), dtype=float)
    total_base_spend = float(base_spend.sum())

    profit_mat = np.empty((len(plans), n_draws), dtype=float)
    for k, mults in enumerate(plans):
        cand_plan = apply_multipliers(base_plan, channels, mults)
        d_spend = float(cand_plan.sum()) - total_base_spend
        profit_mat[k] = np.asarray(surface.evaluate_plan(cand_plan), dtype=float) - rev_base - d_spend

    # Baseline expected 1-quarter profit (best action without any new geo test)
    v_no_test = float(np.max(np.mean(profit_mat, axis=1)))
    multi_q_factor = sum(discount_factor**q for q in range(horizon_quarters))

    rng = np.random.default_rng(seed)
    raw_items: list[dict[str, Any]] = []

    for j, ch in enumerate(channels):
        draws_ch = np.asarray(roi_draws[ch], dtype=float).ravel()
        if draws_ch.size != n_draws:
            idx = np.linspace(0, draws_ch.size - 1, n_draws, dtype=int)
            draws_ch = draws_ch[idx]

        med_roi = float(np.median(draws_ch))
        sd_roi = float(np.std(draws_ch))
        test_se = max(0.05, abs(med_roi) * float(relative_test_se))

        # Simulate M hypothetical geo-test readouts and re-optimize via exact importance weights
        sim_indices = rng.integers(0, n_draws, size=n_sim)
        sim_obs = draws_ch[sim_indices] + rng.normal(0.0, test_se, size=n_sim)

        v_post = np.empty(n_sim, dtype=float)
        for m in range(n_sim):
            log_w = -0.5 * ((sim_obs[m] - draws_ch) / test_se) ** 2
            log_w -= float(np.max(log_w))
            w = np.exp(log_w)
            w_sum = float(np.sum(w))
            if w_sum <= 1e-15:
                v_post[m] = v_no_test
                continue
            w /= w_sum
            expected_by_plan = profit_mat @ w  # (K,)
            v_post[m] = float(np.max(expected_by_plan))

        gross_1q = max(0.0, float(np.mean(v_post)) - v_no_test)
        gross_horizon = gross_1q * multi_q_factor

        # Direct holdout cost: turning off `holdout_share` of geos for `test_weeks`
        weekly_spend = base_spend[j] / max(horizon_weeks, 1)
        holdout_spend = weekly_spend * test_weeks * holdout_share
        holdout_cost = holdout_spend * max(0.0, med_roi - 1.0)
        net_voi = gross_horizon - holdout_cost

        rec: Literal["run_test", "skip_test"] = "run_test" if net_voi > 0 else "skip_test"
        if rec == "run_test":
            summary = (
                f"Run a {test_weeks}-week holdout on {ch}: expected +{net_voi:,.0f} net profit "
                f"over {horizon_quarters} quarters (gross VOI {gross_horizon:,.0f} minus "
                f"{holdout_cost:,.0f} holdout cost)."
            )
        else:
            summary = (
                f"Skip testing {ch} for now: holdout cost ({holdout_cost:,.0f}) exceeds "
                f"{horizon_quarters}-quarter VOI ({gross_horizon:,.0f}); net VOI {net_voi:,.0f}."
            )

        raw_items.append(
            {
                "channel": ch,
                "recommendation": rec,
                "net_voi_dollars": round(net_voi, 2),
                "gross_voi_dollars": round(gross_horizon, 2),
                "holdout_cost_dollars": round(holdout_cost, 2),
                "roi_median": round(med_roi, 4),
                "roi_sd": round(sd_roi, 4),
                "quarterly_spend": round(float(base_spend[j]), 2),
                "summary": summary,
            }
        )

    raw_items.sort(key=lambda x: x["net_voi_dollars"], reverse=True)
    items = [ChannelVoiItem(rank=idx + 1, **r) for idx, r in enumerate(raw_items)]

    return MultiQuarterVoiResult(
        horizon_quarters=horizon_quarters,
        discount_factor=discount_factor,
        test_weeks=test_weeks,
        holdout_share=holdout_share,
        n_candidate_plans=len(plans),
        items=items,
    )

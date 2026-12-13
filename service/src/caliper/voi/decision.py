"""The budget decision VOI scores tests against (D352).

The decision: for the `horizon_weeks` after `start_week` (future weeks, counted from
the first week after the fitted history), choose each adjustable channel's spend as a
multiple of its plan from a grid, to maximise expected profit (revenue the model
credits to the channels, over the horizon and `tail_weeks` of carryover after it,
minus spend), with total paid spend over the horizon at most `cap`. Channels that
aren't adjustable stay at their plan. The grid has 0 (stop), then multiples
2^(i/4) from 1/4 up to `max_multiplier`, so steps are about 19% apart and 1 (the
plan) is always on it.

The cap is today's plan by default (reallocate, or cut, but don't grow), or a
monthly amount (e.g. scaling paid media to AUD 800k a month).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

#: Days per month, as the world generator counts them.
DAYS_PER_MONTH = 30.4375


@dataclass(frozen=True)
class Decision:
    horizon_weeks: int = 26
    tail_weeks: int = 8
    #: future week the plan starts (after the longest candidate test, by default)
    start_week: int | None = None
    #: most a channel may grow to in one plan (tuned on dev, D356; a scale-up cap
    #: extends the grid as far as the cap needs)
    max_multiplier: float = 1.5
    #: least a channel may be cut to (0: may stop). A planning cycle that moves each
    #: channel at most so far keeps the plan where the model has seen data.
    min_multiplier: float = 0.5
    #: total paid spend a month the plan may reach; None: today's plan
    cap_monthly: float | None = None
    #: or the cap as a multiple of today's plan (ignored when cap_monthly is set)
    cap_factor: float = 1.0
    #: channels the plan may change (None: all)
    adjustable: tuple[str, ...] | None = None
    #: dynamic-programming steps of the cap
    units: int = 500

    def grid(self) -> np.ndarray:
        top = max(1.0, float(self.max_multiplier))
        k = math.floor(4 * math.log2(top / 0.25) + 1e-9)
        g = [0.0] + [0.25 * 2 ** (i / 4) for i in range(k + 1)]
        if g[-1] < top - 1e-9:
            g.append(top)
        lo = max(0.0, min(1.0, float(self.min_multiplier)))
        if lo > 0:
            g = [x for x in g if x >= lo - 1e-9]
            if g[0] > lo + 1e-9:
                g.insert(0, lo)
        return np.array(g)


@dataclass
class Problem:
    """The decision on a model: its revenue table and the DP's inputs."""

    decision: Decision
    start: int  # axis index of the first decision week
    end: int
    grid: np.ndarray  # (K,)
    plan_spend: np.ndarray  # (M,) spend over the horizon at the plan
    cost: np.ndarray  # (M, K)
    allowed: list[bool]  # M x K, flattened
    status_quo: list[int]  # (M,)
    cap: float
    table: np.ndarray  # (N, M, K) revenue
    adjustable: list[str] = field(default_factory=list)
    #: (M,) each channel's ROI posterior log sd over its prior's (None: unknown). Near 1:
    #: the data hasn't told the model much beyond its starting assumption (D624)
    roi_width: np.ndarray | None = None

    def decide(self, weights: np.ndarray | None = None) -> tuple[list[int], float, np.ndarray]:
        from caliper.voi.model import _engine

        return _engine().voi_decide(
            self.table,
            self.cost,
            self.allowed,
            self.status_quo,
            self.cap,
            self.decision.units,
            None if weights is None else np.ascontiguousarray(weights, float),
        )

    def spend_of(self, choice: list[int]) -> np.ndarray:
        return np.array([self.cost[j, k] for j, k in enumerate(choice)])

    def multipliers_of(self, choice: list[int]) -> np.ndarray:
        return np.array([self.grid[k] for k in choice])


def build(model, decision: Decision, start_week: int) -> Problem:
    """The decision `decision` on `model` (a `ResponseModel`), starting in future week
    `start_week`."""
    start = model.future(start_week)
    end = start + decision.horizon_weeks
    if end > model.n_weeks:
        raise ValueError(f"the model's axis has {model.n_weeks} weeks; the decision needs {end}")
    chans = model.channels
    adjustable = list(chans if decision.adjustable is None else decision.adjustable)
    unknown = [c for c in adjustable if c not in chans]
    if unknown:
        raise ValueError(f"not channels of the model: {unknown}")
    plan_spend = model.spend[:, :, start:end].sum(axis=(0, 2))
    # a channel the plan doesn't run (an ended flight) has nothing to scale
    adjustable = [c for c in adjustable if plan_spend[chans.index(c)] > 0]
    cap_wanted = None
    if decision.cap_monthly is not None:
        cap_wanted = decision.cap_monthly * decision.horizon_weeks * 7 / DAYS_PER_MONTH
    grid = decision.grid()
    if cap_wanted is not None and plan_spend[[chans.index(c) for c in adjustable]].sum() > 0:
        # let adjustable channels reach the cap together
        fixed = sum(plan_spend[j] for j, c in enumerate(chans) if c not in adjustable)
        adj = sum(plan_spend[j] for j, c in enumerate(chans) if c in adjustable)
        need = (cap_wanted - fixed) / adj if adj > 0 else 1.0
        if need > grid[-1]:
            grid = replace(decision, max_multiplier=need * 1.05).grid()
    one = int(np.argmin(np.abs(grid - 1.0)))
    grid[one] = 1.0
    cap = cap_wanted if cap_wanted is not None else decision.cap_factor * float(plan_spend.sum())
    if not cap > 0:
        raise ValueError("the plan spends nothing over the decision horizon")
    table = np.asarray(
        model.curves.decision_table(start, end, decision.tail_weeks, list(map(float, grid)))
    )
    cost = plan_spend[:, None] * grid[None, :]
    allowed = []
    for c in chans:
        for g in grid:
            allowed.append(bool(g == 1.0) if c not in adjustable else True)
    least = sum(
        min(cost[j, k] for k in range(len(grid)) if allowed[j * len(grid) + k])
        for j in range(len(chans))
    )
    if least > cap * (1 + 1e-9):
        raise ValueError(
            f"the cap ({cap:,.0f} over the horizon) is below the least the plan can spend "
            f"({least:,.0f}: fixed channels at today's level, the rest at "
            f"{decision.min_multiplier:g}x)"
        )
    return Problem(
        decision=decision,
        start=start,
        end=end,
        grid=grid,
        plan_spend=plan_spend,
        cost=np.ascontiguousarray(cost),
        allowed=allowed,
        status_quo=[one] * len(chans),
        cap=float(cap),
        table=np.ascontiguousarray(table),
        adjustable=adjustable,
        roi_width=roi_width(model.draws),
    )


def roi_width(d) -> np.ndarray | None:
    """(M,) each channel's posterior log sd of the model's ROI parameter (`roi_m`, as
    fitted, before any widening) over its starting prior's: how much of the starting
    assumption the data has replaced (D624). Like is compared with like: the prior is
    on `roi_m`, so the posterior is `roi_m`'s (for an uncalibrated channel it equals the
    whole-window `roi`, which stands in when the draws lack `roi_m`). NaN where either
    side isn't known; None when the draws carry no prior at all."""
    prior = getattr(d, "roi_prior_sd", None)
    if prior is None:
        return None
    prior = np.asarray(prior, float)
    m = prior.shape[0]
    post = getattr(d, "roi_m", None)
    same = getattr(d, "roi_m_is_roi", None) or [False] * m
    out = np.full(m, np.nan)
    for j in range(m):
        if post is not None:
            x = np.asarray(post, float)[:, j]
        elif same[j]:
            x = np.asarray(d.roi, float)[:, j]
        else:
            continue
        if np.isfinite(prior[j]) and prior[j] > 0:
            out[j] = np.log(np.maximum(x, 1e-300)).std() / prior[j]
    return out

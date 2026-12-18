"""Engine-neutral counterfactual response surface for scenarios & budget optimization (D713).

Decouples budget scenarios, risk-adjusted optimization, and multiverse decision making
from Meridian's internal parameter names (`alpha_m`, `ec_m`, `beta_gm`). Any backend
(Caliper Rust core, a PSIS-LOO stacked multiverse, PyMC-Marketing, or Meridian) only
needs to implement `ResponseSurface.evaluate_plan(spend_plan) -> (N,)` revenue draws.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ResponseSurface(Protocol):
    """Engine-neutral interface from a future spend plan to posterior incremental revenue."""

    @property
    def channels(self) -> list[str]: ...

    @property
    def geos(self) -> list[str]: ...

    @property
    def n_draws(self) -> int: ...

    @property
    def baseline_plan(self) -> np.ndarray:
        """(G, M, F) weekly baseline spend over the planning horizon."""
        ...

    def evaluate_plan(self, spend_plan: np.ndarray) -> np.ndarray:
        """Return `(N,)` posterior draws of total incremental revenue for `spend_plan` `(G, M, F)`."""
        ...


def apply_multipliers(
    baseline_plan: np.ndarray,
    channels: list[str],
    multipliers: Mapping[str, float],
) -> np.ndarray:
    """Scale each channel in `baseline_plan` `(G, M, F)` by its multiplier (default 1.0)."""
    plan = baseline_plan.copy()
    for j, ch in enumerate(channels):
        m = float(multipliers.get(ch, 1.0))
        if m < 0:
            raise ValueError(f"channel {ch!r} multiplier must be >= 0, got {m}")
        if m != 1.0:
            plan[:, j, :] *= m
    return plan


def summarize_profit_gain(
    surface: ResponseSurface,
    multipliers: Mapping[str, float],
) -> dict[str, float]:
    """Posterior profit-gain summary for scaling channels relative to `surface.baseline_plan`."""
    base_plan = surface.baseline_plan
    cand_plan = apply_multipliers(base_plan, surface.channels, multipliers)
    rev_base = surface.evaluate_plan(base_plan)
    rev_cand = surface.evaluate_plan(cand_plan)
    delta_spend = float(cand_plan.sum() - base_plan.sum())
    delta_rev = rev_cand - rev_base
    profit = delta_rev - delta_spend
    qs = np.quantile(profit, [0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95])
    return {
        "delta_spend": delta_spend,
        "mean_delta_rev": float(np.mean(delta_rev)),
        "mean_profit_gain": float(np.mean(profit)),
        "median_profit_gain": float(qs[3]),
        "p05": float(qs[0]),
        "p10": float(qs[1]),
        "p20": float(qs[2]),
        "p80": float(qs[4]),
        "p90": float(qs[5]),
        "p95": float(qs[6]),
        "prob_gain": float(np.mean(profit > 0.0)),
    }


@dataclass
class CaliperResponseSurface:
    """`ResponseSurface` backed by a Caliper Rust core fit via `voi.model.ResponseModel`."""

    model: Any  # caliper.voi.model.ResponseModel
    horizon_weeks: int
    tail_weeks: int = 8

    @property
    def channels(self) -> list[str]:
        return list(self.model.channels)

    @property
    def geos(self) -> list[str]:
        return list(self.model.geos)

    @property
    def n_draws(self) -> int:
        return int(self.model.n_draws)

    @property
    def baseline_plan(self) -> np.ndarray:
        return np.asarray(self.model.plan[:, :, : self.horizon_weeks], dtype=float)

    def evaluate_plan(self, spend_plan: np.ndarray) -> np.ndarray:
        """Evaluate arbitrary `(G, M, F)` weekly spend through Rust `VoiCurves`."""
        d = self.model.draws
        f_weeks = spend_plan.shape[2]
        lead = min(d.window, d.n_weeks)
        hist_media = d.hist_media[:, :, d.n_weeks - lead :]
        # Pad tail with baseline spend after horizon so carryover tail is captured cleanly.
        tail = self.tail_weeks
        if tail > 0:
            tail_spend = np.repeat(spend_plan[:, :, -1:], tail, axis=2)
            full_spend = np.concatenate([spend_plan, tail_spend], axis=2)
        else:
            full_spend = spend_plan
        future_media = full_spend * d.media_per_spend[:, :, None]
        media = np.concatenate([hist_media, future_media], axis=2)
        x = media / d.scale[:, :, None]
        coef = d.beta * d.value[None, :, None]
        if self.model.factors is not None:
            coef = coef * self.model.factors[:, None, :]

        import _caliper_engine

        curves = _caliper_engine.VoiCurves(
            np.ascontiguousarray(coef),
            np.ascontiguousarray(d.ec),
            np.ascontiguousarray(d.alpha),
            np.ascontiguousarray(d.slope),
            np.ascontiguousarray(x),
            d.window,
        )
        total = np.zeros(self.n_draws, dtype=float)
        start = lead
        end = lead + f_weeks + tail
        for j in range(len(self.channels)):
            total += np.asarray(curves.channel_revenue(j, start, end), dtype=float)
        return total

    @classmethod
    def from_fit(
        cls,
        spec: Any,
        wk: Any,
        draws: dict[str, np.ndarray],
        *,
        horizon_weeks: int = 26,
        tail_weeks: int = 8,
        factors: np.ndarray | None = None,
    ) -> CaliperResponseSurface:
        from caliper.voi.model import ResponseModel, default_plan, draws_from_fit

        d = draws_from_fit(spec, wk, draws)
        plan = default_plan(d, horizon_weeks + tail_weeks)
        if factors is None and "cp_latest_mult" in draws:
            cm = np.asarray(draws["cp_latest_mult"], dtype=float)
            if cm.ndim == 3:
                cm = cm.reshape(-1, cm.shape[-1])
            if cm.shape == (d.beta.shape[0], len(d.channels)) and not np.allclose(cm, 1.0):
                factors = cm
        rm = ResponseModel.build(d, plan, factors=factors)
        return cls(model=rm, horizon_weeks=horizon_weeks, tail_weeks=tail_weeks)


@dataclass
class StackedResponseSurface:
    """`ResponseSurface` over a weighted mixture of member `ResponseSurface`s (e.g., PSIS-LOO multiverse).

    Evaluates every candidate spend plan through each active member surface and returns
    a deterministic, weight-proportional mixture of their posterior revenue draws, so
    both within-model and between-model structural uncertainty flow directly into
    scenarios and budget optimization.
    """

    members: dict[str, ResponseSurface]
    weights: dict[str, float]
    n_mixture_draws: int = 2000
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("StackedResponseSurface requires at least one member")
        first = next(iter(self.members.values()))
        for name, m in self.members.items():
            if m.channels != first.channels:
                raise ValueError(f"member {name!r} channels differ from baseline")
            if m.geos != first.geos:
                raise ValueError(f"member {name!r} geos differ from baseline")
        active = {k: max(0.0, float(self.weights.get(k, 0.0))) for k in self.members}
        tot = sum(active.values())
        if tot <= 0:
            n = len(self.members)
            self._norm_weights = {k: 1.0 / n for k in self.members}
        else:
            self._norm_weights = {k: v / tot for k, v in active.items() if v > 0}
        # Precompute deterministic draw allocation & indices per member so paired
        # counterfactual differences (rev_cand - rev_base) use common random numbers.
        rng = np.random.default_rng(self.seed)
        names = list(self._norm_weights.keys())
        probs = np.array([self._norm_weights[k] for k in names], dtype=float)
        counts = rng.multinomial(self.n_mixture_draws, probs)
        self._plan_indices: list[tuple[str, np.ndarray]] = []
        for name, count in zip(names, counts, strict=True):
            if count > 0:
                idx = rng.integers(0, self.members[name].n_draws, size=int(count))
                self._plan_indices.append((name, idx))

    @property
    def channels(self) -> list[str]:
        return next(iter(self.members.values())).channels

    @property
    def geos(self) -> list[str]:
        return next(iter(self.members.values())).geos

    @property
    def n_draws(self) -> int:
        return self.n_mixture_draws

    @property
    def baseline_plan(self) -> np.ndarray:
        return next(iter(self.members.values())).baseline_plan

    def evaluate_plan(self, spend_plan: np.ndarray) -> np.ndarray:
        chunks = []
        for name, idx in self._plan_indices:
            rev = self.members[name].evaluate_plan(spend_plan)
            chunks.append(rev[idx])
        return np.concatenate(chunks)

    @classmethod
    def from_multiverse(
        cls,
        mv: Any,
        wk: Any,
        *,
        horizon_weeks: int = 26,
        tail_weeks: int = 8,
        n_mixture_draws: int = 2000,
        seed: int = 0,
    ) -> StackedResponseSurface:
        members: dict[str, ResponseSurface] = {}
        for name, fit in mv.fits.items():
            if mv.weights.get(name, 0.0) <= 0:
                continue
            members[name] = CaliperResponseSurface.from_fit(
                mv.specs[name],
                wk,
                fit.draws,
                horizon_weeks=horizon_weeks,
                tail_weeks=tail_weeks,
            )
        if not members:
            first_name = next(iter(mv.fits.keys()))
            members[first_name] = CaliperResponseSurface.from_fit(
                mv.specs[first_name],
                wk,
                mv.fits[first_name].draws,
                horizon_weeks=horizon_weeks,
                tail_weeks=tail_weeks,
            )
        return cls(
            members=members,
            weights=mv.weights,
            n_mixture_draws=n_mixture_draws,
            seed=seed,
        )


@dataclass(frozen=True)
class GroupCap:
    """Group budget constraint (PYMC-PARITY proposal #3): sum of listed channels'
    spend over the horizon must stay within `[min_share, max_share]` of total spend."""

    name: str
    channels: tuple[str, ...]
    min_share: float = 0.0
    max_share: float = 1.0


def optimize_risk_adjusted_budget(
    surface: ResponseSurface,
    *,
    total_mult: float = 1.0,
    bounds: tuple[float, float] = (0.5, 1.5),
    channel_bounds: Mapping[str, tuple[float, float]] | None = None,
    group_caps: list[GroupCap] | None = None,
    risk_quantile: float = 0.20,
    step: float = 0.05,
    max_iters: int = 40,
) -> dict[str, Any]:
    """Coordinate-ascent optimizer over any `ResponseSurface` maximizing the
    `risk_quantile` (VaR-style bad-case) profit gain subject to total budget,
    per-channel bounds, and optional `GroupCap` constraints."""
    base_plan = surface.baseline_plan
    channels = surface.channels
    base_spend = np.array([float(base_plan[:, j, :].sum()) for j in range(len(channels))])
    total_base = float(base_spend.sum())
    if total_base <= 0:
        return {
            "multipliers": {c: 1.0 for c in channels},
            "summary": summarize_profit_gain(surface, {}),
        }

    target_total = total_base * float(total_mult)
    lo_hi = {
        c: (channel_bounds[c] if channel_bounds and c in channel_bounds else bounds)
        for c in channels
    }
    mults = {c: min(max(total_mult, lo_hi[c][0]), lo_hi[c][1]) for c in channels}

    def _feasible(m: dict[str, float]) -> bool:
        sp = np.array([base_spend[j] * m[c] for j, c in enumerate(channels)])
        tot = float(sp.sum())
        if tot > target_total * (1.0 + 1e-6):
            return False
        for gc in group_caps or []:
            grp = sum(sp[j] for j, c in enumerate(channels) if c in gc.channels)
            share = grp / max(tot, 1e-12)
            if share < gc.min_share - 1e-6 or share > gc.max_share + 1e-6:
                return False
        return True

    rev_base = surface.evaluate_plan(base_plan)

    def _score(m: dict[str, float]) -> float:
        cand = apply_multipliers(base_plan, channels, m)
        profit = (surface.evaluate_plan(cand) - rev_base) - float(cand.sum() - total_base)
        return float(np.quantile(profit, risk_quantile))

    best_m = dict(mults)
    best_score = _score(best_m) if _feasible(best_m) else -float("inf")
    if best_score < 0.0 and _feasible({c: 1.0 for c in channels}):
        best_m = {c: 1.0 for c in channels}
        best_score = 0.0

    # Pairwise budget-preserving transfers + single-channel moves within total_mult.
    for _ in range(max_iters):
        improved = False
        for i, ci in enumerate(channels):
            if base_spend[i] <= 0:
                continue
            for j, cj in enumerate(channels):
                if i == j or base_spend[j] <= 0:
                    continue
                delta = step * base_spend[i]
                cand = dict(best_m)
                cand[ci] = best_m[ci] - step
                cand[cj] = best_m[cj] + delta / base_spend[j]
                if cand[ci] < lo_hi[ci][0] - 1e-9 or cand[cj] > lo_hi[cj][1] + 1e-9:
                    continue
                if not _feasible(cand):
                    continue
                sc = _score(cand)
                if sc > best_score + 1e-6:
                    best_m = cand
                    best_score = sc
                    improved = True
        if not improved:
            break

    return {
        "multipliers": {c: round(float(v), 4) for c, v in best_m.items()},
        "objective_quantile": risk_quantile,
        "objective_value": round(float(best_score), 2),
        "summary": summarize_profit_gain(surface, best_m),
    }

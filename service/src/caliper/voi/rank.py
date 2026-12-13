"""Rank candidate tests by what they are worth to the budget decision (D350-D356).

`recommend(draws, panel, decision, ...)`:

1. lays out the response model on an axis long enough for the longest test and the
   decision after it (the plan starts once every candidate would have finished);
2. finds today's decision (the best plan on the posterior mean) and the value of
   perfect information;
3. for each candidate, places it on the brand's regions, predicts its readout under
   every draw and its noise from the brand's own history, and runs the preposterior
   analysis (`_caliper_engine.voi_rank`): the expected gain from re-planning after the
   readout (EVSI), the chance the plan changes, and in which direction;
4. charges each test its expected cost (revenue lost or earned during the test and its
   carryover, against spend saved or added) and ranks by value net of cost. A test the
   model expects to earn money is charged nothing, not credited: that profit is a
   reason to change the plan, not to test (D354).

A test is suggested only when its net value is positive; otherwise the answer is
that no test is worth running, with the best candidate's numbers to show why. The
ranking is advice, not an optimisation claim (D643): on simulated brands it has not
picked a better channel to test than chance (D636, D639, D641, D642); `advice_note` says so.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from caliper.voi import candidates as cands_mod
from caliper.voi import decision as dec_mod
from caliper.voi.candidates import Candidate, Panel
from caliper.voi.decision import Decision
from caliper.voi.loop import Loop
from caliper.voi.model import Draws, ResponseModel, default_plan, model_error_factors
from caliper.voi.widen import Widening, roi_spread
from caliper.voi.widen import factors as widen_factors

VERSION = "2"  # 2: advice-only wording and `advice_note` (D643)


@dataclass(frozen=True)
class Settings:
    #: preposterior worlds per candidate (common to all candidates)
    n_outer: int = 512
    seed: int = 0
    #: a plan "changes" when it moves at least this share of the planned spend...
    change_share: float = 0.10
    #: ...and is expected to gain at least this share of it
    gain_share: float = 0.001
    #: extra log-scale model error per channel, symmetric and mean-preserving (0: the
    #: posterior as fitted). Ignored when `widening` is given.
    model_error_tau: float | dict = 0.0
    #: the hook for calibrated intervals (D355): per-channel (tau_low, tau_high)
    widening: Widening | None = None
    #: below this many effective draws after a readout, the fallback update replaces
    #: reweighting (D352)
    min_ess: float = 200.0
    #: share of a tested channel's error the fallback passes to untested channels
    pool: float = 0.5
    #: weeks between the end of the longest test and the start of the plan
    gap_weeks: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Context:
    """Everything a ranking set up, for callers that go on to act (the evaluation)."""

    model: ResponseModel
    problem: dec_mod.Problem
    test_start_week: int
    decision_start_week: int
    plans: dict[str, cands_mod.Plan] = field(default_factory=dict)
    measurements: dict[str, dict] = field(default_factory=dict)


def first_test_week(draws: Draws, panel: Panel) -> int:
    """The first future week (on the fit's axis) that starts after the history."""
    return max(0, -(-panel.n_days // 7) - draws.n_weeks)


def setup(
    draws: Draws,
    panel: Panel,
    decision: Decision,
    candidates: list[Candidate] | None = None,
    settings: Settings | None = None,
    plan: np.ndarray | None = None,
    max_test_weeks: int = 8,
    candidate_options: dict | None = None,
) -> tuple[Context, list[Candidate]]:
    settings = settings or Settings()
    s0 = first_test_week(draws, panel)
    # the decision starts after the longest test reads out: the requested lengths
    # (generated candidates run at most the longest of them), else the default
    if candidates:
        longest = max(c.weeks for c in candidates)
    else:
        longest = max((candidate_options or {}).get("weeks") or (max_test_weeks,))
    user_plan = plan

    def build(longest: int):
        dstart = (
            decision.start_week
            if decision.start_week is not None
            else s0 + longest + settings.gap_weeks
        )
        n_future = dstart + decision.horizon_weeks + decision.tail_weeks
        pl = default_plan(draws, n_future) if user_plan is None else user_plan
        if pl.shape[2] < n_future:
            raise ValueError(f"the plan covers {pl.shape[2]} weeks; {n_future} are needed")
        pl = pl[:, :, :n_future]
        if settings.widening is not None:
            factors = widen_factors(
                draws.alpha.shape[0], draws.channels, settings.widening, settings.seed
            )
        else:
            factors = model_error_factors(draws, settings.model_error_tau, settings.seed)
        model = ResponseModel.build(draws, pl, factors)
        return dstart, model, dec_mod.build(model, decision, dstart)

    dstart, model, problem = build(longest)
    if candidates is None:
        candidates = cands_mod.default_candidates(
            model, panel, s0, scale_channels=tuple(problem.adjustable), **(candidate_options or {})
        )
        need = max((c.weeks for c in candidates), default=longest)
        if need > longest:  # defensive: a generated design longer than requested
            dstart, model, problem = build(need)
    if decision.start_week is not None:
        late = [c.key for c in candidates if s0 + c.weeks > decision.start_week]
        if late:
            raise ValueError(
                f"the decision starts in week {decision.start_week}, before {late[0]} reads out"
            )
    candidates = [
        c if c.start_week == s0 else Candidate(**{**c.__dict__, "start_week": s0})
        for c in candidates
    ]
    return Context(model, problem, s0, dstart), candidates


def measure(ctx: Context, panel: Panel, cand: Candidate, loop: Loop | None) -> dict:
    """Lay out `cand` and say what it would measure (or why it can't run)."""
    model = ctx.model
    plan = cands_mod.layout(model, panel, cand)
    ctx.plans[cand.key] = plan
    out: dict[str, Any] = {"candidate": cand, "plan": plan}
    if plan.problem:
        out["problem"] = plan.problem
        return out
    se, info = cands_mod.predicted_se(panel, plan, model.draws.revenue_per_kpi)
    out["noise"] = info
    if se is None:
        out["problem"] = info.get("why", "no noise estimate")
        return out
    sig, tot = cands_mod.signal(model, plan)
    days = 7 * (cand.block_weeks if cand.design == "flighting" else cand.weeks)
    carry = loop.quantiles(days) if loop is not None else [1.0]
    out.update(
        signal=sig,
        total=tot,
        se=float(se),
        carry=carry,
        cost=-tot + plan.spend_change,
    )
    ctx.measurements[cand.key] = out
    return out


def recommend(
    draws: Draws,
    panel: Panel,
    decision: Decision | None = None,
    candidates: list[Candidate] | None = None,
    loop: Loop | None = None,
    settings: Settings | None = None,
    plan: np.ndarray | None = None,
    candidate_options: dict | None = None,
    currency: str | None = None,
) -> tuple[dict, Context]:
    from caliper.voi import text
    from caliper.voi.model import _engine

    decision = decision or Decision()
    settings = settings or Settings()
    t0 = time.perf_counter()
    ctx, cands = setup(
        draws, panel, decision, candidates, settings, plan, candidate_options=candidate_options
    )
    t_setup = time.perf_counter() - t0
    pb = ctx.problem
    planned = float(pb.plan_spend.sum())
    measured, skipped = [], []
    t1 = time.perf_counter()
    for c in cands:
        m = measure(ctx, panel, c, loop)
        (skipped if "problem" in m else measured).append(m)
    t_measure = time.perf_counter() - t1
    t2 = time.perf_counter()
    res = _engine().voi_rank(
        pb.table,
        pb.cost,
        pb.allowed,
        pb.status_quo,
        pb.cap,
        [_meas(ctx, m, m["se"], settings.pool) for m in measured],
        units=pb.decision.units,
        n_outer=settings.n_outer,
        seed=settings.seed,
        change_threshold=settings.change_share * planned,
        gain_threshold=settings.gain_share * planned,
        min_ess=settings.min_ess,
    )
    t_rank = time.perf_counter() - t2
    d0 = list(res["decision"])
    chans = ctx.model.channels
    today = {
        "multipliers": {c: float(pb.grid[d0[j]]) for j, c in enumerate(chans)},
        "spend": {c: float(pb.cost[j, d0[j]]) for j, c in enumerate(chans)},
        "planned_spend": {c: float(pb.plan_spend[j]) for j, c in enumerate(chans)},
        "expected_profit": float(res["expected_profit"]),
        "evpi": float(res["evpi"]),
        "evpi_se": float(res["evpi_se"]),
    }
    rows = []
    for m, r in zip(measured, res["results"], strict=True):
        c: Candidate = m["candidate"]
        plan_ = m["plan"]
        cost = float(np.mean(m["cost"]))
        lost = float(-np.mean(m["total"]))
        rows.append(
            {
                "candidate": c.to_dict(),
                "evsi": float(r["evsi"]),
                "evsi_se": float(r["evsi_se"]),
                "evsi_posterior": float(r["evsi_posterior"]),
                "evsi_posterior_se": float(r["evsi_posterior_se"]),
                "p_change": float(r["p_change"]),
                "p_change_se": float(r["p_change_se"]),
                "cost": cost,
                "revenue_lost": lost,
                "spend_change": float(plan_.spend_change),
                # A test the model expects to make money (a heavy-up of a channel it
                # thinks pays, a go-dark of one it thinks doesn't) is a reason to change
                # the plan, not to test: that side profit isn't counted as the test's
                # value (D354). Its cost to the ranking is at least zero.
                "net_value": float(r["evsi"]) - max(cost, 0.0),
                "duration_weeks": c.weeks,
                "treated_regions": len(plan_.treated),
                "treated_share": float(plan_.treated_share),
                "readout_se": m["se"],
                "signal_sd": float(np.std(m["signal"])),
                "signal_mean": float(np.mean(m["signal"])),
                "noise": m["noise"],
                "carry_median": float(np.median(m["carry"])),
                "shift": {ch: float(v) for ch, v in zip(chans, r["mean_shift"], strict=True)},
                "p_up": {ch: float(v) for ch, v in zip(chans, r["p_up"], strict=True)},
                "p_down": {ch: float(v) for ch, v in zip(chans, r["p_down"], strict=True)},
                "ess_median": float(r["ess_median"]),
                "ess_p10": float(r["ess_p10"]),
                "p_linear": float(r["p_linear"]),
            }
        )
    rows.sort(key=lambda x: -x["net_value"])
    for i, row in enumerate(rows):
        row["rank"] = i + 1
        row["worth_it"] = row["net_value"] > 0
        row["decision_change"] = text.decision_change(row, today, currency)
        row["sentence"] = text.candidate_sentence(row, currency)
    best = rows[0] if rows else None
    recommended = best if best is not None and best["worth_it"] else None
    out = {
        "version": VERSION,
        "decision": {
            **asdict(decision),
            "start_week": ctx.decision_start_week,
            "test_start_week": ctx.test_start_week,
            "cap": pb.cap,
            "planned_spend": planned,
            "grid": [float(g) for g in pb.grid],
            "adjustable": pb.adjustable,
        },
        "today": today,
        "candidates": rows,
        "skipped": [{"candidate": m["candidate"].to_dict(), "why": m["problem"]} for m in skipped],
        "recommended": None if recommended is None else recommended["candidate"]["key"],
        "headline": text.headline(rows, today, planned, currency),
        "advice_note": text.ADVICE_NOTE,
        "settings": settings.to_dict(),
        "loop": loop.record() if loop is not None else None,
        "model_error_applied": ctx.model.factors is not None,
        "roi_spread": roi_spread(draws.roi, ctx.model.factors, draws.channels),
        "n_draws": ctx.model.n_draws,
        "timing": {
            "setup_s": t_setup,
            "measure_s": t_measure,
            "rank_s": t_rank,
            "total_s": time.perf_counter() - t0,
            "n_candidates": len(cands),
            "n_ranked": len(rows),
        },
    }
    return out, ctx


def _meas(ctx: Context, m: dict, se: float, pool: float) -> dict:
    chans = ctx.model.channels
    return {
        "signal": m["signal"],
        "se": float(se),
        "carry": m["carry"],
        "channels": [chans.index(c) for c in m["candidate"].channels],
        # a heavy-up only probes the curve above today's spend (D352)
        "above_only": m["candidate"].design == "heavy_up",
        "pool": float(pool),
    }


def act(
    ctx: Context, key: str, y: float, se: float, min_ess: float = 200.0, pool: float = 0.5
) -> dict:
    """The plan after candidate `key` reads out `y` with standard error `se` (the
    readout's own interval), by the same update the ranking assumed."""
    from caliper.voi.model import _engine

    m = ctx.measurements[key]
    pb = ctx.problem
    r = _engine().voi_update(
        pb.table,
        pb.cost,
        pb.allowed,
        pb.status_quo,
        pb.cap,
        _meas(ctx, m, se, pool),
        float(y),
        units=pb.decision.units,
        min_ess=min_ess,
    )
    r["multipliers"] = pb.multipliers_of(list(r["choice"]))
    return r


def finite_or_none(x: float) -> float | None:
    return x if x is not None and math.isfinite(x) else None

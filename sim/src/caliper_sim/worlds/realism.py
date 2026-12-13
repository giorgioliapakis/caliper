"""Emergent realism metrics for sampled worlds (D183, docs/research/world-realism.md).

The business-model ranges set generator inputs; these metrics read what the
generated world actually does (from its truth and tables) so a test can check it
lands inside the documented benchmark ranges:

- `roi`: realised long-run revenue ROI per channel (long-run truth when the world
  has a funnel, else the KPI truth), keyed by channel id, with its channel type;
- `digital_share_of_spend`, `offline_share_of_spend`, `supply_share_of_spend`;
- `media_spend_share_of_revenue`: paid media / revenue over the history;
- `signup_to_paid`, `lead_to_won`: realised stage ratios over the history;
- PLG: `activation_share` (activated / signups), `organic_share_of_signups` (signups
  not caused directly by paid media: baseline plus the growth loop) and
  `loop_multiplier` (paid media's long-run value over its direct value);
- `cac_payback_months`: paid-media CAC over monthly gross profit per customer;
- `incremental_cpi`: app-network spend per incremental install;
- `lift`: a 4-week geo holdout of the biggest geo channel, KPI lost / KPI kept in
  the held-out geos (the effect size an experiment would report).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from caliper.contracts import Intervention
from caliper_sim.worlds import World, simulate
from caliper_sim.worlds.business import BUSINESS_MODELS, CHANNEL_TYPES, WorldSample, _ltv

LIFT_TEST_DAYS = 28
LIFT_COOLDOWN_DAYS = 14


def _stage_total(world: World, stage: str) -> float:
    for s in world.truth.stages or []:
        if s.stage == stage:
            return s.kpi_total
    raise KeyError(stage)


def lift(s: WorldSample, world: World) -> float | None:
    """Relative KPI lift a 4-week holdout of the biggest geo-targetable demand
    channel would measure in the held-out half of the geos (common random numbers,
    so it is the true effect, not a noisy estimate). None for single-geo worlds."""
    cfg = s.config
    if len(cfg.geos) < 2:
        return None
    cand = [
        c
        for c in cfg.channels
        if c.has_geo and c.side == "demand" and c.launch_day < cfg.n_days // 2
    ]
    if not cand:
        return None
    ch = max(cand, key=lambda c: c.mean_daily_spend)
    rng = np.random.default_rng(s.seed)
    ids = [g.geo_id for g in cfg.geos]
    held = sorted(rng.choice(ids, size=len(ids) // 2, replace=False).tolist())
    start = max(0, cfg.n_days // 2 - LIFT_TEST_DAYS // 2)
    end = start + LIFT_TEST_DAYS
    iv = Intervention(
        channel_id=ch.channel_id, geo_ids=held, start_day=start, end_day=end, spend_multiplier=0.0
    )
    test = simulate(cfg, [iv])
    base = world.kpi.to_pandas()
    alt = test.kpi.to_pandas()
    days = sorted(base["date"].unique())[start : min(cfg.n_days, end + LIFT_COOLDOWN_DAYS)]
    m = base["geo_id"].isin(held) & base["date"].isin(days)
    kept = float(alt.loc[m.values, "true_value"].sum())
    lost = float(base.loc[m, "true_value"].sum()) - kept
    return lost / kept if kept > 0 else None


def metrics(s: WorldSample, world: World, *, with_lift: bool = True) -> dict[str, Any]:
    cfg, tr = s.config, world.truth
    bm = BUSINESS_MODELS[s.business_model]
    out: dict[str, Any] = {}
    roi_truth = tr.long_run.channels if tr.long_run else tr.channels
    out["roi"] = {
        c.channel_id: (s.channel_types[c.channel_id], c.roi)
        for c in roi_truth
        if c.channel_id in s.roi_targets and c.spend > 0
    }
    spend = {c.channel_id: c.spend for c in tr.channels}
    total = sum(spend.values())
    offline = sum(v for k, v in spend.items() if CHANNEL_TYPES[s.channel_types[k]].offline)
    out["digital_share_of_spend"] = 1 - offline / total
    out["offline_share_of_spend"] = offline / total
    supply = sum(spend[c.channel_id] for c in cfg.channels if c.side == "supply")
    out["supply_share_of_spend"] = supply / total
    revenue_stage = next((st for st in bm.stages if st in ("revenue", "sales")), None)
    if cfg.kpi_is_revenue:
        revenue = tr.kpi_total
    elif revenue_stage is not None:
        revenue = _stage_total(world, revenue_stage)
    else:
        revenue = float("nan")
    out["media_spend_share_of_revenue"] = total / revenue
    p = s.params
    if s.business_model == "saas":
        out["signup_to_paid"] = _stage_total(world, "paid") / _stage_total(world, "signups")
        lr = tr.long_run
        lr_roi = sum(c.contribution for c in lr.channels) / sum(c.spend for c in lr.channels)
        months = (
            _ltv(p["arpu_monthly"], p["early_churn"], p["monthly_churn"], lr.horizon_days)
            / p["arpu_monthly"]
        )
        out["cac_payback_months"] = months / (lr_roi * p["gross_margin"])
    if s.business_model == "plg":
        signups = _stage_total(world, "signups")
        out["signup_to_paid"] = _stage_total(world, "paid") / signups
        out["activation_share"] = _stage_total(world, "activated") / signups
        kpi = next(st for st in tr.stages if st.stage == "signups")
        lp = tr.long_run.growth_loop
        # organic: the baseline and the loop's share of paid media's signups
        direct_paid = sum(c.kpi_direct for c in lp.channels)
        out["organic_share_of_signups"] = 1 - direct_paid / kpi.kpi_total
        lr = tr.long_run
        out["loop_multiplier"] = sum(c.contribution for c in lr.channels) / sum(
            c.direct for c in lp.channels
        )
        lr_roi = sum(c.contribution for c in lr.channels) / sum(c.spend for c in lr.channels)
        months = (
            _ltv(p["arpu_monthly"], p["early_churn"], p["monthly_churn"], lr.horizon_days)
            / p["arpu_monthly"]
        )
        out["cac_payback_months"] = months / (lr_roi * p["gross_margin"])
    if s.business_model == "b2b":
        out["lead_to_won"] = _stage_total(world, "won") / _stage_total(world, "leads")
    if s.business_model == "mobile_app":
        inst = next(st for st in tr.stages if st.stage == "installs")
        net = [c for c in inst.channels if s.channel_types[c.channel_id] == "app_network"]
        out["incremental_cpi"] = sum(c.spend for c in net) / sum(c.contribution for c in net)
    if with_lift:
        out["lift"] = lift(s, world)
    return out

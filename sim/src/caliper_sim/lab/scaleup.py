"""The scale-up scenario: "if we raise paid media to X a month, what happens, and how
well does each way of measuring predict it?" (D236-D239, D242).

A brand in a growth-loop world (`plg` by default) runs its paid media at today's
level. It considers raising the always-on paid channels (`SCALED_TYPES`) so that
total paid spend reaches `target_monthly` (AUD 800k by default) in every week of
`HORIZON_DAYS`, keeping their mix (a weekly schedule, D242). The
truth is what the simulator says happens: the extra revenue (true KPI times revenue
per KPI) over the scale-up and the `TAIL_DAYS` after it, where the loop's later
signups arrive, against the world without the scale-up.

Each approach predicts that number, with a 90% interval, from what it saw:

- `mmm`: the MMM fitted on the history alone, its posterior pushed through the
  higher spend. Beyond the spend it has seen, the shape of its response curve
  comes from the prior, not the data.
- `mmm_go_dark`: the MMM updated by three short go-dark geo tests (the lab's
  `3x_big_clean_high` programme, read out and carried to the long run as `pooled_lr`
  is, D234/D235/D240/D241). The tests measure ROI at today's spend, not the curve above it.
- `mmm_scale_test`: the MMM updated by one scale test: every scaled channel at
  `SCALE_TEST_MULTIPLIER` times its spend in a treated subset of geos (about a
  third of volume) for `SCALE_TEST_DAYS`. The test measures the extra revenue of
  more spend directly, though in a few geos and at a lower multiple than the target.
- `staged_ramp`: the brand ramps nationally in two steps before deciding (paid
  spend P^(2/3) T^(1/3), then P^(1/3) T^(2/3), from planned P to target T, four weeks
  each, ending when the scale-up would start) and refits the MMM on everything it has seen by then.
- `mmm_refit` (a control for `staged_ramp`): the MMM refitted on the same longer
  data without the ramp, to separate "saw higher spend" from "saw more weeks".

An update by a test (the second and third approaches) reweights the MMM's draws by the
test's likelihood when enough effective draws remain, and otherwise takes the linear
Gaussian update of the prediction on the tested quantities (Bayes linear: exact when
they are jointly normal), as `score.pooled` does for ROI.

The same comparison runs at a few lower multiples (`FACTORS`) to show how errors grow
with the distance from the spend the model has seen.

`run_task(task)` runs one lab world unit (`grid.WorldTask`, dev or eval) and returns
a JSON-able record, which is what the atlas orchestrator calls. `run(...)` runs dev
worlds and summarises them (`summarise`); `caliper lab scenario scale-up` and
`bench/scenarios/plg-scale/run.py` call it. No Modal: a world takes a few minutes
locally (three fits at the lab's default sampler).
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

Z90 = 1.6448536269514722
#: The always-on paid channels a scale-up raises: the types whose budgets track the
#: business (`business.PLG_GROWING`). Brand search (capped by brand queries), the
#: city billboard, activation events and organic social stay as they are.
SCALED_TYPES = ("paid_social", "generic_search", "online_video", "affiliate", "display")
#: Not paid media, so not in "paid spend".
UNPAID_TYPES = ("organic_social",)
#: The question's target: total paid spend a month, in the world's currency.
TARGET_MONTHLY = 800_000.0
#: How long the higher spend runs, and how long after it the outcome is counted.
HORIZON_DAYS = 182
TAIL_DAYS = 364
#: Lower multiples of today's scaled spend, to show error against extrapolation.
FACTORS = (1.5, 2.0, 3.0)
#: The scale test: 2-3x for 4-8 weeks in a subset of geos.
SCALE_TEST_MULTIPLIER = 2.5
SCALE_TEST_DAYS = 42
SCALE_TEST_SHARE = 0.3
#: The staged ramp: two four-week steps just before the scale-up.
RAMP_STEP_DAYS = 28
#: Days of history that define "today's" spend.
TODAY_DAYS = 91
#: Ratios of predicted to true gain below this count as this in the log error.
RATIO_FLOOR = 0.05
#: Days per month (the generator's).
DAYS_PER_MONTH = 30.4375
#: The scale-up's achieved paid spend must be within this of the target, every week.
TARGET_TOLERANCE = 0.01
TARGET_ITERATIONS = 8  # fixed-point passes to put the paid total on target
#: Draws the predictor keeps (thinned evenly).
MAX_DRAWS = 1000
APPROACHES = ("mmm", "mmm_go_dark", "mmm_scale_test", "staged_ramp", "mmm_refit")


def channel_type(channel_id: str) -> str:
    """`paid_social_2` -> `paid_social`."""
    return re.sub(r"_\d+$", "", channel_id)


# --- the MMM as a predictor ---------------------------------------------------------


@dataclass
class Predictor:
    """The fitted MMM's draws, on the fit's own (weekly) time axis and scales, able to
    predict the extra revenue of any change in spend. Media are scaled with the fit's
    population and median (fixed), so a week of twice the spend is twice the scaled
    media, however far that is from anything in the fit's data."""

    channels: list[str]
    geos: list[str]
    alpha: np.ndarray  # (N, M)
    ec: np.ndarray  # (N, M)
    slope: np.ndarray  # (M,)
    beta: np.ndarray  # (N, G, M)
    roi: np.ndarray  # (N, M)
    incremental: np.ndarray  # (N, M), the fit's own
    window: int
    scale: np.ndarray  # (G, M): population x media median
    value: np.ndarray  # (G,): outcome scale x revenue per KPI
    n_weeks: int
    spend: np.ndarray  # (G, M, n_weeks): the spend the fit saw
    info: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, ds, s, seed: int, deadline_s: float | None = None) -> Predictor:
        """Fit the MMM and keep what prediction needs. With `deadline_s` the fit runs in
        a child process stopped at the deadline (`loop.TooSlowError`, D253, D263)."""
        from caliper.engines.caliper_rust import ENGINE
        from caliper.engines.checks import conform
        from caliper_sim.lab.loop import _spec, run_with_deadline

        spec = _spec(ds, s, seed)
        wk, _ = conform(spec, ds)
        ENGINE.validate(spec, wk)
        return cls(**run_with_deadline(_predictor_fields, (spec.model_dump_json(), wk), deadline_s))

    def response(self, spend: np.ndarray, weeks: slice, channels: list[str] | None = None):
        """(N,) revenue the `channels` (default all) produce in `weeks`, given weekly
        `spend` (G, M, T) on the fit's axis (T may run past the fit)."""
        idx = (
            range(len(self.channels))
            if channels is None
            else [self.channels.index(c) for c in channels]
        )
        tot = np.zeros(self.alpha.shape[0])
        for j in idx:
            x = spend[:, j, :] / self.scale[:, j : j + 1]  # (G, T)
            a = adstock(x, self.alpha[:, j], self.window)  # (N, G, T)
            h = hill(a[:, :, weeks], self.ec[:, j], self.slope[j])
            tot += np.einsum("ng,g->n", self.beta[:, :, j] * h.sum(axis=2), self.value)
        return tot

    def delta(self, base: np.ndarray, scen: np.ndarray, weeks: slice) -> np.ndarray:
        """(N,) extra revenue in `weeks` of spend `scen` over spend `base`."""
        changed = [
            c for j, c in enumerate(self.channels) if not np.array_equal(base[:, j], scen[:, j])
        ]
        if not changed:
            return np.zeros(self.alpha.shape[0])
        return self.response(scen, weeks, changed) - self.response(base, weeks, changed)


def _predictor_fields(spec_json: str, wk) -> dict[str, Any]:
    """`Predictor`'s fields from one core fit (picklable, so it can run in a child)."""
    import warnings

    from caliper.contracts import ModelSpec
    from caliper.engines.caliper_rust import ENGINE, _engine, arrays

    warnings.simplefilter("ignore")
    spec = ModelSpec.model_validate_json(spec_json)
    t0 = time.perf_counter()
    f = ENGINE.fit(spec, wk)
    inp = arrays(spec, wk)
    prep = _engine().prepare(json.dumps(f.extra["config"]["model"]), **inp)
    m = len(spec.channels)

    n_all = int(np.prod(np.shape(f.draws["roi"])[:2]))
    thin = max(1, -(-n_all // MAX_DRAWS))

    def flat(name):
        x = np.asarray(f.draws[name], float)
        return x.reshape(-1, *x.shape[2:])[::thin]

    alpha = np.stack([flat(f"alpha_m.{j + 1}") for j in range(m)], axis=1)
    ec = np.stack([flat(f"ec_m.{j + 1}") for j in range(m)], axis=1)
    rpk = np.asarray(prep["revenue_per_kpi"], float)
    if not np.allclose(rpk, rpk[:, :1]):
        raise ValueError("revenue per KPI varies over time; the predictor assumes not")
    d = f.diagnostics
    return {
        "channels": [c.name for c in spec.channels],
        "geos": list(wk.geos),
        "alpha": alpha,
        "ec": ec,
        "slope": np.asarray(prep["slope"], float),
        "beta": flat("beta_gm"),
        "roi": flat("roi"),
        "incremental": flat("incremental_outcome"),
        "window": int(prep["window"]),
        "scale": np.asarray(prep["population"], float)[:, None]
        * np.asarray(prep["media_median"], float)[None, :],
        "value": np.asarray(prep["outcome_scale"], float) * rpk[:, 0],
        "n_weeks": int(prep["n_times"]),
        "spend": np.transpose(np.asarray(inp["spend"], float), (0, 2, 1)).copy(),
        "info": {
            "seconds": time.perf_counter() - t0,
            "converged": bool(d.converged),
            "rhat_max": d.rhat_max,
            "draws": int(alpha.shape[0]),
            "weeks": int(prep["n_times"]),
        },
    }


def adstock(x: np.ndarray, alpha: np.ndarray, window: int) -> np.ndarray:
    """Meridian's normalised, windowed geometric adstock (`engine/core/src/adstock.rs`)
    of (G, T) media for each of N decays: (N, G, T)."""
    n, (g, t) = alpha.shape[0], x.shape
    pw = alpha[:, None] ** np.arange(window)[None, :]  # (N, W)
    z = pw.sum(axis=1)
    out = np.zeros((n, g, t))
    for i in range(window):
        out[:, :, i:] += pw[:, i, None, None] * x[None, :, : t - i]
    return out / z[:, None, None]


def hill(a: np.ndarray, ec: np.ndarray, slope: float) -> np.ndarray:
    e = ec[:, None, None]
    if slope == 1.0:
        return a / (a + e)
    return a**slope / (a**slope + e**slope)


def weekly(world, geos: list[str], channels: list[str], n_weeks: int) -> np.ndarray:
    """(G, M, n_weeks) spend in weeks from the world's first day (the fit's weeks)."""
    m = world.media.to_pandas()
    day = (pd.to_datetime(m["date"]) - pd.Timestamp(world.config.start_date)).dt.days
    m = m.assign(wk=day // 7)
    m = m[m["wk"] < n_weeks]
    p = m.pivot_table(
        index=["geo_id", "channel_id"], columns="wk", values="spend", aggfunc="sum", fill_value=0.0
    )
    p = p.reindex(columns=range(n_weeks), fill_value=0.0)
    full = pd.MultiIndex.from_product([geos, channels])
    p = p.reindex(full, fill_value=0.0)
    return p.to_numpy(float).reshape(len(geos), len(channels), n_weeks).copy()


# --- updating the MMM by a measurement ----------------------------------------------


def update(
    y: np.ndarray,
    x: np.ndarray,
    obs: np.ndarray,
    cov: np.ndarray,
    min_ess: float,
    logw: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """The MMM's predictions `y` (N, K) updated by measurements `obs` (k,), with error
    covariance `cov` (k, k; correlated when the tests share an estimate, D241), of
    quantities whose draws are `x` (N, k). Returns (mean, lo, hi) per prediction as a
    (3, K) array, and how. Importance reweighting when at least `min_ess` effective
    draws remain; otherwise the linear Gaussian update. `logw`, when given, is the
    draws' exact log likelihood for the reweighting (e.g. with a shared k integrated
    out, `longrun.marginal_logw`); `obs` and `cov` then serve the fallback."""
    y = np.atleast_2d(y.T).T if y.ndim == 1 else y
    if x.size == 0:
        return _summary(y, None), {"method": "none"}
    if logw is None:
        r = x - obs[None, :]
        logw = -0.5 * np.einsum("ni,ij,nj->n", r, np.linalg.inv(cov), r)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    ess = float(1.0 / np.sum(w**2))
    if ess >= min_ess:
        return _summary(y, w), {"method": "reweight", "ess": ess}
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    sxx = xc.T @ xc / (len(x) - 1) + cov
    syx = yc.T @ xc / (len(x) - 1)
    gain = syx @ np.linalg.inv(sxx)
    mean = my + gain @ (obs - mx)
    var = np.maximum(yc.var(axis=0, ddof=1) - np.einsum("kj,kj->k", gain, syx), 0.0)
    sd = np.sqrt(var)
    return np.stack([mean, mean - Z90 * sd, mean + Z90 * sd]), {"method": "gaussian", "ess": ess}


def _wq(v: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(np.interp(q, (c - w[o] / 2) / c[-1], v[o]))


def _summary(y: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    n = y.shape[0]
    w = np.full(n, 1.0 / n) if w is None else w
    return np.array(
        [
            [float(np.sum(w * y[:, k])), _wq(y[:, k], w, 0.05), _wq(y[:, k], w, 0.95)]
            for k in range(y.shape[1])
        ]
    ).T


# --- one world ------------------------------------------------------------------------


def _spend_by_day(world, channels: list[str], start: int, end: int) -> float:
    m = world.media.to_pandas()
    day = (pd.to_datetime(m["date"]) - pd.Timestamp(world.config.start_date)).dt.days
    sel = m["channel_id"].isin(channels) & (day >= start) & (day < end)
    return float(m.loc[sel, "spend"].sum())


def _true_value(world, start: int, end: int, geos: list[str] | None = None) -> float:
    k = world.kpi.to_pandas()
    day = (pd.to_datetime(k["date"]) - pd.Timestamp(world.config.start_date)).dt.days
    sel = (day >= start) & (day < end)
    if geos is not None:
        sel &= k["geo_id"].isin(geos)
    return float(k.loc[sel, "true_value"].sum())


def _ivs(channels, geos, start, end, mult, label):
    from caliper.contracts import Intervention

    return [
        Intervention(
            channel_id=c,
            geo_ids=geos,
            start_day=start,
            end_day=end,
            spend_multiplier=float(mult),
            label=label,
        )
        for c in channels
    ]


def _scheduled(spend: np.ndarray, j_idx, geo_idx, w0: int, mults: np.ndarray) -> np.ndarray:
    """Weekly spend (G, M, T) with channels `j_idx` in geos `geo_idx` times `mults[i]`
    in week `w0 + i`."""
    out = spend.copy()
    g = np.asarray(list(geo_idx), int)
    for j in j_idx:
        out[g[:, None], j, w0 + np.arange(len(mults))[None, :]] *= np.asarray(mults)[None, :]
    return out


def _schedule(channels, geos, start: int, mults: np.ndarray, label: str):
    """Interventions running `channels` at `mults[i]` times their planned spend in week
    i from day `start` (runs of equal multipliers merged)."""
    ivs, i = [], 0
    while i < len(mults):
        j = i
        while j + 1 < len(mults) and mults[j + 1] == mults[i]:
            j += 1
        ivs += _ivs(channels, geos, start + 7 * i, start + 7 * (j + 1), float(mults[i]), label)
        i = j + 1
    return ivs


def _weekly_national(world, channels: list[str], w0: int, w1: int) -> np.ndarray:
    """(w1 - w0,) national spend of `channels` in weeks w0..w1 (weeks from day 0)."""
    m = world.media.to_pandas()
    day = (pd.to_datetime(m["date"]) - pd.Timestamp(world.config.start_date)).dt.days
    m = m.assign(wk=day // 7)
    m = m[m["channel_id"].isin(channels) & (m["wk"] >= w0) & (m["wk"] < w1)]
    return m.groupby("wk")["spend"].sum().reindex(range(w0, w1), fill_value=0.0).to_numpy(float)


def _scale_test_design(runner, channels, start, end):
    """A heavy-up design on every scaled channel: meridian-geox's TBR design, relaxed,
    then a volume-matched random set (as the lab's go-dark tests)."""
    from caliper.contracts.geo import GeoCell, GeoDesignRequest
    from caliper.geo import design

    g = runner.s.geo
    pre = runner.base_frame[runner.base_frame["date"] < runner._date(start)]
    req = GeoDesignRequest(
        kpi="kpi",
        cells=[GeoCell(experiment_type="heavy_up", channel_ids=list(channels))],
        experiment_duration_days=end - start,
        n_candidates=g.n_candidates,
        design_output_count=1,
        min_r2=g.min_r2,
        alpha=g.alpha,
        max_conversions_percent=SCALE_TEST_SHARE,
        seed=(runner.seed + 104729) % (2**31),
    )
    for method, r in (
        ("tbr_design", req),
        (
            "tbr_design_relaxed",
            req.model_copy(update={"n_ranked_candidates": 500, "slope_tolerance": 0.5}),
        ),
    ):
        try:
            ds = design(pre, r)
            if ds.designs:
                return ds.designs[0], method
        except Exception:  # noqa: BLE001 - a failed design falls through
            pass
    d = runner._fallback_design(pre, req)
    if d is None:
        return None, None
    cell = d.cells[0].model_copy(update={"experiment_type": "heavy_up"})
    return d.model_copy(update={"cells": [cell]}), "fallback"


def _read_lift(world, d, start: int, end: int, runner) -> tuple[float, float, str] | None:
    """(lift, se, method) in KPI over the test window: TBR on the design window, else
    classic TBR or trimmed match on a recent pre-test (D234)."""
    from caliper.contracts.geo import GeoMethod, GeoReadoutRequest
    from caliper.geo import readout
    from caliper_sim.lab import experiments

    full = experiments.frame(world)
    recent = full[
        full["date"] >= runner._date(start - experiments.PRETEST_MULTIPLE * (end - start))
    ]
    found = {}
    for frame_, methods in (
        (full, [GeoMethod.TBR]),
        (recent, [GeoMethod.CLASSIC_TBR, GeoMethod.TRIMMED_MATCH]),
    ):
        try:
            ro = readout(
                frame_,
                GeoReadoutRequest(
                    design=d,
                    analysis_start=runner._date(start).date(),
                    analysis_end=runner._date(end - 1).date(),
                    methods=methods,
                    n_placebo_candidates=runner.s.geo.n_placebo_candidates,
                ),
            )
        except Exception:  # noqa: BLE001
            continue
        for m in ro.cells[0].methods:
            e = next((e for e in m.effects if e.metric == "lift"), None)
            if e is not None and math.isfinite(e.estimate) and e.ci_high > e.ci_low:
                found[m.method.value] = (e.estimate, (e.ci_high - e.ci_low) / (2 * Z90))
    for name in experiments.METHODS:
        if name in found:
            return (*found[name], name)
    return None


def run_world(
    business_model: str = "plg",
    profile: str = "typical",
    seed: int = 0,
    target_monthly: float = TARGET_MONTHLY,
    factors: tuple[float, ...] = FACTORS,
    s=None,
) -> dict[str, Any]:
    """The scenario on one dev world: truth and every approach's prediction."""
    from caliper_sim.lab.grid import WorldTask

    task = WorldTask("dev", business_model, profile, "sampled", seed=seed, index=seed)
    return run_task(task, s, target_monthly, factors)


def run_task(
    task,
    s=None,
    target_monthly: float = TARGET_MONTHLY,
    factors: tuple[float, ...] = FACTORS,
    deadline=None,
) -> dict[str, Any]:
    """The scenario on one lab world unit (`grid.WorldTask`, dev or eval), as the atlas
    orchestrator calls it: deterministic in the task, the settings and the target.

    `deadline`: a callable returning the seconds left in the world's time budget (None:
    no limit), read before each fit (D263). A fit past it is stopped; the approaches
    that needed it are `too_slow` in `approach_status` and what finished is kept."""
    from caliper_sim.lab import experiments, longrun
    from caliper_sim.lab.loop import TooSlowError, _history, _load

    def left():
        return None if deadline is None else deadline()

    from caliper_sim.lab.settings import Settings
    from caliper_sim.worlds import simulate

    t_start = time.perf_counter()
    s = s or Settings()
    business_model, profile, seed = task.business_model, task.profile, task.seed
    cfg = task.config()
    n_hist = cfg.n_days
    start = -(-(n_hist + experiments.future_days(s)) // 7) * 7  # a week boundary
    end = start + HORIZON_DAYS
    n_days = end + TAIL_DAYS
    full_cfg = cfg.model_copy(update={"n_days": n_days})
    geos = [g.geo_id for g in cfg.geos]
    chans = [c.channel_id for c in cfg.channels]
    scaled = [c for c in chans if channel_type(c) in SCALED_TYPES]
    paid = [c for c in chans if channel_type(c) not in UNPAID_TYPES]
    rec: dict[str, Any] = {
        "task": task.to_dict(),
        "settings_hash": s.settings_hash(),
        "world": {
            "business_model": business_model,
            "profile": profile,
            "seed": seed,
            "currency": getattr(cfg, "currency", None),
            "n_geos": len(geos),
            "history_days": n_hist,
            "channels": chans,
            "scaled": scaled,
        },
        "timeline": {"scale_up_start_day": start, "scale_up_end_day": end, "tail_days": TAIL_DAYS},
    }
    if len(geos) < 2 or not scaled:
        rec["skipped"] = "one geo" if len(geos) < 2 else "no scalable channel"
        return rec
    base = simulate(full_cfg)
    hist = _history(base, n_hist)
    ds, _, _ = _load(hist)
    rpk = float(ds.revenue_per_kpi)
    lm = longrun.loop_estimate(cfg, seed)

    # today's spend, and the weekly schedules that reach each level (D242)
    month = DAYS_PER_MONTH / TODAY_DAYS
    paid_now = month * _spend_by_day(base, paid, n_hist - TODAY_DAYS, n_hist)
    scaled_now = month * _spend_by_day(base, scaled, n_hist - TODAY_DAYS, n_hist)
    w0, w1 = start // 7, end // 7
    paid_w = _weekly_national(base, paid, w0, w1)
    scaled_w = _weekly_national(base, scaled, w0, w1)
    target_week = target_monthly * 7 / DAYS_PER_MONTH
    # Paid spend that isn't scaled (brand search) follows demand, so it rises with
    # the scale-up: re-solve the weekly multipliers against what the scaled world
    # really spends until the paid total is on target (a fixed point, D242).
    target_mult = (target_week - (paid_w - scaled_w)) / scaled_w
    target_world = None
    for _ in range(TARGET_ITERATIONS):
        if target_mult.min() < 0 or target_mult.mean() <= 1:
            break
        target_world = simulate(full_cfg, _schedule(scaled, geos, start, target_mult, "scale-up"))
        got = _weekly_national(target_world, paid, w0, w1)
        if np.max(np.abs(got / target_week - 1)) <= TARGET_TOLERANCE / 4:
            break
        other = got - _weekly_national(target_world, scaled, w0, w1)
        target_mult = (target_week - other) / scaled_w
        target_world = None
    rec["spend"] = {
        "paid_monthly_now": paid_now,
        "scaled_monthly_now": scaled_now,
        "target_monthly": target_monthly,
        "paid_monthly_planned": float(paid_w.mean()) * DAYS_PER_MONTH / 7,
        "target_multiplier_mean": float(target_mult.mean()),
        "target_multiplier_range": [float(target_mult.min()), float(target_mult.max())],
    }
    if target_mult.min() < 0 or target_mult.mean() <= 1:
        rec["skipped"] = "already spends the target"
        return rec
    levels: dict[str, np.ndarray] = {
        f"{f}x": np.full(w1 - w0, float(f)) for f in factors if 1 < f < target_mult.mean()
    }
    levels["target"] = target_mult
    labels = list(levels)

    def outcome(world_s, world_b):
        return rpk * (_true_value(world_s, start, n_days) - _true_value(world_b, start, n_days))

    # the truth: extra revenue of each level over the scale-up and its tail, and the
    # spend each level really reached
    truth = {}
    for lab, mults in levels.items():
        if lab == "target" and target_world is not None:
            w = target_world
        else:
            w = simulate(full_cfg, _schedule(scaled, geos, start, mults, "scale-up"))
        got = _weekly_national(w, paid, w0, w1)
        # every extra paid dollar, including brand search the scale-up induces, over
        # the whole run (the scale-up and its tail)
        extra_spend = _spend_by_day(w, paid, start, n_days) - _spend_by_day(
            base, paid, start, n_days
        )
        truth[lab] = {
            "extra_revenue": outcome(w, base),
            "extra_revenue_in_period": rpk
            * (_true_value(w, start, end) - _true_value(base, start, end)),
            "extra_spend": extra_spend,
            "extra_scaled_spend": float(_weekly_national(w, scaled, w0, w1).sum() - scaled_w.sum()),
            "iroas": outcome(w, base) / extra_spend,
            "achieved_paid_monthly": float(got.mean()) * DAYS_PER_MONTH / 7,
            "mean_multiplier": float(mults.mean()),
        }
        if lab == "target":
            err = float(np.max(np.abs(got / target_week - 1)))
            truth[lab]["achieved_weekly_max_rel_error"] = err
            if err > TARGET_TOLERANCE:
                raise RuntimeError(
                    f"the scale-up reached {got.min():,.0f}-{got.max():,.0f} a week, not "
                    f"{target_week:,.0f} (off by {err:.1%})"
                )
    rec["truth"] = truth

    n_weeks_all = n_days // 7
    preds: dict[str, Any] = {}
    info: dict[str, Any] = {}

    def predict(P: Predictor, world_seen):
        """Predictions for every level from fit `P`."""
        sp = weekly(world_seen, P.geos, P.channels, n_weeks_all)
        sp[:, :, : P.n_weeks] = P.spend  # the history exactly as the fit saw it
        jj = [P.channels.index(c) for c in scaled if c in P.channels]
        ys = np.stack(
            [
                P.delta(
                    sp, _scheduled(sp, jj, range(len(P.geos)), w0, levels[lab]), slice(w0, None)
                )
                for lab in labels
            ],
            axis=1,
        )
        return ys, sp, jj

    none = (np.zeros((0,)), np.zeros((0, 0)))
    status: dict[str, str] = {}
    slow: dict[str, str] = {}
    # (a) the MMM on the history
    try:
        P = Predictor.fit(ds, s, seed + 1, left())
    except TooSlowError as exc:
        # every approach starts from this fit: none can run
        for name in APPROACHES:
            status[name], slow[name] = "too_slow", exc.reason
        rec |= {"approaches": {}, "approach_status": status, "too_slow": slow}
        rec["seconds"] = time.perf_counter() - t_start
        return _clean(rec)
    info["mmm_fit"] = P.info
    rec["self_check"] = _self_check(P)
    ys, sp, jj = predict(P, base)
    preds["mmm"], info["mmm"] = update(ys, np.zeros((len(ys), 0)), *none, 0)
    # how far each level is from the spend seen: its mean week of national scaled
    # spend over the largest week in the data
    hist_week_max = float(sp[:, jj, : P.n_weeks].sum(axis=(0, 1)).max())
    rec["extrapolation"] = {
        lab: float((levels[lab] * scaled_w).mean()) / hist_week_max for lab in labels
    }

    # (b) the MMM + three short go-dark tests, carried to the long run as pooled_lr is
    runner = experiments.Runner(full_cfg, base, n_hist, s, rpk, seed)
    tests = []
    for t in experiments.programme_tests(runner.cands, 3, "big", "high"):
        r = runner.run(t, "clean")
        _, m = experiments.primary(r)
        if m is not None and t.channel in P.channels:
            tests.append((t.channel, m["iroas"], m["se"], r["days"]))
    if tests:
        tch, obs, cov = longrun.carry_tests(tests, lm)
        x = np.stack([P.roi[:, P.channels.index(c)] for c in tch], axis=1)
        lw = longrun.marginal_logw(x, tests, lm)
        preds["mmm_go_dark"], info["mmm_go_dark"] = update(
            ys, x, obs, cov, s.pooled_min_ess, logw=lw
        )
        info["mmm_go_dark"]["tests"] = [
            {"channel": c, "iroas": e, "se": v, "days": d, "carried": float(o)}
            for (c, e, v, d), o in zip(tests, obs, strict=True)
        ]

    # (c) the MMM + one scale test
    ts = -(-(n_hist + s.geo.end_margin_days) // 7) * 7
    te = ts + SCALE_TEST_DAYS
    d, dmethod = _scale_test_design(runner, scaled, ts, te)
    if d is not None:
        treated = list(d.cells[0].treatment_geos)
        wt = simulate(full_cfg, _ivs(scaled, treated, ts, te, SCALE_TEST_MULTIPLIER, "scale test"))
        lift = _read_lift(wt, d, ts, te, runner)
        true_lift = _true_value(wt, ts, te, treated) - _true_value(base, ts, te, treated)
        info["scale_test"] = {
            "design": dmethod,
            "treated_geos": len(treated),
            "true_lift": true_lift,
            "days": SCALE_TEST_DAYS,
            "multiplier": SCALE_TEST_MULTIPLIER,
        }
        if lift is not None:
            gi = [P.geos.index(g) for g in treated if g in P.geos]
            nt = (te - ts) // 7
            xt = P.delta(
                sp,
                _scheduled(sp, jj, gi, ts // 7, np.full(nt, SCALE_TEST_MULTIPLIER)),
                slice(ts // 7, te // 7),
            )[:, None]
            obs = np.array([rpk * lift[0]])
            cov = np.array([[(rpk * lift[1]) ** 2]])
            preds["mmm_scale_test"], u = update(ys, xt, obs, cov, s.pooled_min_ess)
            info["scale_test"] |= {
                "lift": lift[0],
                "lift_se": lift[1],
                "method": lift[2],
                "mmm_predicted_lift": float(xt.mean()) / rpk,
                **u,
            }

    # (d) a staged ramp, then a refit on everything seen; (e) the same refit, no ramp.
    # The ramp's two steps reach paid spend P^(2/3) T^(1/3), then P^(1/3) T^(2/3) a week,
    # P the planned paid spend that week and T the target's.
    r0 = start - 2 * RAMP_STEP_DAYS
    rw0, rw1 = r0 // 7, start // 7
    paid_r = _weekly_national(base, paid, rw0, rw1)
    scaled_r = _weekly_national(base, scaled, rw0, rw1)
    step = RAMP_STEP_DAYS // 7
    a = np.repeat([1 / 3, 2 / 3], step)
    ramp_level = paid_r ** (1 - a) * target_week**a
    ramp_mult = np.maximum((ramp_level - (paid_r - scaled_r)) / scaled_r, 0.0)
    ramp = _schedule(scaled, geos, r0, ramp_mult, "ramp")
    info["ramp"] = {
        "paid_monthly": [float(v) * DAYS_PER_MONTH / 7 for v in ramp_level[::step]],
        "multipliers": [float(v) for v in ramp_mult[::step]],
    }
    for name, ivs in (("staged_ramp", ramp), ("mmm_refit", [])):
        wr = simulate(full_cfg, ivs) if ivs else base
        try:
            dsr, _, _ = _load(_history(wr, start))
            Pr = Predictor.fit(dsr, s, seed + 2, left())
        except TooSlowError as exc:
            status[name], slow[name] = "too_slow", exc.reason
            info[name] = {"status": "too_slow", "reason": exc.reason}
            continue
        except Exception as exc:  # noqa: BLE001 - a refused refit is a result
            status[name] = "error"
            info[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            continue
        ysr, spr, jjr = predict(Pr, wr)
        preds[name], info[name] = update(ysr, np.zeros((len(ysr), 0)), *none, 0)
        info[name]["fit"] = Pr.info
        if ivs:
            # the truth after a ramp: the level against holding at the planned spend
            # after the same ramp (the ramp's own effect is in both)
            info[name]["truth"] = {
                lab: outcome(
                    simulate(full_cfg, ivs + _schedule(scaled, geos, start, levels[lab], "up")),
                    wr,
                )
                for lab in labels
            }
            seen_max = float(spr[:, jjr, : Pr.n_weeks].sum(axis=(0, 1)).max())
            info[name]["extrapolation"] = {
                lab: float((levels[lab] * scaled_w).mean()) / seen_max for lab in labels
            }

    # scores
    out = {}
    for name, p in preds.items():
        tr = info.get(name, {}).get("truth")
        rows = {}
        for k, lab in enumerate(labels):
            t = tr[lab] if tr else truth[lab]["extra_revenue"]
            mean, lo, hi = (float(v) for v in p[:, k])
            rows[lab] = {
                "predicted": mean,
                "lo": lo,
                "hi": hi,
                "true": t,
                "ratio": mean / t if t else None,
                "covered": bool(lo <= t <= hi),
                "predicted_iroas": mean / truth[lab]["extra_spend"],
                "achieved_paid_monthly": truth[lab]["achieved_paid_monthly"],
            }
        out[name] = rows
        status.setdefault(name, "ok")
    for name in APPROACHES:
        status.setdefault(name, "skipped")  # e.g. no scale-test design, no tests
    rec["approaches"] = out
    rec["approach_status"] = status
    rec["too_slow"] = slow
    rec["info"] = info
    rec["seconds"] = time.perf_counter() - t_start
    return _clean(rec)


def _self_check(P: Predictor) -> dict:
    """The predictor reproduces the fit's own incremental outcome (and so its ROI) on the
    history: the largest relative error, which should be rounding."""
    sp = P.spend
    err = 0.0
    for j, c in enumerate(P.channels):
        mine = P.response(sp, slice(0, P.n_weeks), [c])
        ref = P.incremental[:, j]
        err = max(err, float(np.max(np.abs(mine - ref) / np.maximum(np.abs(ref), 1e-12))))
    return {"incremental_outcome_rel_err": err}


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# --- many worlds ----------------------------------------------------------------------


def summarise(records: list[dict]) -> dict[str, Any]:
    """Per approach and multiple: the median ratio of predicted to true extra revenue,
    the mean absolute log error with its Monte Carlo SE over worlds (a ratio below
    `RATIO_FLOOR`, including a predicted loss, counts as the floor), the share of
    worlds predicted within 25%, the share predicted to lose money, and interval
    coverage."""
    ok = [r for r in records if "approaches" in r]
    out: dict[str, Any] = {"worlds": len(ok), "skipped": len(records) - len(ok)}
    if not ok:
        return out
    by: dict[str, Any] = {}
    for name in APPROACHES:
        rows = [r["approaches"][name] for r in ok if name in r["approaches"]]
        if not rows:
            continue
        cells = {}
        for label in ("target", *(f"{f}x" for f in FACTORS)):
            v = [rr.get(label) for rr in rows]
            v = [x for x in v if x is not None and x["ratio"] is not None]
            if not v:
                continue
            le = np.array([abs(math.log(max(x["ratio"], RATIO_FLOOR))) for x in v])
            cells[label] = {
                "n": len(v),
                "median_ratio": float(np.median([x["ratio"] for x in v])),
                "within_25pct": float(np.mean([abs(x["ratio"] - 1) <= 0.25 for x in v])),
                "predicted_no_gain": float(np.mean([x["ratio"] <= 0 for x in v])),
                "mean_abs_log_error": float(le.mean()),
                "mean_abs_log_error_se": float(le.std(ddof=1) / math.sqrt(len(le)))
                if len(le) > 1
                else None,
                "coverage": float(np.mean([x["covered"] for x in v])),
            }
        by[name] = cells
    out["by_approach"] = by

    def rng(v):
        return {"median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}

    out["levels"] = {}
    for label in ("target", *(f"{f}x" for f in FACTORS)):
        have = [r for r in ok if label in r["truth"]]
        if not have:
            continue
        out["levels"][label] = {
            "worlds": len(have),
            "achieved_paid_monthly": rng(
                [r["truth"][label]["achieved_paid_monthly"] for r in have]
            ),
            "mean_multiplier": rng([r["truth"][label]["mean_multiplier"] for r in have]),
            "vs_largest_week_seen": rng([r["extrapolation"][label] for r in have]),
            "true_iroas": rng([r["truth"][label]["iroas"] for r in have]),
            "breaks_even": sum(r["truth"][label]["iroas"] >= 1 for r in have),
        }
    out["paid_monthly_now"] = rng([r["spend"]["paid_monthly_now"] for r in ok])
    return out


def run(
    business_model: str = "plg",
    profile: str = "typical",
    seeds: list[int] | range = range(6),
    target_monthly: float = TARGET_MONTHLY,
    s=None,
    progress=None,
) -> dict[str, Any]:
    """The scenario over dev worlds `seeds`: every world's record and a summary. Pure
    and local (no Modal, no credentials); the atlas orchestrator can call it per cell."""
    recs = []
    for seed in seeds:
        r = run_world(business_model, profile, int(seed), target_monthly, s=s)
        recs.append(r)
        if progress:
            progress(r)
    return {
        "scenario": "scale-up",
        "question": f"If paid media rises to {target_monthly:,.0f} a month, what happens, "
        "and how well does each approach predict it?",
        "settings": {
            "horizon_days": HORIZON_DAYS,
            "tail_days": TAIL_DAYS,
            "scaled_types": list(SCALED_TYPES),
            "factors": list(FACTORS),
            "scale_test": {
                "multiplier": SCALE_TEST_MULTIPLIER,
                "days": SCALE_TEST_DAYS,
                "share": SCALE_TEST_SHARE,
            },
            "ramp_step_days": RAMP_STEP_DAYS,
        },
        "summary": summarise(recs),
        "worlds": recs,
    }

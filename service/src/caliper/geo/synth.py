"""GeoLift's synthetic control readout and market selection (M-R port 8, D430-D439).

The numbers come from the Rust port of GeoLift 2.7.5 and augsynth 0.2.0
(`caliper_geo::synth`); this module only shapes the readout the way the other geo
methods are shaped (go-dark effects negated, so a positive lift means the ads
worked; iROAS against the spend's ratio counterfactual, as the ratio readout does).
GeoLift's market selection is exposed as `market_selection`, on a long frame of
date, geo and KPI.
"""

from __future__ import annotations

import json
import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from caliper.contracts.geo import (
    GeoCumulativePoint,
    GeoEffect,
    GeoExperimentType,
    GeoMethod,
    GeoMethodReadout,
    GeoTestType,
)
from caliper.geo.data import GeoPanel


def _engine():
    import _caliper_engine  # built with `make engine`

    return _caliper_engine


def _finite(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _loads(s: str) -> Any:
    """JSON from the engine, with its non-finite floats ("nan", "inf", "-inf") as floats."""

    def fix(v: Any) -> Any:
        if isinstance(v, str) and v in ("nan", "inf", "-inf"):
            return float(v)
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        return v

    return fix(json.loads(s))


def geolift_config(
    *,
    model: str = "none",
    fixed_effects: bool = True,
    alpha: float = 0.1,
    stat_test: str = "total",
    permutation: str = "iid",
    ns: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """The engine's `GeoLiftConfig` for GeoLift's settings."""
    perm = {"type": "block"} if permutation == "block" else {"type": "iid", "ns": int(ns)}
    return {
        "ascm": {"progfunc": model, "fixed_effects": bool(fixed_effects)},
        "alpha": float(alpha),
        "stat_test": stat_test,
        "permutation": perm,
        "confidence_intervals": True,
        "seed": int(seed),
    }


def geolift(y: np.ndarray, treated: np.ndarray, t0: int, config: dict[str, Any]) -> dict[str, Any]:
    """GeoLift's readout on a `(period, geo)` panel: `treated` geos are treated from
    period `t0` (0-based) to the end."""
    out = _engine().geo_geolift(
        np.ascontiguousarray(y, dtype=float),
        np.asarray(treated, dtype=np.uint8),
        int(t0),
        json.dumps(config),
    )
    return _loads(out)


#: Fewest control geos the readout runs with (D438).
MIN_CONTROL_GEOS = 2


def _jackknife(
    y, tr, k: int, cfg: dict, alpha: float, one_sided: bool = False
) -> tuple[float | None, float | None]:
    """augsynth's jackknife+ interval of the average ATT. Its bounds are quantiles at
    alpha / 2 and 1 - alpha / 2 of the jackknife distribution; with `one_sided`, at
    alpha and 1 - alpha, so each is a bound at the test's level (any 0 < alpha < 1)."""
    j = _loads(
        _engine().geo_synth_jackknife(
            np.ascontiguousarray(y, dtype=float),
            np.asarray(tr, dtype=np.uint8),
            int(k),
            json.dumps(cfg["ascm"]),
            float(alpha),
            bool(one_sided),
        )
    )
    return _finite(j["average_lower"]), _finite(j["average_upper"])


def _interval(
    r: dict, y, tr, k: int, cfg: dict, alpha: float, one_sided: bool, p, side: str = "lower"
):
    """The interval of the average ATT to publish: GeoLift's, unless it can't be read
    as an interval. GeoLift's conformal interval is the lowest to the highest accepted
    point of its grid, so it can be a single point, miss the estimate, or (accepted
    points apart) contain zero with a p-value below alpha. Then, and for a one-sided
    test's jackknife+ (whose bounds are at alpha / 2), the interval is jackknife+ at
    the test's level (D439). A one-sided fallback is the single jackknife+ bound on
    `side` ("lower" or "upper" of the ATT) at level 1 - alpha. Returns (lower, upper,
    method, note)."""
    att = float(r["att_average"])
    lo, hi = _finite(r["ci_lower"]), _finite(r["ci_upper"])
    method = r.get("ci_method")
    problem = None
    if method == "conformal":
        if lo is None or hi is None or not lo < hi:
            problem = "was a single point"
        elif not lo <= att <= hi:
            problem = "didn't contain the estimate"
        elif not one_sided and p is not None and (p < alpha) != (lo > 0 or hi < 0):
            problem = "disagreed with its p-value"
    if problem is None and not (method == "jackknife+" and one_sided):
        return lo, hi, method, None
    none = "No interval: neither GeoLift's interval nor jackknife+ held."
    try:
        jl, jh = _jackknife(y, tr, k, cfg, alpha, one_sided)
    except ValueError:
        return None, None, None, none
    if one_sided:  # only the tested side's bound; the other may cross it for alpha > 0.5
        lower = side == "lower"
        bound = jl if lower else jh
        if bound is None or not (bound <= att if lower else att <= bound):
            return None, None, None, none
        jl, jh = (bound, None) if lower else (None, bound)
    elif jl is None or jh is None or not jl <= att <= jh:
        return None, None, None, none
    if problem is not None:
        note = (
            f"GeoLift's conformal interval {problem}, so the interval is jackknife+ "
            "(leave one pre-test date out at a time)."
        )
    else:
        note = "Interval from jackknife+ at the one-sided level (the conformal grid accepted no value)."
    return jl, jh, "jackknife+", note


def synthetic_control_method(
    pre: GeoPanel,
    test: GeoPanel,
    mask: np.ndarray,
    cell: int,
    experiment_type: GeoExperimentType,
    test_dates: list[date],
    alpha: float,
    test_type: GeoTestType,
    spend_col: str | None,
    *,
    model: str = "none",
    fixed_effects: bool = True,
    pretest_days: int | None = None,
    permutation: str = "iid",
) -> GeoMethodReadout:
    """GeoLift's readout of one cell: the control geos (other cells' treatment geos
    left out) are the donors. A one-sided test uses GeoLift's one-sided statistic in
    the direction the test expects (negative for go-dark) and reports only the bound
    on that side."""
    sign = -1.0 if experiment_type is GeoExperimentType.GO_DARK else 1.0
    treated, control = mask == cell, mask == 0
    keep = treated | control
    if int(control.sum()) < MIN_CONTROL_GEOS:
        return GeoMethodReadout(
            method=GeoMethod.SYNTHETIC_CONTROL,
            effects=[],
            notes=[
                f"The synthetic control readout needs at least {MIN_CONTROL_GEOS} control "
                f"geos; this cell has {int(control.sum())}. With one, the 'mix' is that geo "
                "alone and its intervals held the truth far less often than their level on "
                "dev worlds (D438)."
            ],
        )
    n_pre = len(pre.dates)
    k = n_pre if pretest_days is None else min(int(pretest_days), n_pre)
    y = np.vstack([pre.kpi[n_pre - k :, keep], test.kpi[:, keep]])
    tr = treated[keep]
    one_sided = test_type is not GeoTestType.TWO_SIDED
    stat = "total" if not one_sided else ("negative" if sign < 0 else "positive")
    cfg = geolift_config(
        model=model,
        fixed_effects=fixed_effects,
        alpha=alpha,
        stat_test=stat,
        permutation=permutation,
        seed=cell,
    )
    try:
        r = geolift(y, tr, k, cfg)
    except ValueError as exc:
        return GeoMethodReadout(
            method=GeoMethod.SYNTHETIC_CONTROL,
            effects=[],
            notes=[f"The synthetic control readout couldn't run: {exc}"],
        )
    n1 = int(tr.sum())
    tpost = len(test.dates)
    lift = sign * float(r["incremental"])
    p = _finite(r["p_value"])
    side = "lower" if sign > 0 else "upper"  # of the ATT, the bound a one-sided test keeps
    lo, hi, ci_method, ci_note = _interval(r, y, tr, k, cfg, alpha, one_sided, p, side)
    lo = None if lo is None else lo * tpost * n1
    hi = None if hi is None else hi * tpost * n1
    if sign < 0:
        lo, hi = (None if hi is None else -hi), (None if lo is None else -lo)
    if one_sided:
        hi = None  # only the bound on the expected side is a bound

    flipped: list[float | None] = []

    def other_tail() -> float | None:
        # The opposite one-sided test, from the same permutations: its tail includes
        # ties, so it isn't 1 - p (which would publish 0 on a zero-effect panel).
        if not flipped:
            opposite = {"positive": "negative", "negative": "positive"}[stat]
            o = geolift(y, tr, k, {**cfg, "stat_test": opposite, "confidence_intervals": False})
            flipped.append(_finite(o["p_value"]))
        return flipped[0]

    def effect(metric: str, f: float) -> GeoEffect:
        a = None if lo is None else lo * f
        b = None if hi is None else hi * f
        q = p
        if f < 0:
            a, b = b, a
            if one_sided and q is not None:
                q = other_tail()  # the one-sided test is of the other direction now
        return GeoEffect(
            metric=metric,
            estimate=lift * f,
            ci_low=a,
            ci_high=b,
            ci_level=1 - alpha,
            p_value=q,
        )

    effects = [effect("lift", 1.0)]
    observed = float(test.kpi[:, treated].sum())

    def pct(x: float | None) -> float | None:
        if x is None or not math.isfinite(x):
            return None
        den = observed - sign * x
        return x / den if den > 0 else None

    if pct(lift) is not None:
        effects.append(
            GeoEffect(
                metric="percent_lift",
                estimate=float(pct(lift)),
                ci_low=pct(lo),
                ci_high=pct(hi),
                ci_level=1 - alpha,
                p_value=p,
            )
        )
    fit = r["fit"]
    donors = np.flatnonzero(~tr)
    w = np.asarray(fit["weights"], dtype=float)
    top = np.argsort(-np.abs(w))[:3]
    geos = np.array(pre.geos)[keep]
    named = ", ".join(f"{geos[donors[i]]} {w[i]:.2f}" for i in top if abs(w[i]) > 1e-6)
    notes = [
        f"Synthetic control (GeoLift, model {model}, unit fixed effects "
        f"{'on' if fixed_effects else 'off'}): a weighted mix of {len(donors)} control geos "
        f"learnt on {k} pre-test dates is the counterfactual (largest weights: {named}).",
        f"Scaled L2 imbalance {float(fit['scaled_l2_imbalance']):.3f} (0 is a perfect "
        "pre-test match, 1 no better than equal weights).",
    ]
    if ci_note:
        notes.append(ci_note)
    elif ci_method == "jackknife+":
        notes.append("Interval from jackknife+ (the conformal grid accepted no value).")
    elif lo is not None or hi is not None:
        notes.append(
            f"Interval and p-value from conformal inference ({permutation} permutations of "
            "the days), as GeoLift publishes them."
        )
    if spend_col is not None:
        s = np.concatenate(
            [
                pre.spend[spend_col][:, treated].sum(axis=1),
                test.spend[spend_col][:, treated].sum(axis=1),
            ]
        )
        sc = np.concatenate(
            [
                pre.spend[spend_col][:, control].sum(axis=1),
                test.spend[spend_col][:, control].sum(axis=1),
            ]
        )
        s_cf = _engine().geo_ratio_counterfactual(list(s), list(sc), n_pre, k)
        delta = float(s[n_pre:].sum() - s_cf)
        if abs(delta) > 1e-12 * max(1.0, abs(s_cf)):
            effects.append(effect("iroas", sign / delta))
        else:
            notes.append("The spend didn't change against its counterfactual, so no iROAS.")
    att = np.asarray(r["att"], dtype=float)[k:]
    cum = [
        GeoCumulativePoint(date=dt, estimate=float(sign * n1 * c), ci_low=None, ci_high=None)
        for dt, c in zip(test_dates, np.cumsum(att), strict=True)
    ]
    assert len(cum) == tpost
    return GeoMethodReadout(
        method=GeoMethod.SYNTHETIC_CONTROL, effects=effects, cumulative_lift=cum, notes=notes
    )


def market_selection(
    frame: pd.DataFrame,
    *,
    kpi: str = "kpi",
    treatment_periods: list[int],
    effect_sizes: list[float],
    sizes: list[int] | None = None,
    include: list[str] = (),
    exclude: list[str] = (),
    lookback_window: int = 1,
    cpic: float = 1.0,
    budget: float | None = None,
    holdout: tuple[float, float] | None = None,
    alpha: float = 0.1,
    one_sided: bool = False,
    model: str = "none",
    fixed_effects: bool = True,
    permutation: str = "iid",
    ns: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """GeoLift's `GeoLiftMarketSelection` on a long frame (date, geo, `kpi`): candidate
    treatment groups of each size and duration, simulated over the last
    `lookback_window` windows at each effect size, ranked by power, detected lift and
    scaled L2 imbalance. Geo names are lower-cased, as GeoLift does. Returns the best
    markets and power curves as dicts, with geo names in place of indices."""
    f = frame.assign(geo=frame["geo"].astype(str).str.lower())  # GeoLift lower-cases
    if f[kpi].isna().any():
        missing = sorted(f.loc[f[kpi].isna(), "geo"].unique().tolist())
        raise ValueError(
            f"market selection needs a {kpi} value on every row; missing for {missing[:5]}"
        )
    p = f.pivot_table(index="date", columns="geo", values=kpi, aggfunc="sum").sort_index()
    if p.isna().any().any():
        missing = p.columns[p.isna().any()].tolist()
        raise ValueError(
            f"market selection needs every geo on every date; missing values for {missing[:5]}"
        )
    names = [str(c) for c in p.columns]
    ix = {g: i for i, g in enumerate(names)}

    def index(gs, what: str) -> list[int]:
        gs = [str(g).lower() for g in gs]
        if unknown := [g for g in gs if g not in ix]:
            raise ValueError(f"{what}: unknown geos {unknown}")
        return [ix[g] for g in gs]

    perm = {"type": "block"} if permutation == "block" else {"type": "iid", "ns": int(ns)}
    cfg = {
        "power": {
            "treatment_periods": [int(x) for x in treatment_periods],
            "effect_sizes": [float(x) for x in effect_sizes],
            "lookback_window": int(lookback_window),
            "cpic": float(cpic),
            "alpha": float(alpha),
            "one_sided": bool(one_sided),
            "ascm": {"progfunc": model, "fixed_effects": bool(fixed_effects)},
            "permutation": perm,
            "seed": int(seed),
        },
        "n": [int(x) for x in (sizes or [])],
        "include": index(include, "include"),
        "exclude": index(exclude, "exclude"),
        "holdout": None if holdout is None else [float(holdout[0]), float(holdout[1])],
        "budget": None if budget is None else float(budget),
        "run_stochastic_process": False,
        "correlations": True,
    }
    out = _loads(
        _engine().geo_market_selection(
            np.ascontiguousarray(p.to_numpy(float)), names, json.dumps(cfg)
        )
    )
    for row in [*out["best_markets"], *out["power_curves"]]:
        row["locations"] = [names[i] for i in row["locations"]]
    return out

"""The trust report's checks (D501-D502): pure functions of fits and data.

Each returns plain numbers per channel; `grade.py` turns them into a grade. Fits are
`FitOutput`s from `CaliperRustEngine.fit`; the extra fits the report needs (ensemble
members, backtest origins, the region left out) are made by `report.build` through a
fit function the caller passes, so the bench and the product run the same code.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from caliper.contracts import ModelSpec
from caliper.engines import FitOutput, MMMDataset

#: PSIS's k-hat above which an importance-sampled leave-out isn't reliable (S >= 2,200
#: draws: 0.7, Vehtari et al. 2024).
KHAT_BAD = 0.7
#: The line ROI claims turn on.
BREAK_EVEN = 1.0

FitFn = Callable[..., FitOutput]


def _engine():
    import _caliper_engine

    return _caliper_engine


def roi_draws(fit: FitOutput) -> np.ndarray:
    """(S, C) ROI draws, channels in the fit's spec order."""
    r = np.asarray(fit.draws["roi"], float)
    return r.reshape(-1, r.shape[-1])


def medians(fit: FitOutput, channels: list[str]) -> dict[str, float]:
    """Posterior median ROI per channel."""
    names = fit.extra.get("channels") or channels
    m = np.median(roi_draws(fit), axis=0)
    return {c: float(m[names.index(c)]) for c in channels if c in names}


def _log(x: float | None) -> float | None:
    return math.log(x) if x is not None and x > 0 and math.isfinite(x) else None


def log_shift(a: float | None, b: float | None) -> float | None:
    """|log a - log b|; None when either isn't positive (a non-positive ROI)."""
    la, lb = _log(a), _log(b)
    if la is None or lb is None:
        return None
    return abs(la - lb)


# --- the spec ensemble (robustness) -----------------------------------------------------------


def with_sampler(spec: ModelSpec, warmup: int, draws: int) -> ModelSpec:
    """The spec at a lighter sampler: the report's extra fits compare posterior medians,
    which need far fewer draws than the claim's interval (D502). Never heavier than the
    fit's own sampler."""
    s = spec.sampler.model_copy(
        update={
            "warmup": min(warmup, spec.sampler.warmup),
            "draws": min(draws, spec.sampler.draws),
        }
    )
    return spec.model_copy(update={"sampler": s})


def ensemble_members(spec: ModelSpec, n_weeks: int) -> list[tuple[str, ModelSpec, str]]:
    """The other reasonable specs the claim is refitted under (D502), each one change
    from the fitted spec: (name, spec, what changed, in words)."""
    out: list[tuple[str, ModelSpec, str]] = []
    lags = {c.adstock.max_lag for c in spec.channels}
    lag = max(lags) if lags else 8
    short = max(1, lag // 2)
    if short != lag:
        chans = [
            c.model_copy(
                update={
                    "adstock": c.adstock.model_copy(
                        update={"max_lag": min(short, c.adstock.max_lag)}
                    )
                }
            )
            for c in spec.channels
        ]
        out.append(
            (
                "short_carryover",
                spec.model_copy(update={"channels": chans}),
                f"carryover up to {short} weeks instead of {lag}",
            )
        )
    if spec.seasonality == "knots":
        if spec.knots is None:  # one knot per period: as flexible as it gets; try smoother
            k = max(1, n_weeks // 4)
            if k < n_weeks:
                out.append(
                    (
                        "smoother_baseline",
                        spec.model_copy(update={"knots": k}),
                        f"a baseline with {k} knots instead of one per week",
                    )
                )
        else:
            more = min(spec.knots * 2, n_weeks)
            if more != spec.knots:
                out.append(
                    (
                        "flexible_baseline",
                        spec.model_copy(update={"knots": more}),
                        f"a baseline with {more} knots instead of {spec.knots} (it can follow "
                        "demand more closely)",
                    )
                )
    other = None if spec.geo_scale == "kpi" else "kpi"
    out.append(
        (
            "other_region_scale",
            spec.model_copy(update={"geo_scale": other}),
            "regions scaled by population" if other is None else "regions scaled by their KPI",
        )
    )
    return out


def robustness(
    main: dict[str, float], members: dict[str, dict[str, float]], channels: list[str]
) -> dict[str, dict]:
    """Per channel: `spread`, the largest |log| move of the median ROI from the fitted
    spec's across the members; `sides_disagree`, whether any member puts the median on
    the other side of break-even."""
    out = {}
    for c in channels:
        shifts = [log_shift(m.get(c), main.get(c)) for m in members.values()]
        known = [s for s in shifts if s is not None]
        sides = {
            (v > BREAK_EVEN)
            for v in [main.get(c), *[m.get(c) for m in members.values()]]
            if v is not None
        }
        out[c] = {
            "spread": max(known) if known else None,
            "sides_disagree": len(sides) > 1,
            "medians": {"fitted": main.get(c), **{k: m.get(c) for k, m in members.items()}},
        }
    return out


def stacking(fits: dict[str, FitOutput], channels: list[str]) -> dict:
    """Stacking weights over the members (PSIS-LOO by cell, D140) and the stacked median
    ROI per channel. Reported, not graded (D502)."""
    from caliper.ensemble import _weighted_quantiles, loo

    try:
        res = {k: loo(f) for k, f in fits.items()}
        lpd = np.stack([res[k].elpd_i for k in fits], axis=1)
        w = np.asarray(_engine().stacking_weights(lpd)["weights"], float)
    except Exception as exc:  # noqa: BLE001 - reported, never fatal
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}
    weights = dict(zip(fits, map(float, w), strict=True))
    stacked = {}
    for c in channels:
        xs, ws = [], []
        for (_k, f), wk in zip(fits.items(), w, strict=True):
            names = f.extra.get("channels") or channels
            if c not in names or wk <= 0:
                continue
            d = roi_draws(f)[:, names.index(c)]
            xs.append(d)
            ws.append(np.full(len(d), wk / len(d)))
        if xs:
            stacked[c] = float(
                _weighted_quantiles(np.concatenate(xs), np.concatenate(ws), [0.5])[0]
            )
    return {
        "weights": weights,
        "stacked_median": stacked,
        "khat_bad": {
            k: int(r.khat_counts.get("bad", 0) + r.khat_counts.get("very_bad", 0))
            for k, r in res.items()
        },
    }


# --- backtests -----------------------------------------------------------------------------------


def expected_kpi(
    fit: FitOutput,
    spec: ModelSpec,
    data: MMMDataset,
    thin: int = 500,
    carry_from: int | None = None,
) -> np.ndarray:
    """Posterior mean of the expected KPI per (geo, period), from up to `thin` evenly
    spaced draws, in held-out periods too (the core's `expected_kpi`). With
    `carry_from`, periods from it on keep the last fitted period's baseline (D502: the
    knots past the data a fit saw are prior-only)."""
    import json

    from caliper.engines.caliper_rust import arrays, calibrated_config

    names = fit.extra["param_names"]
    x = np.stack([np.asarray(fit.draws[n], float).reshape(-1) for n in names], axis=1)
    if len(x) > thin:
        x = x[np.linspace(0, len(x) - 1, thin).round().astype(int)]
    # the model the fit ran (its config depends on the data's window: D626), else rebuilt
    model = (fit.extra.get("config") or {}).get("model") or calibrated_config(spec, data)
    cfg = json.dumps(model)
    mu = _engine().expected_kpi(
        cfg, np.ascontiguousarray(x), **arrays(spec, data), carry_from=carry_from
    )
    return np.asarray(mu, float).mean(axis=0)


def known_mask(data: MMMDataset) -> np.ndarray:
    k = np.isfinite(np.asarray(data.kpi, float))
    if data.kpi_observed is not None:
        k &= np.asarray(data.kpi_observed, bool)
    return k


def seasonal_baseline(y: np.ndarray, origin: int, horizon: int) -> np.ndarray | None:
    """The simple forecaster the model must beat (D502): with a year and a horizon of
    history, the same weeks a year earlier times the ratio of the last `horizon` weeks to
    the same weeks a year before them (seasonal naive, level adjusted); otherwise the mean
    of the last 8 weeks. `y` is the national weekly KPI. None with under 8 weeks."""
    if origin >= 52 + horizon:
        prev = y[origin - 52 - horizon : origin - 52]
        now = y[origin - horizon : origin]
        level = float(np.mean(now) / np.mean(prev)) if np.mean(prev) > 0 else 1.0
        return y[origin - 52 : origin - 52 + horizon] * level
    if origin >= 8:
        return np.full(horizon, float(np.mean(y[origin - 8 : origin])))
    return None


def origins_for(n_weeks: int, horizon: int, n_origins: int, min_train: int) -> list[int]:
    """Forecast origins: the last `n_origins` non-overlapping blocks of `horizon` weeks,
    each leaving at least `min_train` weeks to fit on."""
    out = [n_weeks - horizon * (i + 1) for i in range(n_origins)]
    return sorted(o for o in out if o >= min_train)


def scaled_knots(spec: ModelSpec, n_full: int, n_now: int) -> ModelSpec:
    """The spec on a shorter history: the same knot spacing (knots in proportion)."""
    if spec.knots is None or spec.seasonality != "knots":
        return spec
    k = max(1, round(spec.knots * n_now / max(n_full, 1)))
    return spec.model_copy(update={"knots": k})


def forecast_errors(
    fit: FitOutput,
    spec: ModelSpec,
    data: MMMDataset,
    origin: int,
    horizon: int,
    points: list | None = None,
) -> dict | None:
    """One origin's held-out weeks: the model's and the baseline's absolute errors on
    the national KPI. Only weeks whose KPI is known in every region count (a partly
    missing week's national sum covers other regions), and the baseline is unavailable
    (None) if any week it reads from has a gap: a missing KPI is unknown, not zero."""
    known = known_mask(data)
    full = known.all(axis=0)  # (T,) every region's KPI known
    y = np.where(known, np.asarray(data.kpi, float), 0.0).sum(axis=0)
    base = seasonal_baseline(y, origin, horizon)
    if base is None:
        return None
    reads = (
        list(range(origin - 52 - horizon, origin - 52 + horizon))
        + list(range(origin - horizon, origin))
        if origin >= 52 + horizon
        else list(range(origin - 8, origin))
    )
    if not full[reads].all():
        return {"origin": origin, "note": "the baseline's weeks have KPI gaps: no comparison"}
    held = np.arange(origin, origin + horizon)
    ok = held[full[held]]
    if not len(ok):
        return {"origin": origin, "note": "every held-out week has a KPI gap: no comparison"}
    mu = expected_kpi(fit, spec, data, carry_from=origin)
    pred = mu.sum(axis=0)
    if points is not None:  # the held-out weeks themselves, for `held_out_fit` (D665)
        points.append((pred[ok], y[ok], base[ok - origin]))
    return {
        "origin": origin,
        "mae_model": float(np.mean(np.abs(pred[ok] - y[ok]))),
        "mae_baseline": float(np.mean(np.abs(base[ok - origin] - y[ok]))),
        "mean_actual": float(np.mean(y[ok])),
        "n_weeks": len(ok),
    }


# --- fit metrics (D665) -----------------------------------------------------------------------

#: In-sample R-squared below this on the national weekly KPI raises W_FIT_IN_SAMPLE_POOR.
IN_SAMPLE_R2_MIN = 0.5


def fit_metrics(pred: np.ndarray, y: np.ndarray, scale: float | None = None) -> dict:
    """MAPE (weeks with a positive KPI), NRMSE (RMSE over `scale`, by default the range of
    `y`: Robyn's definition) and R-squared (1 - SSE / SST about `y`'s own mean; negative
    when the mean of these weeks would have done better) of `pred` against `y`."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    pos = y > 0
    err = pred - y
    rmse = float(np.sqrt(np.mean(err**2)))
    if scale is None:
        scale = float(np.max(y) - np.min(y)) if len(y) else 0.0
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "weeks": len(y),
        "mape": float(np.mean(np.abs(err[pos]) / y[pos])) if pos.any() else None,
        "nrmse": rmse / scale if scale > 0 else None,
        "r_squared": 1.0 - float(np.sum(err**2)) / sst if sst > 0 else None,
        "mean_actual": float(np.mean(y)) if len(y) else None,
    }


def national_weeks(data: MMMDataset, n_train: int) -> tuple[np.ndarray, np.ndarray]:
    """(indices of the first `n_train` weeks whose KPI is known in every region, the
    national weekly KPI): a partly missing week's national sum would cover fewer
    regions than the model's, and a missing KPI is unknown, never zero (D111)."""
    known = known_mask(data)
    full = known.all(axis=0)
    y = np.where(known, np.asarray(data.kpi, float), 0.0).sum(axis=0)
    idx = np.arange(min(n_train, len(full)))
    return idx[full[idx]], y


def in_sample_fit(
    fit: FitOutput, spec: ModelSpec, data: MMMDataset, regional: bool = False
) -> dict:
    """How closely the posterior mean KPI follows the weeks the model was fitted on
    (the spec's holdout left out), on the national weekly KPI. `regional` (trust report
    version 5, D687): add `regional`, how much the regions' misses move together
    (`regional_misses`)."""
    n_train = len(data.dates) - spec.holdout.last_n_periods
    idx, y = national_weeks(data, n_train)
    if not len(idx):
        return {"weeks": 0, "note": "no fitted week has its KPI known in every region"}
    mu_g = expected_kpi(fit, spec, data)
    mu = mu_g.sum(axis=0)
    out = fit_metrics(mu[idx], y[idx])
    out["kpi_range"] = float(np.max(y[idx]) - np.min(y[idx]))
    if regional:
        y_g = np.where(known_mask(data), np.asarray(data.kpi, float), np.nan)[:, :n_train]
        out["regional"] = regional_misses(y_g, mu_g[:, :n_train], list(data.dates[:n_train]))
    return out


def held_out_fit(points: list, scale: float | None) -> dict:
    """The backtests' held-out weeks pooled over origins: the model's and the seasonal
    baseline's MAPE, NRMSE (over the in-sample KPI range `scale`, so the two NRMSEs
    compare) and R-squared, and the ratio of their mean absolute errors."""
    if not points:
        return {"weeks": 0}
    pred = np.concatenate([p for p, _, _ in points])
    y = np.concatenate([a for _, a, _ in points])
    base = np.concatenate([b for _, _, b in points])
    # without the in-sample range (its fit failed) NRMSE isn't comparable: left out
    model = fit_metrics(pred, y, scale or float("inf"))
    baseline = fit_metrics(base, y, scale or float("inf"))
    if not scale:
        model["nrmse"] = baseline["nrmse"] = None
    mb = float(np.mean(np.abs(base - y)))
    return {
        **model,
        "origins": len(points),
        "baseline": {k: baseline[k] for k in ("mape", "nrmse", "r_squared")},
        "mae_ratio": float(np.mean(np.abs(pred - y))) / mb if mb > 0 else None,
    }


#: (D686) The regions' misses on the fitted weeks are "shared" when the national residual's
#: variance is at least this many times the sum of the regions' own residual variances: if
#: the regions missed independently it would be about 1; at 2, more of the national misses
#: come from weeks where the regions miss together than from their own noise. Something
#: national that moves the KPI (a promotion, a price change, an outage) is missing.
IN_SAMPLE_SHARED_MIN = 2.0


def regional_misses(y: np.ndarray, mu: np.ndarray, dates: list | None = None) -> dict:
    """How much the regions' misses move together on the fitted weeks (D686). `y` and `mu`
    are (G, T) actual and posterior mean KPI, `y` NaN where unknown; only weeks known in every
    region count. `shared` is var(sum of residuals) / sum of the regions' residual variances
    (about 1 when they miss independently, up to G when they miss together); `fires` when it
    is at least `IN_SAMPLE_SHARED_MIN`. `weeks_most_missed`: the three fitted weeks whose
    national residual is largest in size, the first to check for something not in the data."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    full = np.all(np.isfinite(y), axis=0) & np.all(np.isfinite(mu), axis=0)
    r = (y - mu)[:, full]
    G, T = r.shape
    if G < 2 or T < 8:
        return {"regions": G, "weeks": T, "shared": None, "fires": False}
    r = r - r.mean(axis=1, keepdims=True)
    own = float(np.sum(np.var(r, axis=1)))
    nat = r.sum(axis=0)
    shared = float(np.var(nat)) / own if own > 0 else None
    idx = np.flatnonzero(full)
    top = idx[np.argsort(-np.abs(nat))[:3]]
    return {
        "regions": G,
        "weeks": T,
        "shared": shared,
        "limit": IN_SAMPLE_SHARED_MIN,
        "fires": bool(shared is not None and shared >= IN_SAMPLE_SHARED_MIN),
        "weeks_most_missed": [
            (dates[int(t)].isoformat() if dates is not None else int(t)) for t in sorted(top)
        ],
    }


#: (D686) The held-out comparison is bootstrapped in moving blocks of this many weeks (the
#: errors of nearby weeks are related), within each origin ...
HELD_OUT_BLOCK_WEEKS = 4
HELD_OUT_BOOTSTRAP = 2000
#: ... and fires when even this low quantile of the ratio of mean absolute errors (model over
#: seasonal guess) is at least 1: clearly worse, not worse by the luck of a few weeks.
HELD_OUT_LOW_QUANTILE = 0.10


def held_out_comparison(points: list) -> dict:
    """The backtests' held-out weeks (`points`: per origin (model, actual, seasonal guess))
    compared (D686): the ratio of the model's mean absolute error to the guess's, pooled over
    origins, and its `HELD_OUT_LOW_QUANTILE` quantile over a moving-block bootstrap of the
    weeks within each origin (fixed seed: the same points give the same answer). `fires` when
    that low quantile is at least 1."""
    em = [np.abs(np.asarray(p, float) - np.asarray(a, float)) for p, a, _ in points]
    eb = [np.abs(np.asarray(b, float) - np.asarray(a, float)) for _, a, b in points]
    em = [e for e in em if len(e)]
    eb = [e for e in eb if len(e)]
    if not em or float(np.concatenate(eb).sum()) <= 0:
        return {"origins": len(em), "ratio": None, "ratio_low": None, "fires": False}
    ratio = float(np.concatenate(em).mean() / np.concatenate(eb).mean())
    rng = np.random.default_rng(0)
    b = HELD_OUT_BLOCK_WEEKS
    boots = np.empty(HELD_OUT_BOOTSTRAP)
    for i in range(HELD_OUT_BOOTSTRAP):
        sm = sb = 0.0
        for a, c in zip(em, eb, strict=True):
            n = len(a)
            starts = rng.integers(0, max(n - b + 1, 1), int(np.ceil(n / b)))
            ix = np.concatenate([np.arange(s, min(s + b, n)) for s in starts])[:n]
            sm += float(a[ix].sum())
            sb += float(c[ix].sum())
        boots[i] = sm / sb if sb > 0 else np.inf
    low = float(np.quantile(boots, HELD_OUT_LOW_QUANTILE))
    return {
        "origins": len(em),
        "weeks": int(sum(len(a) for a in em)),
        "ratio": ratio,
        "ratio_low": low,
        "low_quantile": HELD_OUT_LOW_QUANTILE,
        "fires": bool(low >= 1.0),
    }


def fit_warnings(in_sample: dict, held_out: dict) -> list[dict]:
    """The fit checks' warnings (D665): codes, plain messages, what to do."""
    out = []
    r2 = in_sample.get("r_squared")
    if r2 is not None and r2 < IN_SAMPLE_R2_MIN:
        out.append(
            {
                "code": "W_FIT_IN_SAMPLE_POOR",
                "message": f"The model explains {max(r2, 0):.0%} of the weekly KPI's ups and "
                f"downs on the weeks it was fitted on (R-squared {r2:.2f}, under "
                f"{IN_SAMPLE_R2_MIN:g}): something that moves the KPI is missing from the data.",
                "hint": "Look for promotions, price changes, outages or tracking breaks not in "
                "the controls (skill prepare-data), add them and refit.",
            }
        )
    ratio = held_out.get("mae_ratio")
    if ratio is not None and ratio >= 1:
        out.append(
            {
                "code": "W_FIT_HELD_OUT_WORSE_THAN_BASELINE",
                "message": f"Refitted without its last weeks, the model forecast them no better "
                f"than a simple seasonal guess (its error {ratio:.2f}x the guess's): it may "
                "follow this history closely without capturing what drives the KPI.",
                "hint": "Check the held-out weeks for a change the data doesn't explain (a "
                "launch, a level shift, a tracking change) and treat the estimates with care.",
            }
        )
    return out


#: (D687) The recalibrated lines (D686) adopted in trust report version 5: each replaced the
#: old one only if it passed its pre-registered holdout (D686's criteria, scored once). A line
#: not adopted keeps the old warning (D665-D667) in version 5 too; its new numbers are still
#: shown, as description. Frozen with version 5: a version 5 run's replay reads these, so a
#: change here is a new trust report version, never an edit.
ADOPTED = {
    "in_sample": True,  # W_FIT_IN_SAMPLE_MISSES in place of W_FIT_IN_SAMPLE_POOR
    "held_out": True,  # the bootstrap's low end, in place of the plain ratio at 1
    "refit_recent": True,  # W_REFIT_UNSTABLE also for a channel spent mostly in the dropped weeks
    "prior_validity": True,  # noted channels' estimates were further off (wording only)
}


def fit_warnings_v5(in_sample: dict, held_out: dict, adopted: dict | None = None) -> list[dict]:
    """The fit checks' warnings in trust report version 5 (D687): the recalibrated lines
    (D686) where `adopted`, the old ones (`fit_warnings`) where not."""
    adopted = ADOPTED if adopted is None else adopted
    old = {w["code"]: w for w in fit_warnings(in_sample, held_out)}
    out = []
    reg = in_sample.get("regional") or {}
    if not adopted.get("in_sample"):
        out += [old["W_FIT_IN_SAMPLE_POOR"]] if "W_FIT_IN_SAMPLE_POOR" in old else []
    elif reg.get("fires"):
        weeks = ", ".join(str(w) for w in reg.get("weeks_most_missed") or [])
        out.append(
            {
                "code": "W_FIT_IN_SAMPLE_MISSES",
                "message": f"On the weeks it was fitted on, the model's misses in the "
                f"{reg['regions']} regions tend to fall in the same weeks: the national "
                f"misses vary {reg['shared']:.1f}x as much as the regions' own misses add up "
                f"to (about 1 when regions miss independently; this warning is at "
                f"{reg['limit']:g}). Something national that moves the KPI is missing from "
                f"the data. The weeks missed most: {weeks}.",
                "hint": "Look in those weeks for promotions, price changes, outages or "
                "tracking breaks not in the controls (skill prepare-data), add them and refit.",
            }
        )
    cmp_ = held_out.get("comparison") or {}
    if not adopted.get("held_out"):
        k = "W_FIT_HELD_OUT_WORSE_THAN_BASELINE"
        out += [old[k]] if k in old else []
    elif cmp_.get("fires"):
        out.append(
            {
                "code": "W_FIT_HELD_OUT_WORSE_THAN_BASELINE",
                "message": "Refitted without its last weeks, the model forecast them clearly "
                f"worse than a simple seasonal guess: its error was {cmp_['ratio']:.2f}x the "
                f"guess's, and at least {cmp_['ratio_low']:.2f}x at the low end of an 80% "
                "range over those weeks. It may follow this history closely without "
                "capturing what drives the KPI.",
                "hint": "Check the held-out weeks for a change the data doesn't explain (a "
                "launch, a level shift, a tracking change) and treat the estimates with care.",
            }
        )
    return out


def prior_notes(ps: dict, adopted: dict | None = None) -> list[dict]:
    """Trust report version 5 (D687, the owner's call in D686): the prior check as a note on
    each channel it flags, `N_PRIOR_MOSTLY_ASSUMPTION`, not a warning. With
    `prior_validity` adopted (D686's holdout found noted channels' estimates further from
    the truth) the note says so; otherwise it says only what the check measured."""
    adopted = ADOPTED if adopted is None else adopted
    out = []
    for r in ps.get("channels") or []:
        if not r.get("sensitive"):
            continue
        why = []
        if "followed_prior" in (r.get("reasons") or []):
            why.append(
                f"under a more sceptical starting assumption its median return moved "
                f"{abs(r['pull']):.0%} as far as the assumption did"
            )
        if "little_learned" in (r.get("reasons") or []):
            why.append(
                f"its range is still {math.sqrt(r['variance_ratio']):.0%} as wide as the "
                "assumption's"
            )
        msg = (
            f"{r['channel']}: the estimate is mostly the model's starting assumption, not the "
            f"data: {' and '.join(why)}."
        )
        if adopted.get("prior_validity"):
            msg += (
                " On simulated brands, estimates marked like this were further from the "
                "truth than the rest."
            )
        out.append(
            {
                "code": "N_PRIOR_MOSTLY_ASSUMPTION",
                "channel": r["channel"],
                "message": msg,
                "hint": "A geo test on this channel replaces the assumption with evidence.",
            }
        )
    return out


# --- refit stability (D666) -------------------------------------------------------------------

#: Weeks dropped from the end of the history for the stability refit.
REFIT_DROP_WEEKS = 8
#: A channel is unstable when its median ROI moves by more than this many of the full fit's
#: posterior standard deviations of log ROI ...
REFIT_SD_MAX = 1.0
#: ... and by at least this factor (so Monte Carlo noise on a very tight channel isn't one).
REFIT_FACTOR_MIN = 1.25


def log_sds(fit: FitOutput, channels: list[str]) -> dict[str, float | None]:
    """Per channel, the posterior standard deviation of log ROI (None when a draw isn't
    positive, so log ROI isn't defined)."""
    names = fit.extra.get("channels") or channels
    r = roi_draws(fit)
    out: dict[str, float | None] = {}
    for c in channels:
        if c not in names:
            out[c] = None
            continue
        x = r[:, names.index(c)]
        out[c] = float(np.std(np.log(x))) if np.all(x > 0) and np.all(np.isfinite(x)) else None
    return out


def refit_spec(spec: ModelSpec, short: MMMDataset) -> tuple[ModelSpec, dict[str, str]]:
    """The spec for the stability refit on the shorter history `short`, and per channel
    what had to change (D666): a channel with no spend there is left out (`no_spend`: its
    estimate rests on the dropped weeks alone), and a calibration with no fitted period in
    it (a geo test inside the dropped weeks) is left off (`calibration_dropped`)."""
    from datetime import timedelta

    from caliper.calibration import _period_len

    dates = list(short.dates)
    width = _period_len(dates) if len(dates) > 1 else 7
    notes: dict[str, str] = {}
    keep = []
    for c in spec.channels:
        if c.name in short.channels:
            x = np.asarray(short.spend[:, :, short.channels.index(c.name)], float)
            if np.isfinite(x).all() and x.sum() <= 0:
                notes[c.name] = "no_spend"
                continue
        if c.calibration is not None:
            periods = c.calibration.periods
            covered = any(
                2 * sum(any(p.start <= d + timedelta(days=k) <= p.end for p in periods)
                        for k in range(width)) >= width
                for d in dates
            )  # fmt: skip
            if not covered:
                notes[c.name] = "calibration_dropped"
                c = c.model_copy(update={"calibration": None})
        keep.append(c)
    return spec.model_copy(update={"channels": keep}), notes


def refit_stability(
    full_med: dict[str, float],
    full_sd: dict[str, float | None],
    short_med: dict[str, float],
    dropped: int,
    notes: dict[str, str] | None = None,
    refit_rhat: float | None = None,
) -> dict:
    """How far each channel's median ROI moves when the model is refitted without its last
    `dropped` weeks: the factor, the move in the full fit's posterior SDs of log ROI, and
    whether it is flagged (more than `REFIT_SD_MAX` SDs and at least `REFIT_FACTOR_MIN`x).
    Dropping weeks removes data, so the posterior should move by a fraction of its own
    width (a typical move of about 0.8 sqrt(dropped / remaining) SDs when the weeks are like
    the rest). A channel with no spend before the dropped weeks (`notes`, `refit_spec`) is
    flagged without a refit of its own: its whole estimate rests on them."""
    from caliper.diagnostics import DEFAULT_THRESHOLDS

    notes = notes or {}
    rows = []
    for c, a in full_med.items():
        if notes.get(c) == "no_spend":
            rows.append(
                {
                    "channel": c,
                    "median_full": a,
                    "median_short": None,
                    "factor": None,
                    "shift_sds": None,
                    "crosses_break_even": None,
                    "unstable": True,
                    "note": "no_spend",
                }
            )
            continue
        b = short_med.get(c)
        sh = log_shift(b, a)
        sd = full_sd.get(c)
        sds = sh / sd if sh is not None and sd else None
        rows.append(
            {
                "channel": c,
                "median_full": a,
                "median_short": b,
                "factor": math.exp(sh) if sh is not None else None,
                "shift_sds": sds,
                "crosses_break_even": None
                if b is None
                else bool((a >= BREAK_EVEN) != (b >= BREAK_EVEN)),
                "unstable": bool(
                    sds is not None
                    and sds > REFIT_SD_MAX
                    and sh is not None
                    and sh >= math.log(REFIT_FACTOR_MIN)
                ),
                "note": notes.get(c),
            }
        )
    lim = DEFAULT_THRESHOLDS.rhat_max
    return {
        "dropped_weeks": dropped,
        "status": "ok",
        "channels": rows,
        "limits": {"shift_sds_max": REFIT_SD_MAX, "factor_min": REFIT_FACTOR_MIN},
        "rhat_max": refit_rhat,
        "refit_settled": None if refit_rhat is None else bool(refit_rhat <= lim),
        "rhat_limit": lim,
    }


#: (D686) A channel with at least this share of its spend in the dropped weeks is flagged
#: by the refit check without regard to how far it moved: most of its evidence is in those
#: weeks, so a refit without them mostly returns the prior, and its stability says nothing.
REFIT_RECENT_SHARE_MIN = 0.5


def recent_spend_share(data: MMMDataset, dropped: int) -> dict[str, float | None]:
    """Per channel, the share of its spend that falls in the last `dropped` periods (None
    for a channel with no spend at all)."""
    x = np.nan_to_num(np.asarray(data.spend, float), nan=0.0)
    out: dict[str, float | None] = {}
    for i, c in enumerate(data.channels):
        tot = float(x[:, :, i].sum())
        out[c] = float(x[:, -dropped:, i].sum()) / tot if tot > 0 and dropped > 0 else None
    return out


def recent_spend(data: MMMDataset, dropped: int, channels: list[str],
                 adopted: dict | None = None) -> dict:  # fmt: skip
    """Trust report version 5 (D687): each fitted channel's share of spend in the refit's
    dropped weeks, and the channels at or over `REFIT_RECENT_SHARE_MIN` (flagged only when
    the line is adopted; the shares are shown either way)."""
    adopted = ADOPTED if adopted is None else adopted
    sh = recent_spend_share(data, dropped)
    shares = {c: sh.get(c) for c in channels}
    flagged = [c for c, x in shares.items() if x is not None and x >= REFIT_RECENT_SHARE_MIN]
    return {
        "share_min": REFIT_RECENT_SHARE_MIN,
        "shares": shares,
        "adopted": bool(adopted.get("refit_recent")),
        "flagged": flagged if adopted.get("refit_recent") else [],
    }


def refit_warnings(rs: dict) -> list[dict]:
    """W_REFIT_UNSTABLE for the channels `refit_stability` flagged (D666)."""
    k = rs.get("dropped_weeks")
    rows = rs.get("channels") or []
    moved = [r for r in rows if r.get("unstable") and r.get("note") != "no_spend"]
    late = [r["channel"] for r in rows if r.get("note") == "no_spend"]
    # version 5 (D687): a channel spent mostly in the dropped weeks, moved or not
    rsp = rs.get("recent_spend") or {}
    said = set(late) | {r["channel"] for r in moved}
    recent = [c for c in rsp.get("flagged") or [] if c not in said]
    if not moved and not late and not recent:
        return []
    parts = []
    if moved:
        moves = "; ".join(
            f"{r['channel']} {r['median_full']:.3g} to {r['median_short']:.3g} "
            f"({r['shift_sds']:.1f} SDs of its range)"
            for r in moved
        )
        one = len(moved) == 1
        who = "one channel's median return" if one else f"{len(moved)} channels' median returns"
        parts.append(
            f"Refitted without the last {k} weeks, {who} moved by more than "
            f"{'its' if one else 'their'} own range's typical spread: {moves}."
        )
        if rs.get("refit_settled") is False:
            parts.append(
                f"The refit itself didn't settle (R-hat {rs['rhat_max']:.3f}, over "
                f"{rs['rhat_limit']:g}), so part of the move may be the sampler's."
            )
    if late:
        parts.append(
            f"{', '.join(late)} spent nothing before the last {k} weeks, so "
            f"{'its estimate rests' if len(late) == 1 else 'their estimates rest'} on those "
            "weeks alone."
        )
    if recent:
        shares = "; ".join(f"{c} {rsp['shares'][c]:.0%}" for c in recent)
        parts.append(
            f"{'One channel' if len(recent) == 1 else f'{len(recent)} channels'} spent at "
            f"least {rsp['share_min']:.0%} of {'its' if len(recent) == 1 else 'their'} "
            f"budget in the last {k} weeks ({shares}), so a refit without them mostly returns "
            "the starting assumption, and whether "
            f"{'it moves' if len(recent) == 1 else 'they move'} says little."
        )
    return [
        {
            "code": "W_REFIT_UNSTABLE",
            "message": " ".join(parts) + " These estimates lean on the latest weeks.",
            "hint": "Look at what changed in those weeks (a launch, a spend spike, a "
            "tracking change, a KPI level shift); treat these channels as provisional and "
            "refit when more weeks are in.",
        }
    ]


# --- prior sensitivity (D667) -----------------------------------------------------------------

#: The alternative prior: each channel's ROI prior moved down by this many of its own log
#: standard deviations (the default LogNormal(0.2, 0.9), median 1.22, becomes LogNormal(-0.7,
#: 0.9), median 0.50), the same width: a sceptic's "what if media does less?".
PRIOR_SHIFT_SIGMAS = 1.0
#: A channel is prior-sensitive when its median moves (either way) by at least this share of
#: the prior's own move in log ROI. With a normal prior and likelihood the share is the
#: posterior's variance over the prior's, so 0.5 means the data say no more about the
#: channel than the prior does.
PRIOR_PULL_MAX = 0.5
#: ... or when its posterior variance of log ROI is at least this share of its prior's: its
#: range kept at least half the prior's width. Moving every prior by the same amount tests
#: the level of media credit against the baseline, not the split between channels; two
#: channels on a ridge (D656) keep their pull near zero while their marginal posteriors stay
#: wide. Under a normal model, two channels whose total is pinned and whose split the data
#: know no better than the prior does are each at exactly 1/4 (unidentified: 1/2; k such
#: channels: (k - 1) / k when unidentified), so 1/4 is the pull's "no more than the prior"
#: line for the split; for one channel it means the data at most halved the prior's width
#: (D667 second review: 1/2 put the unidentified two-channel case on the line).
PRIOR_VARIANCE_MAX = 0.25


def prior_spec(spec: ModelSpec) -> tuple[ModelSpec, dict[str, dict]]:
    """The spec with the alternative ROI prior (D667) and, per channel, the prior before and
    after and a note: `calibrated` (a geo test's likelihood still multiplies the moved prior,
    D258) or `test_prior` (Meridian's rule: the test's distribution is the prior, left as it
    is, so the channel only moves through the others)."""
    from caliper.calibration import DEFAULT_ROI_PRIOR
    from caliper.contracts.spec import LogNormalPrior

    info: dict[str, dict] = {}
    chans = []
    for c in spec.channels:
        p = c.roi_prior or DEFAULT_ROI_PRIOR
        cal = c.calibration
        if cal is not None and cal.prior_rule != "product":
            info[c.name] = {"mu": p.mu, "sigma": p.sigma, "mu_alt": p.mu, "note": "test_prior"}
            chans.append(c)
            continue
        alt = LogNormalPrior(mu=p.mu - PRIOR_SHIFT_SIGMAS * p.sigma, sigma=p.sigma)
        info[c.name] = {
            "mu": p.mu,
            "sigma": p.sigma,
            "mu_alt": alt.mu,
            "note": "calibrated" if cal is not None else None,
        }
        chans.append(c.model_copy(update={"roi_prior": alt}))
    return spec.model_copy(update={"channels": chans}), info


def prior_sensitivity(
    full_med: dict[str, float],
    full_sd: dict[str, float | None],
    alt_med: dict[str, float],
    priors: dict[str, dict],
    alt_rhat: float | None = None,
) -> dict:
    """How far each channel's median ROI moves when the model is refitted under the
    alternative prior (`prior_spec`): the factor, the direction, the move in the full fit's
    posterior SDs of log ROI, and `pull`, the move as a share of the prior's own move in log
    ROI (signed: positive when the median followed the prior down), and `variance_ratio`,
    the full fit's posterior variance of log ROI over the prior's. Flagged (`sensitive`)
    when |pull| >= `PRIOR_PULL_MAX` (`reason` `followed_prior`) or the variance ratio is at
    least `PRIOR_VARIANCE_MAX` (`reason` `little_learned`). A channel whose prior wasn't moved
    (`test_prior`) has no pull, and a calibrated one no variance ratio (its prior is on the
    test's weeks, not the window's ROI); neither part flags them. Their moves are shown."""
    from caliper.diagnostics import DEFAULT_THRESHOLDS

    rows = []
    for c, a in full_med.items():
        b = alt_med.get(c)
        pr = priors.get(c) or {}
        la, lb = _log(a), _log(b)
        d = None if la is None or lb is None else la - lb  # > 0: moved down
        sd = full_sd.get(c)
        moved_prior = pr.get("mu", 0.0) - pr.get("mu_alt", 0.0)
        pull = d / moved_prior if d is not None and moved_prior > 0 else None
        vr = (
            (sd / pr["sigma"]) ** 2
            if sd is not None and pr.get("sigma") and pr.get("note") is None
            else None
        )
        why = [
            *(["followed_prior"] if pull is not None and abs(pull) >= PRIOR_PULL_MAX else []),
            *(["little_learned"] if vr is not None and vr >= PRIOR_VARIANCE_MAX else []),
        ]
        rows.append(
            {
                "channel": c,
                "median_default": a,
                "median_alt": b,
                "factor": None if d is None else math.exp(abs(d)),
                "direction": None if d is None else ("down" if d > 0 else "up"),
                "shift_sds": None if d is None or not sd else abs(d) / sd,
                "pull": pull,
                "variance_ratio": vr,
                "prior_median": math.exp(pr["mu"]) if "mu" in pr else None,
                "prior_median_alt": math.exp(pr["mu_alt"]) if "mu_alt" in pr else None,
                "crosses_break_even": None
                if b is None
                else bool((a >= BREAK_EVEN) != (b >= BREAK_EVEN)),
                "sensitive": bool(why),
                "reasons": why,
                "note": pr.get("note"),
            }
        )
    lim = DEFAULT_THRESHOLDS.rhat_max
    return {
        "status": "ok",
        "shift_sigmas": PRIOR_SHIFT_SIGMAS,
        "channels": rows,
        "limits": {"pull_max": PRIOR_PULL_MAX, "variance_ratio_max": PRIOR_VARIANCE_MAX},
        "rhat_max": alt_rhat,
        "refit_settled": None if alt_rhat is None else bool(alt_rhat <= lim),
        "rhat_limit": lim,
    }


def prior_warnings(ps: dict) -> list[dict]:
    """W_PRIOR_SENSITIVE for the channels `prior_sensitivity` flagged (D667)."""
    rows = [r for r in ps.get("channels") or [] if r.get("sensitive")]
    if not rows:
        return []
    lim = (ps.get("limits") or {}).get("pull_max", PRIOR_PULL_MAX)
    vlim = (ps.get("limits") or {}).get("variance_ratio_max", PRIOR_VARIANCE_MAX)
    followed = [r for r in rows if "followed_prior" in (r.get("reasons") or [])]
    little = [r for r in rows if "little_learned" in (r.get("reasons") or [])]
    parts = []
    if followed:
        moves = "; ".join(
            f"{r['channel']} {r['median_default']:.3g} to {r['median_alt']:.3g} "
            f"({abs(r['pull']):.0%} of its prior's move"
            + (
                ", upward: it took credit the others' lowered priors gave up)"
                if r["direction"] == "up"
                else ")"
            )  # fmt: skip
            for r in followed
        )
        one = len(followed) == 1
        who = "one channel's median return" if one else f"{len(followed)} channels' median returns"
        parts.append(
            "Refitted with each channel's prior on its return moved down by one of the prior's "
            f"own standard deviations, {who} moved by at least {lim:.0%} as far as the prior "
            f"did: {moves}."
        )
        if ps.get("refit_settled") is False:
            parts.append(
                f"The refit itself didn't settle (R-hat {ps['rhat_max']:.3f}, over "
                f"{ps['rhat_limit']:g}), so part of the move may be the sampler's."
            )
    if little:
        kept = "; ".join(f"{r['channel']} {math.sqrt(r['variance_ratio']):.0%}" for r in little)
        parts.append(
            "The data narrowed "
            + ("one channel's range" if len(little) == 1 else f"{len(little)} channels' ranges")
            + f" by less than half: still at least {math.sqrt(vlim):.0%} of the prior's width "
            f"({kept}), as when two channels can trade credit with each other."
        )
    one = len(rows) == 1
    return [
        {
            "code": "W_PRIOR_SENSITIVE",
            "message": " ".join(parts)
            + (" This estimate rests" if one else " These estimates rest")
            + " at least as much on the model's starting assumption as on the data.",
            "hint": "A geo test on these channels replaces the assumption with evidence; until "
            "then read their ranges as largely assumed, and don't move much budget on them.",
        }
    ]


# --- influence ------------------------------------------------------------------------------------


def khat_threshold(n_draws: int) -> float:
    """PSIS's reliability threshold for `n_draws` draws: min(1 - 1/log10(S), 0.7)
    (Vehtari et al. 2024)."""
    return min(1.0 - 1.0 / math.log10(max(n_draws, 11)), KHAT_BAD)


def week_influence(fit: FitOutput, channels: list[str]) -> dict:
    """Leave-one-week-out by Pareto-smoothed importance sampling on the fit's pointwise
    log-likelihood (every region's cell in that week the fit conditioned on, per
    `log_lik_observed`; held-out and unrecorded cells don't count): per channel the largest |log| move
    of the median ROI over weeks the approximation is reliable for (k-hat at most
    `khat_threshold`), and how many weeks it isn't reliable for (they are influential on
    their own). A week whose log-likelihood isn't finite in some draw (a count rate at
    or below zero) can't be importance-sampled and counts as unreliable; each week is
    smoothed on its own, so one bad week doesn't take the others with it."""
    ll = np.asarray(fit.draws["log_lik"], float)  # (chain, draw, G, T)
    ch, dr, g, t = ll.shape
    cond = fit.extra.get("log_lik_observed")
    if cond is None:
        # finite values don't identify the conditioned cells: held-out cells are finite too
        raise ValueError("this fit doesn't say which cells it conditioned on (log_lik_observed)")
    cond = np.asarray(cond, dtype=bool)
    if cond.shape != (g, t):
        raise ValueError(f"log_lik_observed is {cond.shape}, the log-likelihood's cells {(g, t)}")
    ll = ll.reshape(ch * dr, g, t)
    # only cells the posterior conditioned on: a held-out cell's predictive density is
    # finite but leaving it out changes nothing
    per_week = np.where(cond[None], ll, 0.0).sum(axis=1)  # (S, T); -inf and NaN stay
    weeks = [i for i in range(t) if cond[:, i].any()]
    names = fit.extra.get("channels") or channels
    logr = np.log(np.clip(roi_draws(fit), 1e-12, None))
    th = khat_threshold(ch * dr)
    if not weeks:
        return {"shift": dict.fromkeys(channels), "khat_bad_weeks": 0, "n_weeks": 0}
    base = np.median(logr, axis=0)
    shift = dict.fromkeys(channels, 0.0)
    worst_week = dict.fromkeys(channels)
    bad, errors = 0, []
    for wk in weeks:
        lr = -per_week[:, wk]
        if not np.isfinite(lr).all():
            bad += 1
            continue
        try:
            lw, khat, _ = _engine().psislw(np.ascontiguousarray(lr[None, :]), 1.0)
        except Exception as exc:  # noqa: BLE001 - this week is unreliable, not the check
            bad += 1
            errors.append(f"week {wk}: {exc}"[:120])
            continue
        lw, k = np.asarray(lw, float)[0], float(np.asarray(khat, float)[0])
        if not k <= th:
            bad += 1
            continue
        w = np.exp(lw - lw.max())
        w /= w.sum()
        for c in channels:
            if c not in names:
                continue
            j = names.index(c)
            order = np.argsort(logr[:, j])
            cw = np.cumsum(w[order])
            med = logr[order[min(np.searchsorted(cw, 0.5), len(order) - 1)], j]
            sh = abs(float(med - base[j]))
            if sh > shift[c]:
                shift[c], worst_week[c] = sh, int(wk)
    out = {
        "shift": shift,
        "worst_week": worst_week,
        "khat_bad_weeks": bad,
        "khat_threshold": th,
        "n_weeks": len(weeks),
    }
    if errors:
        out["errors"] = errors[:5]
    return out


def largest_region(data: MMMDataset) -> int:
    k = np.where(known_mask(data), np.asarray(data.kpi, float), 0.0).sum(axis=1)
    return int(np.argmax(k))


def drop_region(data: MMMDataset, g: int) -> MMMDataset:
    keep = [i for i in range(len(data.geos)) if i != g]
    return MMMDataset(
        dates=data.dates,
        geos=[data.geos[i] for i in keep],
        channels=data.channels,
        kpi=data.kpi[keep],
        spend=data.spend[keep],
        population=data.population[keep],
        exposure=None if data.exposure is None else data.exposure[keep],
        controls=None if data.controls is None else data.controls[keep],
        control_names=data.control_names,
        revenue_per_kpi=data.revenue_per_kpi,
        snapshot_id=None,
        kpi_observed=None if data.kpi_observed is None else data.kpi_observed[keep],
        geo_coverage=data.geo_coverage,
    )


# --- agreement with geo tests -----------------------------------------------------------------------

Z90 = 1.6448536269514722


def agreement(median: float, lo: float, hi: float, test: dict) -> dict:
    """The model's ROI against a geo test's on the channel: z of the difference on the
    ROI scale, each side's SE from its 90% interval (the model's own, not calibrated:
    calibration already widens for model error, D300)."""
    est, tlo, thi = test.get("estimate"), test.get("ci_low"), test.get("ci_high")
    if est is None or tlo is None or thi is None:
        return {"z": None, "test": test}
    lvl = float(test.get("ci_level") or 0.9)
    zt = Z90 if abs(lvl - 0.9) < 1e-9 else _z(lvl)
    se_t = (float(thi) - float(tlo)) / (2 * zt)
    se_m = (hi - lo) / (2 * Z90)
    se = math.sqrt(max(se_t, 0.0) ** 2 + max(se_m, 0.0) ** 2)
    z = abs(median - float(est)) / se if se > 0 else None
    return {"z": z, "test": test}


def _z(level: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(0.5 + level / 2)


__all__ = [
    "KHAT_BAD",
    "agreement",
    "drop_region",
    "ensemble_members",
    "expected_kpi",
    "forecast_errors",
    "largest_region",
    "log_shift",
    "medians",
    "origins_for",
    "robustness",
    "scaled_knots",
    "seasonal_baseline",
    "stacking",
    "week_influence",
    "with_sampler",
]

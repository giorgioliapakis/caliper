"""Spec ensembles: score fitted specs out of sample and combine them.

The trust report's "robust across models" check (brief sections 3 and 6.3)
fits many plausible specs and asks whether a claim holds across them. This
module does the scoring and weighting:

- `loo(fit)`: PSIS-LOO for one fit (engine/loo, a port of arviz-stats checked
  against arviz-stats and R loo);
- `compare(fits)`: rank specs by elpd, with standard errors of the
  differences;
- `stack(fits)`: stacking (or pseudo-BMA / pseudo-BMA+) weights, the
  `EnsembleResult` contract, and stacked estimates (the weighted mixture of
  the specs' posteriors);
- `lfo(spec, data)`: exact leave-future-out by refitting, for a forecasting
  check that LOO can't give.

Fits come from `CaliperRustEngine.fit(spec, data, log_lik=True)`.

What one "observation" is matters for time series (D140). The default,
`observation="cell"`, leaves out one geo in one period. The neighbouring
periods and the other geos in that period still inform the prediction, so
the elpd is optimistic about predicting genuinely new periods; every result
carries a `W_TIME_SERIES_OPTIMISTIC` warning saying so. `observation="period"`
leaves out every geo in a period (or in a block of `block_length` periods)
together: stricter, closer to forecasting, but its k-hats are higher.
`lfo()` refits on the past and scores the next `horizon` periods: the honest
forecasting score, at one fit per forecast origin.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from caliper.contracts import Estimate, ModelSpec
from caliper.contracts.ensemble import (
    EnsembleMember,
    EnsembleMethod,
    EnsembleResult,
    EnsembleWarning,
    KhatCounts,
    Observation,
    StackingFit,
)
from caliper.engines import FitOutput, MMMDataset

CI_LEVEL = 0.9
#: Estimate metric -> draws key. These mean the same thing in every spec.
METRICS = {"roi": "roi", "mroi": "mroi", "contribution": "incremental_outcome"}
#: Sivula et al.: below this |elpd_diff|, differences are within noise.
SIMILAR_ELPD = 4.0
#: Sivula et al.: below this many observations the normal approximation is poor.
SMALL_N = 100


def _engine():
    import _caliper_engine

    return _caliper_engine


@dataclass
class LooResult:
    """PSIS-LOO for one fit. Pointwise arrays are per observation, in `labels` order."""

    elpd: float
    se: float
    p_loo: float
    se_p_loo: float
    looic: float
    se_looic: float
    lppd: float
    n_samples: int
    n_obs: int
    observation: str
    block_length: int
    khat_threshold: float
    khat_counts: dict[str, int]
    elpd_i: np.ndarray
    p_loo_i: np.ndarray
    k_hat: np.ndarray
    n_eff: np.ndarray
    r_eff: np.ndarray
    labels: list
    criterion: str = "psis_loo"
    warnings: list[EnsembleWarning] = field(default_factory=list)

    @property
    def khat_max(self) -> float:
        return float(np.max(self.k_hat)) if len(self.k_hat) else float("nan")


@dataclass
class CompareRow:
    name: str
    rank: int
    elpd: float
    se: float
    p_loo: float
    elpd_diff: float
    se_diff: float
    p_worse: float | None
    result: LooResult


def pointwise_log_lik(
    fit: FitOutput, observation: Observation = "cell", block_length: int = 1
) -> tuple[np.ndarray, list]:
    """The fit's pointwise log-likelihood grouped into observations:
    `(chain, draw, n_obs)` and a label per observation.

    Only cells the fit conditioned on count (held-out and unobserved cells
    are excluded). `cell`: label `(geo, t)`. `period`: all geos summed over
    each block of `block_length` periods, label `(t_first, t_last)`. `geo`:
    each geo's periods summed, label `geo`."""
    ll = fit.draws.get("log_lik")
    if ll is None:
        raise ValueError("this fit has no pointwise log-likelihood; fit with log_lik=True")
    ll = np.asarray(ll, dtype=np.float64)
    if ll.ndim != 4:
        raise ValueError(f"log_lik must be (chain, draw, geo, time), got {ll.shape}")
    obs = fit.extra.get("log_lik_observed")
    if obs is None:
        # finite values don't identify the conditioned cells: held-out cells are finite too
        raise ValueError("this fit doesn't say which cells it conditioned on (log_lik_observed)")
    obs = np.asarray(obs, dtype=bool)
    if block_length < 1:
        raise ValueError("block_length must be at least 1")
    if observation == "cell":
        geo, t = np.nonzero(obs)
        return np.ascontiguousarray(ll[:, :, obs]), [
            (int(a), int(b)) for a, b in zip(geo, t, strict=True)
        ]
    masked = np.where(obs[None, None], ll, 0.0)
    if observation == "geo":
        keep = np.flatnonzero(obs.any(axis=1))
        return np.ascontiguousarray(masked.sum(axis=3)[:, :, keep]), [int(g) for g in keep]
    if observation == "period":
        per_t = masked.sum(axis=2)  # (chain, draw, T)
        times = np.flatnonzero(obs.any(axis=0))
        blocks = [times[i : i + block_length] for i in range(0, len(times), block_length)]
        out = np.stack([per_t[:, :, b].sum(axis=2) for b in blocks], axis=2)
        return np.ascontiguousarray(out), [(int(b[0]), int(b[-1])) for b in blocks]
    raise ValueError(f"unknown observation {observation!r} (cell, period or geo)")


def _khat_warning(res: LooResult, name: str | None) -> EnsembleWarning | None:
    bad = res.khat_counts["bad"] + res.khat_counts["very_bad"]
    if bad == 0:
        return None
    return EnsembleWarning(
        code="W_KHAT_HIGH",
        member=name,
        message=(
            f"{bad} of {res.n_obs} observations have k-hat above {res.khat_threshold:.2f}, so "
            "their left-out predictions can't be estimated reliably and this spec's elpd may be "
            "too optimistic. Often the spec is too flexible for those observations (or they are "
            "outliers); treat its score and weight with caution."
        ),
    )


def _time_series_warning(observation: str, block_length: int) -> EnsembleWarning:
    if observation == "cell":
        msg = (
            "Leave-one-out here leaves out one geo in one period at a time. Neighbouring periods "
            "and the other geos in that period still inform the prediction, so the score is "
            "optimistic about predicting new periods (time series are autocorrelated). Use "
            "observation='period' or lfo() for a stricter, forecasting-like check."
        )
    elif observation == "period":
        msg = (
            f"Leave-one-out here leaves out all geos in blocks of {block_length} period(s). "
            "Periods on both sides of a block still inform it, so this is stricter than "
            "leaving out cells but still not a forecast; lfo() is the forecasting check."
        )
    else:
        msg = (
            "Leave-one-out here leaves out one geo's whole history; other geos in the same "
            "periods still inform it. This scores generalisation across geos, not forecasting."
        )
    return EnsembleWarning(code="W_TIME_SERIES_OPTIMISTIC", message=msg)


def loo(
    fit: FitOutput | np.ndarray,
    *,
    observation: Observation = "cell",
    block_length: int = 1,
    r_eff: str | float | np.ndarray | None = "auto",
    tail: str = "paper",
    name: str | None = None,
) -> LooResult:
    """PSIS-LOO for a fit (or a `(chain, draw, obs)` log-likelihood array).

    For an array, `observation` and `block_length` aren't applied: they
    record what the caller's columns already are, so state them.

    `r_eff="auto"` estimates each observation's relative efficiency from its
    chains (the ESS of its likelihood values / S); None means 1 (independent
    draws). `tail="paper"` uses the PSIS paper's tail length (as R loo);
    "arviz" reproduces arviz-stats exactly."""
    if isinstance(fit, FitOutput):
        ll, labels = pointwise_log_lik(fit, observation, block_length)
    else:
        ll = np.ascontiguousarray(fit, dtype=np.float64)
        if ll.ndim != 3:
            raise ValueError("a log-likelihood array must be (chain, draw, obs)")
        labels = list(range(ll.shape[2]))
    eng = _engine()
    if isinstance(r_eff, str):
        if r_eff != "auto":
            raise ValueError("r_eff must be 'auto', a float, an array or None")
        r = np.asarray(eng.relative_eff(ll), dtype=float)
    elif r_eff is None:
        r = np.ones(ll.shape[2])
    else:
        r = np.broadcast_to(np.asarray(r_eff, dtype=float), (ll.shape[2],)).copy()
    out = eng.loo(ll, r_eff=r, tail=tail)
    res = LooResult(
        elpd=float(out["elpd_loo"]),
        se=float(out["se_elpd_loo"]),
        p_loo=float(out["p_loo"]),
        se_p_loo=float(out["se_p_loo"]),
        looic=float(out["looic"]),
        se_looic=float(out["se_looic"]),
        lppd=float(out["lppd"]),
        n_samples=int(out["n_samples"]),
        n_obs=int(out["n_obs"]),
        observation=observation,
        block_length=block_length,
        khat_threshold=float(out["khat_threshold"]),
        khat_counts={k: int(v) for k, v in out["khat_counts"].items()},
        elpd_i=np.asarray(out["elpd_loo_i"]),
        p_loo_i=np.asarray(out["p_loo_i"]),
        k_hat=np.asarray(out["k_hat"]),
        n_eff=np.asarray(out["n_eff"]),
        r_eff=r,
        labels=labels,
    )
    w = _khat_warning(res, name)
    if w is not None:
        res.warnings.append(w)
    return res


def _as_result(x, name: str, loo_kwargs: dict) -> LooResult:
    if isinstance(x, LooResult | LfoResult):
        return x
    if isinstance(x, FitOutput):
        return loo(x, name=name, **loo_kwargs)
    raise TypeError(f"{name}: expected a FitOutput, LooResult or LfoResult, got {type(x).__name__}")


def _p_worse(diff: float, se: float) -> float:
    """P(the difference is below zero) under N(diff, se): Sivula et al.'s normal approximation."""
    if se <= 0:
        return 1.0 if diff < 0 else 0.0
    return 0.5 * math.erfc(diff / (se * math.sqrt(2.0)))


def compare(fits: Mapping[str, FitOutput | LooResult], **loo_kwargs) -> list[CompareRow]:
    """Rank specs by elpd (best first) with each one's difference from the best.

    `se_diff` is `sqrt(n var(d))` over the pointwise differences d (the paper
    and R loo; arviz-stats divides by n instead of n - 1). All fits must be
    scored on the same observations."""
    if not fits:
        raise ValueError("nothing to compare")
    names = list(fits)
    results = {n: _as_result(fits[n], n, loo_kwargs) for n in names}
    first = results[names[0]]
    for n in names[1:]:
        r = results[n]
        if (
            r.n_obs != first.n_obs
            or r.labels != first.labels
            or r.criterion != first.criterion
            or r.observation != first.observation
            or r.block_length != first.block_length
        ):
            raise ValueError(
                f"{n} is scored on different observations from {names[0]}: fit every spec to the "
                "same data and score them the same way"
            )
    lpd = np.stack([results[n].elpd_i for n in names], axis=1)
    rows = _engine().loo_compare(lpd)
    out = []
    for r in rows:
        name = names[r["model"]]
        res = results[name]
        p = None if r["rank"] == 0 else _p_worse(r["elpd_diff"], r["se_diff"])
        out.append(
            CompareRow(
                name=name,
                rank=int(r["rank"]),
                elpd=float(r["elpd"]),
                se=res.se,
                p_loo=res.p_loo,
                elpd_diff=float(r["elpd_diff"]),
                se_diff=float(r["se_diff"]),
                p_worse=p,
                result=res,
            )
        )
    return out


def _selection_bias_warning(rows: list[CompareRow]) -> EnsembleWarning | None:
    """arviz-stats' order-statistic check (McLatchie and Vehtari 2024) for
    more than 11 specs: is the best spec's lead within what chance gives?"""
    if len(rows) <= 11:
        return None
    order = [r.result.elpd_i for r in rows]  # best first
    base = order[len(order) // 2]
    diffs = np.array([0.0 if o is base else float(np.sum(o - base)) for o in order])
    trunc = diffs[diffs >= np.median(diffs)]
    sd = math.sqrt(float(np.sum(trunc**2)) / len(trunc)) if len(trunc) else 0.0
    if sd == 0 or not math.isfinite(sd):
        return EnsembleWarning(code="W_SELECTION_BIAS", message="All specs score almost the same.")
    k = len(rows) - 1
    if np.nanmax(diffs) <= NormalDist(0, sd).inv_cdf(1 - 1 / (2 * k)):
        return EnsembleWarning(
            code="W_SELECTION_BIAS",
            message=(
                "With this many specs, the best one's lead is within what chance alone would "
                "give. Don't pick a single spec on this score; use the stacked weights."
            ),
        )
    return None


def _weighted_quantiles(x: np.ndarray, w: np.ndarray, probs: Sequence[float]) -> list[float]:
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cw = np.cumsum(ws)
    cw /= cw[-1]
    return [float(xs[min(np.searchsorted(cw, p, side="left"), len(xs) - 1)]) for p in probs]


def stacked_estimates(
    fits: Mapping[str, FitOutput], weights: Mapping[str, float]
) -> tuple[list[Estimate], list[EnsembleWarning]]:
    """Mean and 90% interval of the weighted mixture of the members' posteriors
    for ROI, mROI and contribution, per channel every weighted member has."""
    active = {n: f for n, f in fits.items() if weights.get(n, 0.0) > 0}
    warnings: list[EnsembleWarning] = []
    if not active:
        return [], warnings
    chans = [list(f.extra.get("channels") or []) for f in active.values()]
    shared = [c for c in chans[0] if all(c in cs for cs in chans[1:])]
    dropped = sorted({c for cs in chans for c in cs} - set(shared))
    if dropped:
        warnings.append(
            EnsembleWarning(
                code="W_CHANNEL_NOT_SHARED",
                message=f"No stacked estimate for {dropped}: not every weighted spec models them.",
            )
        )
    lo, hi = (1 - CI_LEVEL) / 2, (1 + CI_LEVEL) / 2
    out = []
    for metric, key in METRICS.items():
        if not all(key in f.draws for f in active.values()):
            continue
        for ch in shared:
            xs, ws, mean = [], [], 0.0
            for n, f in active.items():
                j = list(f.extra["channels"]).index(ch)
                d = np.asarray(f.draws[key])[:, :, j].reshape(-1)
                xs.append(d)
                ws.append(np.full(d.size, weights[n] / d.size))
                mean += weights[n] * float(np.mean(d))
            q = _weighted_quantiles(np.concatenate(xs), np.concatenate(ws), (lo, hi))
            out.append(
                Estimate(
                    channel=ch,
                    metric=metric,
                    estimate=mean,
                    ci_low=q[0],
                    ci_high=q[1],
                    ci_level=CI_LEVEL,
                )
            )
    return out, warnings


def _spec_of(x) -> ModelSpec | None:
    if isinstance(x, FitOutput) and x.extra.get("spec") is not None:
        return ModelSpec.model_validate(x.extra["spec"])
    return None


def stack(
    fits: Mapping[str, FitOutput | LooResult],
    *,
    method: EnsembleMethod = "stacking",
    n_boot: int = 1000,
    seed: int = 0,
    **loo_kwargs,
) -> EnsembleResult:
    """Weights over specs from their pointwise elpd, as an `EnsembleResult`.

    `method`: "stacking" (recommended; Yao et al. 2018), "pseudo_bma"
    (weights proportional to exp(elpd)) or "pseudo_bma_plus" (pseudo-BMA with
    the Bayesian bootstrap, `n_boot` draws from `seed`). `loo_kwargs` go to
    `loo()` (observation, block_length, r_eff, tail) for fits not yet scored.
    Fits that carry draws also get stacked estimates."""
    rows = compare(fits, **loo_kwargs)
    names = list(fits)
    by_name = {r.name: r for r in rows}
    lpd = np.stack([by_name[n].result.elpd_i for n in names], axis=1)
    eng = _engine()
    fit_info = None
    if method == "stacking":
        st = eng.stacking_weights(lpd)
        w = np.asarray(st["weights"])
        fit_info = StackingFit(
            log_score=float(st["log_score"]),
            kkt_residual=float(st["kkt_residual"]),
            converged=bool(st["converged"]),
        )
    elif method == "pseudo_bma":
        w = np.asarray(eng.pseudo_bma_weights([float(lpd[:, k].sum()) for k in range(len(names))]))
    elif method == "pseudo_bma_plus":
        w = np.asarray(eng.bb_pseudo_bma_weights(lpd, n_boot=n_boot, seed=seed)["weights"])
    else:
        raise ValueError(f"unknown method {method!r}")
    weights = {n: float(w[k]) for k, n in enumerate(names)}

    first = rows[0].result
    psis = first.criterion == "psis_loo"
    warnings: list[EnsembleWarning] = []
    if psis:
        warnings.append(_time_series_warning(first.observation, first.block_length))
    for r in rows:
        warnings.extend(
            x.model_copy(update={"member": r.name})
            for x in r.result.warnings
            if x.code != "W_KHAT_HIGH"
            and x.code not in {w.code for w in warnings if w.member == r.name}
        )
        if isinstance(r.result, LooResult):
            k = _khat_warning(r.result, r.name)
            if k is not None:
                warnings.append(k)
    if first.n_obs < SMALL_N:
        warnings.append(
            EnsembleWarning(
                code="W_SMALL_N",
                message=f"Only {first.n_obs} observations: the standard errors of elpd differences "
                "are rough.",
            )
        )
    close = [r.name for r in rows[1:] if abs(r.elpd_diff) < SIMILAR_ELPD]
    if close:
        warnings.append(
            EnsembleWarning(
                code="W_SIMILAR_SPECS",
                message=f"{', '.join(close)} predict within {SIMILAR_ELPD:g} elpd of the best spec: "
                "the data can't tell them apart.",
            )
        )
    sb = _selection_bias_warning(rows)
    if sb is not None:
        warnings.append(sb)
    if method != "stacking":
        warnings.append(
            EnsembleWarning(
                code="W_PSEUDO_BMA",
                message="Pseudo-BMA weights tend to put almost all weight on one spec even when "
                "others predict nearly as well; stacking is the recommended method.",
            )
        )
    if fit_info is not None and not fit_info.converged:
        warnings.append(
            EnsembleWarning(
                code="W_STACKING_NOT_CONVERGED",
                message=f"The stacking optimiser stopped with residual {fit_info.kkt_residual:.1e}.",
            )
        )

    members = []
    for r in rows:
        res, src = r.result, fits[r.name]
        spec = _spec_of(src)
        kmax = res.khat_max
        members.append(
            EnsembleMember(
                name=r.name,
                spec=spec,
                spec_hash=None if spec is None else spec.spec_hash(),
                engine="caliper" if isinstance(src, FitOutput) else None,
                weight=min(1.0, max(0.0, weights[r.name])),
                rank=r.rank,
                elpd=r.elpd,
                se_elpd=r.se,
                p_loo=r.p_loo,
                looic=-2.0 * r.elpd,
                elpd_diff=min(0.0, r.elpd_diff),
                se_diff=r.se_diff,
                p_worse=r.p_worse,
                n_samples=res.n_samples,
                khat_threshold=res.khat_threshold if math.isfinite(res.khat_threshold) else None,
                khat_max=kmax if math.isfinite(kmax) else None,
                khat_counts=KhatCounts(**res.khat_counts),
            )
        )
    draws_fits = {n: f for n, f in fits.items() if isinstance(f, FitOutput)}
    estimates: list[Estimate] = []
    if len(draws_fits) == len(fits):
        estimates, w2 = stacked_estimates(draws_fits, weights)
        warnings.extend(w2)
    return EnsembleResult(
        method=method,
        criterion=first.criterion,  # type: ignore[arg-type]
        observation=first.observation,  # type: ignore[arg-type]
        block_length=first.block_length,
        n_observations=first.n_obs,
        members=members,
        stacking=fit_info,
        estimates=estimates,
        warnings=warnings,
    )


# --- exact leave-future-out -------------------------------------------------------


@dataclass
class LfoResult:
    """Exact leave-future-out: refit on periods before each origin, score the
    joint predictive density of the next `horizon` periods (all geos)."""

    elpd: float
    se: float
    p_loo: float  # lpd of the full-data fit minus elpd, per arviz's lfo_cv
    n_samples: int
    n_obs: int
    horizon: int
    origins: list[int]
    elpd_i: np.ndarray
    labels: list
    observation: str = "period"
    block_length: int = 1
    criterion: str = "exact_lfo"
    khat_threshold: float = float("nan")
    khat_counts: dict[str, int] = field(
        default_factory=lambda: {"good": 0, "bad": 0, "very_bad": 0}
    )
    k_hat: np.ndarray = field(default_factory=lambda: np.zeros(0))
    warnings: list[EnsembleWarning] = field(default_factory=list)

    @property
    def khat_max(self) -> float:
        return float("nan")


def _block_lpd(ll: np.ndarray, cells: np.ndarray) -> float:
    """log mean_s exp(sum over cells of ll[s]) for ll (chain, draw, G, T)."""
    s = np.where(cells[None, None], ll, 0.0).sum(axis=(2, 3)).reshape(-1)
    m = float(np.max(s))
    return m + math.log(float(np.mean(np.exp(s - m))))


def lfo(
    spec: ModelSpec,
    data: MMMDataset,
    *,
    origins: Sequence[int] | None = None,
    horizon: int = 4,
    n_origins: int = 4,
    seed: int | None = None,
    engine=None,
) -> LfoResult:
    """Exact leave-future-out by refitting (Bürkner, Gabry and Vehtari 2020,
    exact variant), one fit per forecast origin.

    At origin o the spec is fitted to periods 0 .. o + horizon - 1 only, with
    the last `horizon` of them held out (the core's holdout mask), and scored
    on the joint predictive density of periods o .. o + horizon - 1 over all
    geos with a known KPI. Nothing after the scored block is passed to the
    fit. Periods in the spec's own holdout are never used or scored. Default
    origins: the last `n_origins` non-overlapping blocks of `horizon` periods
    before that holdout. `p_loo` compares with one fit to every usable period.

    Caveats (D146): the scored block's own KPI and media still enter the
    core's scaling statistics (Meridian's holdout semantics), a mild
    look-ahead; and with one knot per period (the default baseline) the
    block's knots are known only through their prior, so the forecast's
    baseline is very uncertain and this score mostly measures that. Specs
    with fewer knots (`seasonality="none"`) can actually forecast."""
    from caliper.contracts.spec import Holdout
    from caliper.engines.caliper_rust import ENGINE

    eng = engine or ENGINE
    g, t = data.kpi.shape
    t_use = t - spec.holdout.last_n_periods  # the spec's own holdout stays unseen
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if origins is None:
        origins = [t_use - horizon * (i + 1) for i in reversed(range(n_origins))]
    origins = [int(o) for o in origins]
    if any(o < 2 or o + horizon > t_use for o in origins):
        raise ValueError(
            f"origins must leave history before them and {horizon} periods after, "
            f"before the spec's holdout (period {t_use})"
        )
    known = (
        np.ones((g, t), dtype=bool)
        if data.kpi_observed is None
        else np.asarray(data.kpi_observed, dtype=bool)
    )
    no_holdout = spec.model_copy(update={"holdout": Holdout()})
    from caliper.engines.caliper_rust import region_seasonality_as

    # every fold refits the full fit's model (D626: the window decides region seasonality)
    with region_seasonality_as(spec, list(data.dates)):
        full = eng.fit(no_holdout, data.head(t_use), seed=seed, log_lik=True)
    full_ll = np.asarray(full.draws["log_lik"])
    elpds, lpds = [], []
    for o in origins:
        end = o + horizon
        sub = spec.model_copy(update={"holdout": Holdout(last_n_periods=horizon)})
        with region_seasonality_as(spec, list(data.dates)):
            fit = eng.fit(sub, data.head(end), seed=seed, log_lik=True)
        cells = np.zeros((g, end), dtype=bool)
        cells[:, o:end] = known[:, o:end]
        elpds.append(_block_lpd(np.asarray(fit.draws["log_lik"]), cells))
        full_cells = np.zeros((g, t_use), dtype=bool)
        full_cells[:, o:end] = cells[:, o:end]
        lpds.append(_block_lpd(full_ll, full_cells))
    e = np.asarray(elpds)
    n = len(e)
    return LfoResult(
        elpd=float(e.sum()),
        # ddof = 1 as for every Caliper SE (D142); arviz's lfo_cv uses ddof = 0
        se=float(math.sqrt(n * np.var(e, ddof=1))) if n > 1 else 0.0,
        p_loo=float(np.sum(lpds) - e.sum()),
        n_samples=int(full_ll.shape[0] * full_ll.shape[1]),
        n_obs=n,
        horizon=horizon,
        origins=origins,
        elpd_i=e,
        labels=[(o, o + horizon - 1) for o in origins],
        block_length=horizon,
        warnings=[
            EnsembleWarning(
                code="W_LFO_SCALING_LOOKAHEAD",
                message="Each forecast block's own KPI and media still enter the model's scaling "
                "statistics (KPI mean and sd, media medians, control scaling), a mild "
                "look-ahead; later periods are never seen. With one knot per period the "
                "forecast baseline is prior-only.",
            )
        ],
    )

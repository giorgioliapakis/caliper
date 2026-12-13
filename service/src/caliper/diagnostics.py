"""Sampler diagnostics: is a fit trustworthy enough to look at?

Computed by the Rust engine (`engine/diag`, exposed as `_caliper_engine`),
which matches arviz-stats to ~1e-14 (see `oracles/test_diag.py`).

Plain English:

- **R-hat** compares the spread between chains with the spread within them.
  Near 1 means independent chains agree on the answer.
- **ESS (effective sample size)** is how many independent draws the
  correlated chains are worth: *bulk* for the centre of the distribution,
  *tail* for its 5% and 95% quantiles.
- **MCSE (Monte Carlo standard error)** is how much a reported mean or sd
  would move if the sampler were run again.
- **Divergences** are sampler steps that went wrong; any number of them can
  bias the result.
- **E-BFMI** (from the sampler's energy) below about 0.3 means the sampler
  struggles to explore the tails.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from caliper.contracts import Diagnostics


@dataclass(frozen=True)
class Thresholds:
    """Pass/fail limits for `converged`.

    Defaults follow Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021),
    "Rank-normalization, folding, and localization: An improved R-hat for
    assessing convergence of MCMC", Bayesian Analysis 16(2), section 4
    ("use the sample only if R-hat < 1.01") and the arviz-stats `ess`/`rhat`
    guidance (bulk and tail ESS of at least 100 per chain, i.e. 400 for the
    usual 4 chains). Divergences: any is a failure (Stan's guidance). E-BFMI
    below 0.3 is a warning (Betancourt 2016) and isn't part of `converged`.
    """

    rhat_max: float = 1.01
    ess_bulk_min: float = 400.0
    ess_tail_min: float = 400.0
    divergences_max: int = 0
    bfmi_min: float = 0.3


DEFAULT_THRESHOLDS = Thresholds()

SUMMARY_COLUMNS = ("mean", "sd", "ess_bulk", "ess_tail", "r_hat", "mcse_mean", "mcse_sd")


def _engine():
    import _caliper_engine  # built with `make engine`

    return _caliper_engine


def _as_params(draws: Mapping[str, Any] | Any) -> list[tuple[str, np.ndarray]]:
    """Normalise input to [(name, array of shape (chain, draw, k))]."""
    items = draws.items() if isinstance(draws, Mapping) else [("x", draws)]
    out = []
    for name, value in items:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim < 2:
            raise ValueError(f"{name}: draws must have shape (chain, draw, ...), got {arr.shape}")
        out.append((str(name), arr))
    return out


def _labels(name: str, shape: tuple[int, ...]) -> list[str]:
    """arviz-style labels: 'beta' or 'beta[0, 1]'."""
    if not shape:
        return [name]
    return [f"{name}[{', '.join(map(str, idx))}]" for idx in np.ndindex(*shape)]


def summarize(
    draws: Mapping[str, Any] | Any,
    ci_prob: float = 0.9,
    ci_kind: str = "eti",
) -> list[dict[str, Any]]:
    """Per-parameter summary with arviz-stats' columns.

    `draws` is an array shaped (chain, draw, *shape) or a mapping of
    parameter name to such arrays. Returns one dict per scalar parameter:
    `param`, `mean`, `sd`, `<kind><pct>_lb`, `<kind><pct>_ub` (e.g. `eti90_lb`
    and `eti90_ub`, the 5% and 95% quantiles), `ess_bulk`, `ess_tail`,
    `r_hat`, `mcse_mean`, `mcse_sd`. Tail ESS uses the 5% and 95% quantiles.
    Values that can't be computed (e.g. R-hat of one chain) are NaN.
    """
    if ci_kind not in ("eti", "hdi"):
        raise ValueError("ci_kind must be 'eti' or 'hdi'")
    engine = _engine()
    pct = round(ci_prob * 100)
    rows: list[dict[str, Any]] = []
    for name, arr in _as_params(draws):
        s = engine.summary(arr, ci_prob=ci_prob, ci_kind=ci_kind)
        for i, label in enumerate(_labels(name, arr.shape[2:])):
            row: dict[str, Any] = {"param": label}
            row["mean"] = float(s["mean"][i])
            row["sd"] = float(s["sd"][i])
            row[f"{ci_kind}{pct}_lb"] = float(s["ci_lower"][i])
            row[f"{ci_kind}{pct}_ub"] = float(s["ci_upper"][i])
            for col in SUMMARY_COLUMNS[2:]:
                row[col] = float(s[col][i])
            rows.append(row)
    return rows


def mcse_quantile(draws: Any, prob: float) -> np.ndarray:
    """Monte Carlo standard error of the `prob` quantile per scalar element of (chain, draw, ...)."""
    arr = np.asarray(draws, dtype=np.float64)
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    return np.asarray(_engine().mcse_quantile(flat, prob), dtype=float).reshape(arr.shape[2:])


def count_divergences(divergent: Any) -> int:
    """Number of divergent transitions in a boolean (chain, draw) array."""
    return int(_engine().count_divergences(np.asarray(divergent, dtype=bool)))


def bfmi(energy: Any) -> list[float]:
    """E-BFMI per chain from the sampler energy, shape (chain, draw)."""
    return [float(v) for v in _engine().bfmi(np.asarray(energy, dtype=np.float64))]


def _is_constant(arr: np.ndarray) -> np.ndarray:
    flat = arr.reshape(arr.shape[0] * arr.shape[1], -1)
    with np.errstate(invalid="ignore"):
        return np.all(flat == flat[:1], axis=0)


def diagnose(
    draws: Mapping[str, Any] | Any,
    divergences: int | Any | None = None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> Diagnostics:
    """Sampler health as the `Diagnostics` contract.

    `rhat_max`, `ess_bulk_min` and `ess_tail_min` are taken over all scalar
    parameters. Parameters whose draws are all identical (fixed values) carry
    no uncertainty and are skipped. If any other parameter's value can't be
    computed (NaN draws, one chain, fewer than 4 draws), that field is None
    and the fit is not converged. `divergences` is a count or a boolean
    (chain, draw) array; None means unknown, which doesn't block `converged`.
    """
    engine = _engine()
    rhats, bulks, tails = [], [], []
    for _, arr in _as_params(draws):
        keep = ~_is_constant(arr)
        if not keep.any():
            continue
        flat = arr.reshape(arr.shape[0], arr.shape[1], -1)[:, :, keep]
        rhats.append(np.atleast_1d(engine.rhat(flat)))
        bulks.append(np.atleast_1d(engine.ess_bulk(flat)))
        tails.append(np.atleast_1d(engine.ess_tail(flat)))

    def reduce(parts: list[np.ndarray], fn) -> float | None:
        if not parts:
            return None
        v = np.concatenate(parts)
        if np.isnan(v).any():
            return None
        return float(fn(v))

    rhat_max = reduce(rhats, np.max)
    ess_bulk_min = reduce(bulks, np.min)
    ess_tail_min = reduce(tails, np.min)
    if divergences is not None and not isinstance(divergences, int | np.integer):
        divergences = count_divergences(divergences)
    n_div = None if divergences is None else int(divergences)

    converged = (
        rhat_max is not None
        and ess_bulk_min is not None
        and ess_tail_min is not None
        and math.isfinite(rhat_max)
        and rhat_max < thresholds.rhat_max
        and ess_bulk_min >= thresholds.ess_bulk_min
        and ess_tail_min >= thresholds.ess_tail_min
        and (n_div is None or n_div <= thresholds.divergences_max)
    )
    return Diagnostics(
        rhat_max=rhat_max,
        ess_bulk_min=ess_bulk_min,
        ess_tail_min=ess_tail_min,
        divergences=n_div,
        converged=converged,
    )


def _base(name: str) -> str:
    """`knot_values.3` -> `knot_values`: engines that return one array per element name it so."""
    return name.split(".", 1)[0]


#: How many of the slowest parameters `check_draws` names per failing diagnostic.
WORST_NAMED = 5


def worst_parameters(
    checked: Mapping[str, np.ndarray],
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    labels: Mapping[str, str] | None = None,
    n: int = WORST_NAMED,
) -> list[str]:
    """The parameters that miss a threshold, worst first, as "tau_g[US-AK] bulk ESS 104":
    at most `n` by R-hat, by bulk ESS and by tail ESS (D192). `labels` names each draw
    readably (an engine knows its geos and channels); an array's elements get arviz-style
    indices. Constant elements (known fixed values) are skipped."""
    engine = _engine()
    labels = labels or {}
    rows: list[tuple[str, float, float, float]] = []
    for name, arr in checked.items():
        a = np.asarray(arr, dtype=np.float64)
        flat = a.reshape(a.shape[0], a.shape[1], -1)
        if not np.isfinite(flat).all():
            continue  # reported as non-finite already
        keep = ~_is_constant(a)
        if not keep.any():
            continue
        names = _labels(labels.get(name, name), a.shape[2:])
        sub = flat[:, :, keep]
        r = np.atleast_1d(engine.rhat(sub))
        b = np.atleast_1d(engine.ess_bulk(sub))
        t = np.atleast_1d(engine.ess_tail(sub))
        for label, rv, bv, tv in zip(
            [nm for nm, k in zip(names, keep, strict=True) if k], r, b, t, strict=True
        ):
            rows.append((label, float(rv), float(bv), float(tv)))
    out: list[str] = []
    by_rhat = sorted((x for x in rows if not x[1] < thresholds.rhat_max), key=lambda x: -x[1])
    out += [f"{label} R-hat {rv:.3f}" for label, rv, _, _ in by_rhat[:n]]
    by_bulk = sorted((x for x in rows if x[2] < thresholds.ess_bulk_min), key=lambda x: x[2])
    out += [f"{label} bulk ESS {bv:.0f}" for label, _, bv, _ in by_bulk[:n]]
    by_tail = sorted((x for x in rows if x[3] < thresholds.ess_tail_min), key=lambda x: x[3])
    out += [f"{label} tail ESS {tv:.0f}" for label, _, _, tv in by_tail[:n]]
    return out


def check_draws(
    draws: Mapping[str, Any],
    excluded: Any = (),
    divergences: int | None = None,
    estimate_params: Any = (),
    fixed: Any = (),
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    labels: Mapping[str, str] | None = None,
) -> Diagnostics:
    """Convergence over every parameter in `draws` except the named ones, with reasons (D108).

    - `excluded`: deterministic transforms of other parameters (e.g. Meridian's
      `beta_gm`); not checked at all.
    - `fixed`: parameters the engine holds constant for this spec (e.g. Meridian's
      default Hill slope, `Deterministic(1.0)`, D162). Not convergence-checked, but
      their draws must really be constant and finite: one that moves means the list
      is wrong, which fails loudly.
    - `estimate_params` (e.g. roi): derived draws behind the reported estimates;
      not in R-hat/ESS, but non-finite values fail.

    Names match by their base (`knot_values.3` matches `knot_values`). Any other
    parameter with non-finite or never-moving draws, or a diagnostic that can't be
    computed, fails convergence with a reason in `Diagnostics.problems`. When R-hat or
    ESS misses its threshold, the problems also name the worst parameters
    (`worst_parameters`, e.g. "tau_g[US-AK] bulk ESS 104"), readably if `labels` maps a
    draw's name to a label.
    """
    excluded, fixed = set(excluded), set(fixed)
    problems: list[str] = []
    checked: dict[str, np.ndarray] = {}
    for name, value in draws.items():
        arr = np.asarray(value, dtype=float)
        base = _base(name)
        if name in excluded or base in excluded:
            continue
        if arr.ndim < 2:
            problems.append(f"{name}: draws have shape {arr.shape}, not (chain, draw, ...)")
            continue
        bad = ~np.isfinite(arr)
        is_fixed = name in fixed or base in fixed
        if not is_fixed:
            checked[name] = arr  # a non-finite parameter makes R-hat uncomputable, as it should
        if bad.any():
            problems.append(
                f"{name}: {int(np.count_nonzero(bad))} of {arr.size} draws are not finite"
            )
            continue
        flat = arr.reshape(arr.shape[0] * arr.shape[1], -1)
        const = np.all(flat == flat[:1], axis=0)
        if is_fixed:
            if not const.all():
                problems.append(
                    f"{name}: expected to be fixed for this engine and spec, but its draws move"
                )
            continue
        if const.any():
            problems.append(
                f"{name}: {int(np.count_nonzero(const))} element(s) never move across draws "
                "(not a known fixed parameter)"
            )
    for name, value in draws.items():
        if name in estimate_params or _base(name) in set(estimate_params):
            arr = np.asarray(value, dtype=float)
            bad = ~np.isfinite(arr)
            if bad.any():
                problems.append(
                    f"{name}: {int(np.count_nonzero(bad))} of {arr.size} draws are not finite"
                )
    if not checked:
        problems.append("no sampled parameters to check")
        d = Diagnostics(divergences=divergences, converged=False)
    else:
        d = diagnose(checked, divergences, thresholds)
    t = thresholds
    if checked:
        if d.rhat_max is None:
            problems.append("R-hat can't be computed for every parameter")
        elif not d.rhat_max < t.rhat_max:
            problems.append(f"R-hat {d.rhat_max:.3f} >= {t.rhat_max}")
        for label, value, floor in (
            ("bulk ESS", d.ess_bulk_min, t.ess_bulk_min),
            ("tail ESS", d.ess_tail_min, t.ess_tail_min),
        ):
            if value is None:
                problems.append(f"{label} can't be computed for every parameter")
            elif value < floor:
                problems.append(f"{label} {value:.0f} < {floor:.0f}")
        missed = (d.rhat_max is not None and not d.rhat_max < t.rhat_max) or any(
            v is not None and v < floor
            for v, floor in ((d.ess_bulk_min, t.ess_bulk_min), (d.ess_tail_min, t.ess_tail_min))
        )
        if missed:
            problems += worst_parameters(checked, t, labels)
    n_div = d.divergences
    if n_div is not None and n_div > t.divergences_max:
        problems.append(f"{n_div} divergent transitions")
    return d.model_copy(
        update={"converged": bool(d.converged and not problems), "problems": problems}
    )

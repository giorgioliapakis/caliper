"""Interval calibration: an explicit, labelled widening of the model's 90% intervals so they
hold the truth about 90% of the time on simulated brands like this one (D300-D305).

Not to be confused with experiment calibration (`caliper.calibration`, D202), which puts
test results into the ROI prior before the fit. This module never touches the fit: the
posterior, its estimates and its result hash are unchanged. It reads a run's raw 90%
interval for a channel's ROI or marginal ROI and returns a second, wider interval next
to it, labelled with the calibration table's version, the set it was learned on, and
the regime it used.

Why it is needed (D301): on the lab's dev worlds the raw intervals held the truth for
about half of the channels, and least often where the posterior was tightest. A tight
posterior means the data pinned the model's own answer, not the truth: confounded
spend, halo effects and saturation shapes the model doesn't assume move that answer
by a factor of several, and more data makes the interval narrower without making the
answer right. So the widening is an extra error term on the log scale, learned per
regime (how tight the raw interval is, how big the data is, whether the chains
agreed), on top of the posterior's own width:

    log interval = centre -/+ sqrt(half_width^2 + (z * tau)^2)

with `tau` (one per side when the table is asymmetric) chosen so that, on the
calibration worlds, 90% of channels are covered: a split-conformal quantile of the
smallest tau that would have covered each channel, weighting each world equally.

It degrades honestly: data outside the calibration worlds' range (more regions, weeks
or channels, a bigger fit), a regime with too few calibration worlds, or another
engine get the widest tau in the table, never a narrower one, and say so.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

#: The table's format; the table itself carries its own `version`.
FORMAT = 1
TABLE_PATH = Path(__file__).with_name("interval_calibration.json")
#: The tested-channel widening for a fit calibrated with experiments (D636, D639).
EXPERIMENT_TABLE_PATH = Path(__file__).with_name("interval_calibration_experiments.json")
#: The reason a fit calibrated with experiments by the product rule is outside the base
#: table. `calibrate` lifts it for a named channel's ROI when the fit records which channels
#: were tested (`Features.tested`): a tested channel gets the experiment table's widening, an
#: untested one the base table's, as if the fit had no test (D639). Everything else (marginal
#: ROI, a channel not named) keeps it, so the widest widening.
EXPERIMENT_REASON = "calibrated with experiments; no calibration fit had tests"
Z90 = 1.6448536269514722
LEVEL = 0.9
#: Chains "agree" at max R-hat <= this (the atlas's relaxed screen, D223).
MIXED_RHAT = 1.05
#: The engine whose fits the table was learned on.
ENGINE = "caliper"
#: A regime needs this many calibration worlds; with fewer it gets the widest tau.
MIN_WORLDS = 12
#: Raw log half-width bins (the 90% interval spans exp(2 h)): tight, middling, wide, and
#: about the prior's own width (LogNormal(0.2, 0.9): h = 1.48).
WIDTH_EDGES = (0.25, 0.5, 1.0)
#: Fit size (regions x weeks x channels) bins.
SIZE_EDGES = (5_000,)

METRICS = ("roi", "mroi")


@dataclass(frozen=True)
class Features:
    """What Caliper knows about a fit before any truth: the data's shape, how the chains
    did, which engine. (The raw interval's width comes with the interval.)"""

    n_geos: int | None
    n_weeks: int | None
    n_channels: int | None
    rhat_max: float | None
    engine: str = ENGINE
    #: What about the fit's configuration the calibration worlds didn't have (daily grain,
    #: custom priors, experiment calibration, another sampler...): each one means the
    #: widest tau. Empty when the configuration matches (`unsupported_config`).
    unsupported: tuple[str, ...] = ()
    #: The channels a geo test calibrated by the product rule on the default ROI prior
    #: (`tested_channels`): the ones the experiment table covers (D639).
    tested: tuple[str, ...] = ()

    @property
    def size(self) -> int | None:
        if self.n_geos is None or self.n_weeks is None or self.n_channels is None:
            return None
        return self.n_geos * self.n_weeks * self.n_channels


@dataclass(frozen=True)
class CalibratedInterval:
    ci_low: float
    ci_high: float
    ci_level: float
    regime: str
    tau_low: float
    tau_high: float
    in_range: bool
    note: str
    version: str

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def _bin(x: float, edges: tuple[float, ...], fmt) -> str:
    for e in edges:
        if x < e:
            return f"<{fmt(e)}"
    return f">={fmt(edges[-1])}"


def regime(h: float, f: Features, scheme: str) -> str:
    """The regime id of a channel's raw interval (log half-width `h`) under `scheme`:
    `global`, or `+`-joined parts of `width`, `size`, `mixed`."""
    if scheme == "global":
        return "all"
    parts = []
    dims = scheme.split("_")
    if "width" in dims:
        parts.append("h" + _bin(h, WIDTH_EDGES, lambda e: f"{e:g}"))
    if "size" in dims:
        size = f.size
        parts.append(
            "size?" if size is None else "size" + _bin(size, SIZE_EDGES, lambda e: f"{e / 1000:g}k")
        )
    if "mixed" in dims:
        parts.append("mixed" if f.rhat_max is not None and f.rhat_max <= MIXED_RHAT else "unmixed")
    return "|".join(parts)


def _log_parts(lo: float, hi: float) -> tuple[float, float] | None:
    if not (lo > 0 and hi > 0 and math.isfinite(lo) and math.isfinite(hi) and hi >= lo):
        return None
    a, b = math.log(lo), math.log(hi)
    return (a + b) / 2, (b - a) / 2


def needed_tau(lo: float, hi: float, truth: float) -> tuple[float, float]:
    """The smallest (tau_low, tau_high) that would make the widened interval hold `truth`:
    only the side the truth fell on needs any."""
    c, h = _log_parts(lo, hi)
    e = math.log(truth) - c
    t = math.sqrt(max(0.0, e * e - h * h)) / Z90
    return (t, 0.0) if e < 0 else (0.0, t)


def _wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Plain weighted quantile: the smallest x with weighted share <= x of at least q."""
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    i = int(np.searchsorted(cw, q - 1e-12))
    return float(x[min(i, len(x) - 1)])


def _conformal_quantile(x: np.ndarray, w: np.ndarray, q: float, w_test: float) -> float | None:
    """Weighted split-conformal quantile (cover-2): the calibration scores carry mass
    w_i / (sum w + w_test) and the new channel's unknown score the rest, at +inf. Worlds
    are the exchangeable units (each world's channels share weight 1), so w_test is the
    largest mass any one calibration world has in this regime: what a new world would
    carry here, bounded by the worlds seen (`_world_mass`).
    None when q is out of reach (too few calibration worlds): the caller falls back to
    the widest tau instead of clipping to the largest score, which under-covers."""
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w) / (w.sum() + w_test)
    i = int(np.searchsorted(cw, q - 1e-12))
    return None if i >= len(x) else float(x[i])


def _world_mass(w: np.ndarray, worlds: np.ndarray) -> float:
    """The largest total weight any one world has among these channels."""
    _, inv = np.unique(worlds, return_inverse=True)
    return float(np.bincount(inv, weights=w).max())


def _two_sided(
    need: np.ndarray, w: np.ndarray, target: float, w_test: float
) -> tuple[float, float] | None:
    """Per-side taus at a common per-side level, the lowest (from 1 - (1 - target) / 2, the
    plain 95% per side, down to the target itself) whose joint conformal coverage still
    reaches `target`: equal-tailed when misses fall on both sides, narrower when they
    mostly fall on one. None when even the 95% per side is out of reach."""
    den = float(w.sum()) + w_test
    best = None
    for q in np.linspace(1 - (1 - target) / 2, target, 41):
        tl = _conformal_quantile(need[:, 0], w, q, w_test)
        th = _conformal_quantile(need[:, 1], w, q, w_test)
        if tl is None or th is None:
            break
        cov = np.sum(w * ((need[:, 0] <= tl) & (need[:, 1] <= th))) / den
        if cov >= target - 1e-12:
            best = (tl, th)
        else:
            break
    return best


def _taus(
    need: np.ndarray,
    w: np.ndarray,
    worlds: np.ndarray,
    level: float,
    asymmetric: bool,
    equal_tailed: bool,
) -> tuple[float, float] | None:
    """(tau_low, tau_high) for one set of calibration channels, or None when the conformal
    quantile is out of reach."""
    w_test = _world_mass(w, worlds)
    if asymmetric and equal_tailed:
        # each side on its own: the truth falls below the interval for at most
        # (1 - level) / 2 of channels, and above it for at most as many
        tail = 1 - (1 - level) / 2
        tl = _conformal_quantile(need[:, 0], w, tail, w_test)
        th = _conformal_quantile(need[:, 1], w, tail, w_test)
        return None if tl is None or th is None else (tl, th)
    if asymmetric:
        return _two_sided(need, w, level, w_test)
    t = _conformal_quantile(need.max(axis=1), w, level, w_test)
    return None if t is None else (t, t)


def fit_table(
    rows,
    *,
    scheme: str,
    asymmetric: bool,
    metric: str,
    equal_tailed: bool = True,
    calibration_set: dict[str, Any],
    level: float = LEVEL,
) -> dict[str, Any]:
    """Learn tau per regime from calibration rows (a DataFrame with `lo`, `hi`, `truth`,
    `world_id` and `features`). Each world counts once (its channels share weight 1), and
    the quantile is the weighted split-conformal one (`_conformal_quantile`). A regime
    with fewer than MIN_WORLDS worlds, or whose quantile is out of reach, gets the widest
    tau: the largest of every regime's and the pooled calibration set's own."""
    lo = rows["lo"].to_numpy(float)
    hi = rows["hi"].to_numpy(float)
    truth = rows["truth"].to_numpy(float)
    worlds = rows["world_id"].to_numpy()
    feats = list(rows["features"])
    need = np.array([needed_tau(a, b, t) for a, b, t in zip(lo, hi, truth, strict=True)])
    hs = np.array([_log_parts(a, b)[1] for a, b in zip(lo, hi, strict=True)])
    reg = np.array([regime(h, f, scheme) for h, f in zip(hs, feats, strict=True)])
    _, inv, counts = np.unique(worlds, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    out_regimes = {}
    for r in sorted(set(reg)):
        m = reg == r
        nw = len(set(worlds[m]))
        covered = (need[m] == 0).all(axis=1)
        entry: dict[str, Any] = {
            "worlds": nw,
            "channels": int(m.sum()),
            "world_mass": float(w[m].sum()),
            "raw_coverage": float(np.sum(w[m] * covered) / np.sum(w[m])),
        }
        if nw < MIN_WORLDS:
            entry["status"] = f"too few calibration worlds ({nw} < {MIN_WORLDS}): widest tau"
            out_regimes[r] = entry
            continue
        taus = _taus(need[m], w[m], worlds[m], level, asymmetric, equal_tailed)
        if taus is None:
            entry["status"] = (
                f"too few calibration worlds ({nw}, mass {w[m].sum():.1f}) for the conformal "
                "quantile: widest tau"
            )
            out_regimes[r] = entry
            continue
        entry.update(tau_low=taus[0], tau_high=taus[1], status="ok")
        out_regimes[r] = entry
    taus = [(e["tau_low"], e["tau_high"]) for e in out_regimes.values() if "tau_low" in e]
    if not taus:
        raise ValueError("no regime has enough calibration worlds")
    pooled = _taus(need, w, worlds, level, asymmetric, equal_tailed)
    if pooled is None:  # can't happen when a regime has its own quantile
        raise ValueError("too few calibration worlds for any conformal quantile")
    floor = WIDEST_TAU_FLOOR.get(metric, 0.0)
    widest = max(max(max(t) for t in taus), max(pooled), floor)
    sizes = [f.size for f in feats]
    return {
        "metric": metric,
        "scheme": scheme,
        "asymmetric": asymmetric,
        "equal_tailed": bool(asymmetric and equal_tailed),
        "level": level,
        "regimes": out_regimes,
        "widest_tau": widest,
        # the policy travels with the table: archived tables (cover-1 to cover-3) have no
        # floor and keep the scoring they were frozen with (D392)
        "widest_tau_floor": floor,
        "range": {
            "n_geos": [int(min(f.n_geos for f in feats)), int(max(f.n_geos for f in feats))],
            "n_weeks": [int(min(f.n_weeks for f in feats)), int(max(f.n_weeks for f in feats))],
            "n_channels": [
                int(min(f.n_channels for f in feats)),
                int(max(f.n_channels for f in feats)),
            ],
            "fit_size": [int(min(sizes)), int(max(sizes))],
        },
        "calibration_set": calibration_set,
    }


#: The table version `fit_table` + `write_table` make now (cover-1 clipped its quantile;
#: cover-3.1 is cover-3 with the widest tau floored, D390). cover-4, cover-3.1's method
#: refitted on the exam rehearsal's dev worlds against the finite-window truth, failed its
#: registered holdout and isn't shipped (archived in bench/coverage/tables, D629); cover-5
#: is the second refit, with every business model's core coverage in its CV rule (D632).
VERSION = "cover-5"

#: What a table's truth is, when it declares one (`write_table(estimand=...)`): the
#: finite-window counterfactual ROI is the revenue a channel's spend in the fitted window
#: caused (that spend set to zero, everything else held), summed over the window, over
#: that spend (the final exam's truth, D607). Tables before cover-4 declare none (theirs
#: was the lab's lifetime business ROI; the shipped cover-3.1 is one).
FINITE_WINDOW = "finite_window_counterfactual"

#: The widest tau, per metric, may never fall below cover-2's (rounded up), the widest
#: master shipped: a run outside what the table covers (another configuration, another
#: engine, another shape) gets at least the widening it got before (D390). A table learned
#: on a better-specified model needs less widening in range, not out of it. `fit_table`
#: writes it into every table it makes (`widest_tau_floor`) and `widen` reads it from
#: there, so an archived table rescored keeps its frozen policy (D392).
WIDEST_TAU_FLOOR = {"roi": 3.481, "mroi": 3.689}


def table_body(
    tables: dict[str, dict], version: str = "", estimand: str | None = None
) -> dict[str, Any]:
    """The table file's body: `tables` per metric, the method, the engine and, when given,
    the truth the table was fitted against (`estimand`, e.g. `FINITE_WINDOW`)."""
    body = {
        "format": FORMAT,
        "version": version or VERSION,
        "method": (
            "Split-conformal widening on the log scale: interval = centre -/+ "
            "sqrt(half_width^2 + (1.645 tau)^2), tau per regime (one per side when "
            "asymmetric, 95% per side when equal-tailed), the weighted split-conformal "
            "quantile of the tau each calibration channel needed, each world weighted "
            "equally. Outside the calibration range or configuration, in a regime with "
            "too few worlds, or for another engine: the widest tau on both sides."
        ),
        "engine": ENGINE,
        "metrics": tables,
    }
    if estimand is not None:
        body["estimand"] = estimand
    return body


def table_bytes(body: dict[str, Any]) -> bytes:
    """The bytes `write_table` writes for `body` (what a pin's `table_sha256` hashes)."""
    return (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()


def write_table(
    tables: dict[str, dict],
    path: Path = TABLE_PATH,
    version: str = "",
    estimand: str | None = None,
) -> None:
    path.write_bytes(table_bytes(table_body(tables, version, estimand)))


_CACHE: dict[str, Any] = {}


def load_table(path: Path = TABLE_PATH) -> dict[str, Any] | None:
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = json.loads(path.read_text()) if path.exists() else None
    return _CACHE[key]


def _in_range(f: Features, rng: dict[str, list[int]]) -> list[str]:
    """What, if anything, puts this fit outside the calibration worlds' range."""
    if f.size is None:
        return ["the run doesn't record its data's shape (fitted before D303)"]
    out = []
    for name, v in (
        ("regions", f.n_geos),
        ("weeks", f.n_weeks),
        ("channels", f.n_channels),
        ("regions x weeks x channels", f.size),
    ):
        key = {
            "regions": "n_geos",
            "weeks": "n_weeks",
            "channels": "n_channels",
            "regions x weeks x channels": "fit_size",
        }[name]
        lo, hi = rng[key]
        if v is None:
            continue
        if v > hi:
            out.append(f"more {name} ({v:,}) than any calibration world ({hi:,})")
        elif v < lo:
            out.append(f"fewer {name} ({v:,}) than any calibration world ({lo:,})")
    return out


def widen(
    lo: float,
    hi: float,
    f: Features,
    table: dict[str, Any],
    version: str = "",
    tested: dict[str, Any] | None = None,
) -> CalibratedInterval | None:
    """The calibrated interval for one raw 90% interval (None when it can't be: a raw
    bound at or below zero, or not finite). `tested`: the experiment table, for a channel a
    geo test calibrated (D639): its one global widening replaces the base table's regime,
    while the base table's range, configuration and engine rules still apply (outside
    them, the widest widening)."""
    parts = _log_parts(lo, hi)
    if parts is None:
        return None
    c, h = parts
    if tested is not None:
        r = "tested"
        entry = {k: tested[k] for k in ("tau_low", "tau_high", "worlds", "raw_coverage")}
    else:
        r = regime(h, f, table["scheme"])
        entry = table["regimes"].get(r)
    why = _in_range(f, table["range"]) + list(f.unsupported)
    if f.engine != table.get("engine", ENGINE):
        why.append(f"fitted by the {f.engine} engine; the table was learned on Caliper's")
    if entry is None:
        why.append(f"no calibration worlds in regime {r}")
    elif "tau_low" not in entry:
        why.append(entry["status"])
    if why:
        tl = th = max(float(table["widest_tau"]), float(table.get("widest_tau_floor", 0.0)))
        note = "Outside what the calibration covers, so the widest widening: " + "; ".join(why)
    elif tested is not None:
        tl, th = float(entry["tau_low"]), float(entry["tau_high"])
        note = (
            f"This channel's ROI was calibrated with a geo test. On {entry['worlds']} "
            f"simulated brands with a clean test on a channel, its raw 90% interval held the "
            f"truth for {entry['raw_coverage']:.0%} of tested channels; this one is widened "
            f"to hold it for 90%. Simulated tests are cleaner than real ones."
        )
    else:
        tl, th = float(entry["tau_low"]), float(entry["tau_high"])
        note = (
            f"On {entry['worlds']} simulated brands in this regime the raw 90% intervals held "
            f"the truth for {entry['raw_coverage']:.0%} of channels; this one is widened to "
            f"hold it for 90%."
        )
    lo2 = math.exp(c - math.sqrt(h * h + (Z90 * tl) ** 2))
    hi2 = math.exp(c + math.sqrt(h * h + (Z90 * th) ** 2))
    return CalibratedInterval(
        ci_low=lo2,
        ci_high=hi2,
        ci_level=table.get("level", LEVEL),
        regime=r,
        tau_low=tl,
        tau_high=th,
        in_range=not why,
        note=note,
        version=version,
    )


def experiment_table(path: Path = EXPERIMENT_TABLE_PATH) -> dict[str, Any] | None:
    return load_table(path)


def calibrate(
    metric: str,
    ci_low: float | None,
    ci_high: float | None,
    ci_level: float | None,
    f: Features,
    path: Path = TABLE_PATH,
    channel: str | None = None,
    experiment_path: Path = EXPERIMENT_TABLE_PATH,
) -> CalibratedInterval | None:
    """The calibrated interval for a stored estimate, or None: no table, a metric the table
    doesn't cover, an interval that isn't 90%, or one that can't be put on the log scale.

    A fit calibrated with experiments (D639): for a named `channel`'s ROI, a tested channel
    gets the experiment table's widening and an untested one the base table's, as if the fit
    had no test; marginal ROI, an unnamed channel, or an experiment table made for another
    base table or prior keep the widest widening."""
    body = load_table(path)
    if body is None or metric not in body["metrics"] or ci_low is None or ci_high is None:
        return None
    if ci_level is not None and abs(ci_level - LEVEL) > 1e-9:
        return None
    version = body["version"]
    tested = None
    if EXPERIMENT_REASON in f.unsupported and f.tested and channel is not None:
        exp = experiment_table(experiment_path)
        if (
            exp is not None
            and exp.get("format") == FORMAT
            and exp.get("metric") == metric
            and exp.get("base_table") == body["version"]
        ):
            f = replace(f, unsupported=tuple(u for u in f.unsupported if u != EXPERIMENT_REASON))
            version = f"{body['version']}+{exp['version']}"
            if channel in f.tested:
                tested = exp
    iv = widen(ci_low, ci_high, f, body["metrics"][metric], version=version, tested=tested)
    if iv is not None and tested is None and version != body["version"]:
        iv = replace(
            iv,
            note=iv.note + " This fit was calibrated with a test on another channel; this "
            "channel is widened as if the fit had no test.",
        )
    return iv


def provenance(path: Path = TABLE_PATH) -> dict[str, Any] | None:
    """The table's version, method and calibration set, for outputs to cite."""
    body = load_table(path)
    if body is None:
        return None
    # the ROI table's (the one every claim cites); a table without one, its first metric's
    first = body["metrics"].get("roi") or next(iter(body["metrics"].values()))
    return {
        "version": body["version"],
        "method": body["method"],
        "engine": body["engine"],
        "estimand": body.get("estimand"),
        "calibration_set": first["calibration_set"],
        "scheme": first["scheme"],
        "asymmetric": first["asymmetric"],
    }


__all__ = [
    "EXPERIMENT_REASON",
    "LEVEL",
    "OPTIMISTIC",
    "MIXED_RHAT",
    "CalibratedInterval",
    "Features",
    "calibrate",
    "calibrated_block",
    "experiment_table",
    "features_for_run",
    "unsupported_config",
    "fit_table",
    "load_table",
    "needed_tau",
    "provenance",
    "regime",
    "table_body",
    "table_bytes",
    "tested_channels",
    "widen",
    "write_table",
]


#: The configuration every calibration fit had (the lab's `mmm` arm, `loop._spec`). A fit
#: that differs in any of these isn't one the table has evidence for.
CALIBRATED_CONFIG = {
    "time_grain": "week",
    "adstock": "geometric",
    "saturation": "hill",
    "seasonality": "knots",
    "likelihood": (None, "normal"),
    "sampler": {"chains": 4, "warmup": 1000, "draws": 1000},
    "max_lag": 8,
    #: one knot per this many weeks (`loop._spec`: max(1, n_weeks // 4)), give or take one
    "knot_spacing_weeks": 4,
    #: each region scaled by its mean KPI, not its population (cover-3, D381, D386). The
    #: target acceptance isn't checked: on dev it moved no interval (D384).
    "geo_scale": "kpi",
}


def unsupported_config(
    spec: dict[str, Any] | None, params: dict[str, Any], n_weeks: int | None = None
) -> list[str]:
    """Why a recorded fit's configuration is outside the calibration set's (empty when it
    matches): every reason means the widest tau. A run that doesn't record its spec is
    unknown, so it is outside too."""
    if not spec:
        return ["the run doesn't record its model spec"]
    cfg = CALIBRATED_CONFIG
    out = []
    if spec.get("time_grain", "week") != cfg["time_grain"]:
        out.append(f"fitted on {spec.get('time_grain')} data; calibration fits were weekly")
    chans = spec.get("channels") or []
    tested = set(tested_channels(spec, window_days(spec, params, n_weeks)))
    if any(c.get("roi_prior") and c.get("name") not in tested for c in chans):
        out.append("custom ROI priors; calibration fits used the default prior")
    if params.get("calibration") or any(c.get("calibration") for c in chans):
        if all(c.get("name") in tested for c in chans if c.get("calibration")):
            out.append(EXPERIMENT_REASON)
        else:
            out.append(
                "calibrated with experiments other than by the product's rule (D258) on the "
                "default ROI prior over the whole fitted window; no calibration fit had that"
            )
    if any(c.get("exposure_column") for c in chans):
        out.append("fitted on exposure; calibration fits used spend")
    fams = {((c.get("adstock") or {}).get("family") or cfg["adstock"]) for c in chans}
    if fams - {cfg["adstock"]}:
        out.append(
            f"adstock {', '.join(sorted(fams - {cfg['adstock']}))}; calibration used geometric"
        )
    sats = {((c.get("saturation") or {}).get("family") or cfg["saturation"]) for c in chans}
    if sats - {cfg["saturation"]}:
        out.append(
            f"saturation {', '.join(sorted(sats - {cfg['saturation']}))}; calibration used hill"
        )
    lags = {int((c.get("adstock") or {}).get("max_lag", cfg["max_lag"])) for c in chans}
    if lags - {cfg["max_lag"]}:
        got = ", ".join(str(x) for x in sorted(lags))
        out.append(f"adstock max lag {got}; calibration used {cfg['max_lag']} weeks")
    if spec.get("seasonality", cfg["seasonality"]) == "knots":
        knots = spec.get("knots")
        want = None if n_weeks is None else max(1, n_weeks // cfg["knot_spacing_weeks"])
        if knots is None or want is None or abs(int(knots) - want) > 1:
            got = "one per period" if knots is None else str(knots)
            exp = "?" if want is None else str(want)
            out.append(
                f"{got} knots; calibration used one per {cfg['knot_spacing_weeks']} weeks "
                f"({exp} here)"
            )
    if spec.get("seasonality", cfg["seasonality"]) != cfg["seasonality"]:
        out.append(f"seasonality {spec.get('seasonality')}; calibration used knots")
    if spec.get("likelihood") not in cfg["likelihood"]:
        out.append(f"{spec.get('likelihood')} likelihood; calibration used normal")
    smp = spec.get("sampler") or {}
    want = cfg["sampler"]
    if any(smp.get(k, want[k]) != want[k] for k in want):
        got = " x ".join(str(smp.get(k, want[k])) for k in want)
        out.append(f"sampler {got} (chains x warmup x draws); calibration used 4 x 1000 x 1000")
    if (spec.get("geo_scale") or "population") != cfg["geo_scale"]:
        out.append(
            f"regions scaled by {spec.get('geo_scale') or 'population'}; calibration fits "
            f"scaled them by mean KPI (geo_scale {cfg['geo_scale']!r})"
        )
    if ((spec.get("holdout") or {}).get("last_n_periods") or 0) > 0:
        out.append("a holdout; calibration fits used the whole history")
    return out


#: A tested channel's calibration periods must span at least this share of the fitted days:
#: the experiment table was learned on tests whose ROI was dated to the whole fitted window
#: (D250, D636). A test dated to its own few weeks constrains the window's ROI far less, a
#: case no study measured, so it keeps the widest widening (D639).
WINDOW_SHARE = 0.9


def _period_days(p: dict[str, Any]) -> int:
    from datetime import date

    try:
        return (date.fromisoformat(str(p["end"])) - date.fromisoformat(str(p["start"]))).days + 1
    except (KeyError, TypeError, ValueError):
        return 0


def tested_channels(spec: dict[str, Any] | None, n_days: int | None) -> list[str]:
    """The channels whose ROI prior is the default prior times a geo test's likelihood (the
    product rule, D258) over (nearly) the whole fitted window of `n_days` days: what the
    experiment table was learned on (D636, D639). A channel calibrated by Meridian's rule,
    on a custom prior, or over only part of the window isn't one; nor is any when the
    window's length is unknown. The spec is what the engine fitted."""
    if not spec or not n_days:
        return []
    base = (experiment_table() or {}).get("base_prior") or {}
    out = []
    for c in spec.get("channels") or []:
        cal, prior = c.get("calibration"), c.get("roi_prior") or {}
        if not cal or cal.get("prior_rule") != "product":
            continue
        days = sum(_period_days(p) for p in cal.get("periods") or [])
        if days < WINDOW_SHARE * n_days:
            continue
        if (prior.get("family") or "lognormal") != base.get("family", "lognormal"):
            continue
        if prior.get("mu") != base.get("mu") or prior.get("sigma") != base.get("sigma"):
            continue
        out.append(c["name"])
    return out


def window_days(
    spec: dict[str, Any] | None, params: dict[str, Any] | None, n_weeks: int | None
) -> int | None:
    """The fitted window's length in days: the recorded shape's periods (a day each on
    daily data), else `n_weeks` weeks."""
    shape = (params or {}).get("data_shape") or {}
    periods = shape.get("periods")
    if periods is not None:
        return int(periods) * (1 if shape.get("time_grain") == "day" else 7)
    return None if n_weeks is None else int(n_weeks) * 7


def features_for_run(manifest: dict[str, Any], diagnostics: dict[str, Any] | None) -> Features:
    """A recorded fit's features: its data's shape (`params.data_shape`, D303), its max
    R-hat, its engine and whether its configuration is one the table covers. Older runs
    don't record the shape, so they get the widest tau."""
    params = manifest.get("params") or {}
    shape = params.get("data_shape") or {}
    periods = shape.get("periods")
    weeks = None
    if periods is not None:
        weeks = int(periods) // 7 if shape.get("time_grain") == "day" else int(periods)
    return Features(
        n_geos=shape.get("geos"),
        n_weeks=weeks,
        n_channels=shape.get("channels"),
        rhat_max=(diagnostics or {}).get("rhat_max"),
        engine=(manifest.get("engine") or {}).get("name", ""),
        unsupported=tuple(unsupported_config(manifest.get("spec"), params, weeks)),
        tested=tuple(tested_channels(manifest.get("spec"), window_days(None, params, weeks))),
    )


def calibrated_block(
    metric: str,
    ci_low: float | None,
    ci_high: float | None,
    ci_level: float | None,
    f: Features,
    converged: bool | None,
    path: Path = TABLE_PATH,
    channel: str | None = None,
) -> dict[str, Any] | None:
    """What every surface shows next to the raw interval: the calibrated 90% interval,
    whether it clears break-even (the D191 rule applied to it), and its provenance.
    None when the metric isn't calibrated (no table, not ROI or marginal ROI...).
    `channel`: whose estimate this is; a fit calibrated with experiments needs it (D639)."""
    from caliper import claims

    iv = calibrate(metric, ci_low, ci_high, ci_level, f, path, channel=channel)
    if iv is None:
        return None
    ready = claims.decision_ready(metric, iv.ci_low, iv.ci_high, converged, iv.ci_level)
    return {
        "ci_low": iv.ci_low,
        "ci_high": iv.ci_high,
        "ci_level": iv.ci_level,
        "decision_ready": ready,
        "decision_ready_reason": claims.reason(
            metric, iv.ci_low, iv.ci_high, converged, iv.ci_level
        ).replace("interval", "calibrated interval", 1),
        "label": "calibrated 90% interval (interval calibration, not the posterior)",
        "version": iv.version,
        "regime": iv.regime,
        "in_range": iv.in_range,
        "tau_low": iv.tau_low,
        "tau_high": iv.tau_high,
        "note": iv.note,
    }


#: The caveat when the raw interval clears break-even and the calibrated one doesn't.
OPTIMISTIC = (
    "The model's own 90% interval clears break-even, but the calibrated one doesn't: on "
    "simulated brands like this one, intervals this narrow held the truth far less than "
    "90% of the time. Treat the call as unproven until a test confirms it."
)

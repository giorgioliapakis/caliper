"""Model setups fitted on brand twins and scored against their truth (item 5d step 2, D681).

A twin (`twin_config`) is simulated, exported through the data contract and loaded as a
brand's data is (`caliper_sim.lab.loop._load`: the product's validator and `to_dataset`),
then fitted by the Caliper engine under each candidate setup and scored per channel
against the twin's known return over the same fitted window (the lab's estimand: the KPI
the channel caused over the window over its spend there, `loop._truth`).

Setups are the ones the report can run today (a setup the product can't fit can't be
chosen for the brand, so the funnel halo arm, a bench prototype awaiting the owner's port
decision, and PyMC prototypes are not here):

- `report`: what `caliper report` fits when given no spec (the calibrated configuration,
  `caliper.brand_report.spec.default_spec`; the lab's `loop._spec` with regions scaled by
  their mean KPI). Its shown interval is the interval-calibration table's (`widen`).
- `population`: the same with regions scaled by population (the lab's original `mmm`
  arm, before cover-3, D381). Outside the table's configuration: widest widening shown.
- `prior_low`: `report` with every channel's ROI prior moved down one of its own log
  SDs (D667's sceptic's prior, `caliper.trust.checks.prior_spec`). Widest widening shown.

As the report does (D644), a fit that misses convergence is refitted once on the next
seed and the second fit is kept. Each (twin, setup) is one JSON record, written as soon as
it is done, so a long run resumes where it stopped.

Scores per channel: the point estimate (posterior mean, the product's) and posterior
median, the raw 90% interval and the shown one, `log_err` = log(mean / truth) (signed:
below zero is under-credit), and whether each interval holds the truth. `summarise` pools
them per setup (median absolute log error, coverage, median width, convergence) and per
channel (median signed error: which channels the setup tends to under- or over-rate on
brands like this one). Nothing is chosen here: the rule that picks a setup, and how far its
twins' numbers can be trusted for the brand, are step 3's (dev) and step 4's (pre-registered).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from caliper_sim.twin.build import Twin
from caliper_sim.twin.shape import BrandShape

SCORE_VERSION = 1


@dataclass(frozen=True)
class Setup:
    name: str
    description: str
    geo_scale: str = "kpi"
    prior_low: bool = False


SETUPS: dict[str, Setup] = {
    s.name: s
    for s in (
        Setup("report", "the report's default (calibrated configuration)"),
        Setup(
            "population",
            "the report's default with regions scaled by population, not mean KPI",
            geo_scale="population",
        ),
        Setup(
            "prior_low",
            "the report's default with every ROI prior moved down one log SD (D667)",
            prior_low=True,
        ),
    )
}


def sends_promo_calendar(shape: BrandShape) -> bool:
    """Whether the twin sends its promotion calendar as a control: when the brand sends
    one (a control named like a promotion), so the twin's fit sees what the brand's does."""
    return any("promo" in c.lower() for c in shape.controls)


@dataclass
class Prepared:
    """A twin simulated and loaded as a brand's data, with its truth."""

    twin: Twin
    ds: Any  # caliper.engines.MMMDataset
    truth: dict[str, dict[str, Any]]  # channel -> {"roi", "business_roi", "spend", "contribution"}
    fixes: list[str]
    promo_control: bool


def prepare(twin: Twin, shape: BrandShape) -> Prepared:
    """Simulate the twin, export and load it as the product loads a brand's data, and
    read each channel's true return over the loaded window."""
    from caliper_sim.lab import loop
    from caliper_sim.worlds import simulate

    world = simulate(twin.config)
    promo = sends_promo_calendar(shape)
    ds, _kpi, fixes = loop._load(world, promo_control=promo)
    n = len(ds.dates)
    if n != shape.n_days:
        raise RuntimeError(f"loaded {n} days from a twin of a {shape.n_days}-day brand")
    # The weekly fit sees whole weeks only (`conform` drops the trailing n % 7 days), so
    # the truth is over those weeks too.
    hist = loop._history(world, 7 * (n // 7))
    tr = loop._truth(hist, world, ds.revenue_per_kpi)
    truth = {
        c: {
            "roi": v["roi"],
            "business_roi": (tr["business"].get(c) or {}).get("roi"),
            "spend": v["spend"],
            "contribution": v["contribution"],
        }
        for c, v in tr["estimand"].items()
    }
    return Prepared(twin=twin, ds=ds, truth=truth, fixes=fixes, promo_control=promo)


def spec_for(prep: Prepared, setup: Setup, seed: int, sampler: tuple[int, int, int] | None = None):
    """(spec, conformed data) for one setup, or raise with the engine's reason. `sampler`
    (chains, warmup, draws) overrides the calibrated 4 x 1000 x 1000 (tests only: the
    shown interval is then the widest widening, as the product would show it)."""
    from caliper.engines.caliper_rust import ENGINE
    from caliper.engines.checks import conform
    from caliper.trust.checks import prior_spec
    from caliper_sim.lab import loop
    from caliper_sim.lab.settings import DEFAULT

    spec = loop._spec(prep.ds, DEFAULT, seed).model_copy(update={"geo_scale": setup.geo_scale})
    # As `default_spec`: a channel with no spend in the load is left out (the engine
    # refuses an all-zero channel; the report fits without it).
    spent = {c for j, c in enumerate(prep.ds.channels) if float(prep.ds.spend[:, :, j].sum()) > 0}
    spec = spec.model_copy(update={"channels": [c for c in spec.channels if c.name in spent]})
    if sampler is not None:
        c, w, d = sampler
        spec = spec.model_copy(
            update={
                "sampler": spec.sampler.model_copy(update={"chains": c, "warmup": w, "draws": d})
            }
        )
    if setup.prior_low:
        spec, _ = prior_spec(spec)
    wk, _ = conform(spec, prep.ds)
    ENGINE.validate(spec, wk)
    return spec, wk


def _shown(
    spec, wk, rhat: float | None, lo: float, hi: float, level: float
) -> tuple[float, float] | None:
    """The interval the report would show for a raw 90% ROI interval: the interval
    calibration table's, widest widening outside its configuration."""
    from caliper import interval_calibration as ic

    n_weeks = len(wk.dates) if spec.time_grain == "week" else len(wk.dates) // 7
    f = ic.Features(
        n_geos=len(wk.geos),
        n_weeks=n_weeks,
        n_channels=len(wk.channels),
        rhat_max=rhat,
        unsupported=tuple(ic.unsupported_config(spec.model_dump(mode="json"), {}, n_weeks)),
    )
    iv = ic.calibrate("roi", lo, hi, level, f)
    return None if iv is None else (iv.ci_low, iv.ci_high)


def fit_setup(
    prep: Prepared,
    setup: Setup,
    seed: int,
    *,
    retry: bool = True,
    sampler: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Fit one setup to a prepared twin and score it per channel (a JSON-able record)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit_setup(prep, setup, seed, retry=retry, sampler=sampler)


def _fit_setup(
    prep: Prepared,
    setup: Setup,
    seed: int,
    *,
    retry: bool,
    sampler: tuple[int, int, int] | None,
) -> dict[str, Any]:
    from caliper.engines.caliper_rust import ENGINE

    rec: dict[str, Any] = {
        "score_version": SCORE_VERSION,
        "twin": prep.twin.index,
        "setup": setup.name,
        "status": "ok",
        "promo_control": prep.promo_control,
        "data_fixes": prep.fixes,
    }
    try:
        spec, wk = spec_for(prep, setup, seed, sampler)
    except Exception as exc:  # noqa: BLE001
        rec.update(status="refused", reason=f"{type(exc).__name__}: {exc}"[:400])
        return rec
    fits, f = [], None
    for attempt in range(2 if retry else 1):
        sp = spec.model_copy(
            update={"sampler": spec.sampler.model_copy(update={"seed": seed + attempt})}
        )
        t0 = time.perf_counter()
        f = ENGINE.fit(sp, wk)
        d = f.diagnostics
        fits.append(
            {
                "seed": seed + attempt,
                "seconds": round(time.perf_counter() - t0, 1),
                "converged": bool(d.converged),
                "rhat_max": d.rhat_max,
                "ess_bulk_min": d.ess_bulk_min,
            }
        )
        spec = sp
        if d.converged:
            break
    assert f is not None
    rec["fits"] = fits
    rec["converged"] = fits[-1]["converged"]
    rec["shape"] = [len(wk.geos), len(wk.dates), len(wk.channels)]
    rec["controls"] = list(spec.controls)
    draws = np.asarray(f.draws["roi"], float)
    draws = draws.reshape(-1, draws.shape[-1])
    est = {e.channel: e for e in f.estimates if e.metric == "roi"}
    rows = [
        {"channel": c, "truth": (prep.truth.get(c) or {}).get("roi"), "scored": False,
         "reason": "no spend in the load"}
        for c in prep.ds.channels
        if c not in {ch.name for ch in spec.channels}
    ]  # fmt: skip
    for j, c in enumerate(ch.name for ch in spec.channels):
        t = (prep.truth.get(c) or {}).get("roi")
        e = est.get(c)
        if e is None or t is None or not t > 0:
            rows.append(
                {"channel": c, "truth": t, "scored": False, "reason": "no truth or estimate"}
            )
            continue
        shown = _shown(spec, wk, fits[-1]["rhat_max"], e.ci_low, e.ci_high, e.ci_level)
        mean, med = float(e.estimate), float(np.median(draws[:, j]))
        rows.append(
            {
                "channel": c,
                "type": prep.twin.types.get(c),
                "scored": True,
                "truth": t,
                "business_roi": (prep.truth.get(c) or {}).get("business_roi"),
                "spend": (prep.truth.get(c) or {}).get("spend"),
                "mean": mean,
                "median": med,
                "lo": e.ci_low,
                "hi": e.ci_high,
                "shown_lo": None if shown is None else shown[0],
                "shown_hi": None if shown is None else shown[1],
                "log_err": math.log(mean / t) if mean > 0 else None,
                "covered": bool(e.ci_low <= t <= e.ci_high),
                "shown_covered": None if shown is None else bool(shown[0] <= t <= shown[1]),
            }
        )
    rec["channels"] = rows
    # Total media credit against the truth's (D656: narrow over-estimates come with too
    # much media credit in total) and against the whole KPI (over 1: a negative baseline).
    contrib = {e.channel: e.estimate for e in f.estimates if e.metric == "contribution"}
    est_total = sum(contrib.get(c, 0.0) for c in (ch.name for ch in spec.channels))
    true_total = sum(v.get("contribution") or 0.0 for v in prep.truth.values())
    # the KPI the fit saw (whole weeks, observed cells); the truth's contributions cover
    # every cell of those weeks, so KPI outages push `media_share_true` up a little
    kpi_total = float(np.nansum(np.asarray(wk.kpi, float)))
    rec["media_credit"] = est_total / true_total if true_total > 0 else None
    rec["media_share_est"] = est_total / kpi_total if kpi_total > 0 else None
    rec["media_share_true"] = true_total / kpi_total if kpi_total > 0 else None
    return rec


def record_path(workdir: Path, index: int, setup: str) -> Path:
    return workdir / "records" / f"twin{index:03d}_{setup}.json"


def record_key(
    twin: Twin, seed: int, retry: bool, sampler: tuple[int, int, int] | None
) -> dict[str, Any]:
    """What a stored record must match to be reused: the twin's world (so another salt,
    dataset or calibration is refitted), the seed, retry rule and sampler, the version."""
    return {
        "score_version": SCORE_VERSION,
        "world_hash": twin.config.world_hash(),
        "seed": seed,
        "retry": retry,
        "sampler": None if sampler is None else list(sampler),
    }


def _stored(p: Path, key: dict[str, Any]) -> dict[str, Any] | None:
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return rec if rec.get("key") == key else None


def run(
    twins: Iterable[Twin],
    shape: BrandShape,
    setups: Iterable[str],
    workdir: Path,
    *,
    seed: int = 1,
    retry: bool = True,
    sampler: tuple[int, int, int] | None = None,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Fit every setup on every twin, resuming from records already in `workdir`."""
    names = list(setups)
    unknown = [s for s in names if s not in SETUPS]
    if unknown:
        raise ValueError(f"unknown setup(s) {unknown}; known: {sorted(SETUPS)}")
    out = []
    for t in twins:
        key = record_key(t, seed, retry, sampler)
        stored = {s: _stored(record_path(workdir, t.index, s), key) for s in names}
        prep, why = None, None
        if any(v is None for v in stored.values()):
            try:
                prep = prepare(t, shape)
            except Exception as exc:  # noqa: BLE001 - a twin the loader refuses
                why = f"{type(exc).__name__}: {exc}"[:400]
        for s in names:
            if stored[s] is not None:
                out.append(stored[s])
                continue
            t0 = time.perf_counter()
            if prep is None:
                # not stored: a rerun tries again (the error may be the machine's)
                rec = {"twin": t.index, "setup": s, "status": "error", "reason": why, "key": key}
            else:
                try:
                    rec = fit_setup(prep, SETUPS[s], seed, retry=retry, sampler=sampler)
                except Exception as exc:  # noqa: BLE001 - an engine failure: not stored
                    rec = {"twin": t.index, "setup": s, "status": "error",
                           "reason": f"{type(exc).__name__}: {exc}"[:400]}  # fmt: skip
                rec["key"] = key
            rec["seconds"] = round(time.perf_counter() - t0, 1)
            if rec["status"] != "error":
                p = record_path(workdir, t.index, s)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec, indent=1, allow_nan=False))
            if log:
                log(f"twin {t.index} {s}: {rec['status']} in {rec['seconds']}s")
            out.append(rec)
    return out


def _med(x: list[float]) -> float | None:
    return float(np.median(x)) if x else None


def _rate(x: list[bool]) -> float | None:
    return float(np.mean(x)) if x else None


def summarise(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Per setup: twins fitted and converged, median total media credit over the truth's
    and how many fits credit media with more than the whole KPI; over scored channels, the median absolute
    and signed log error, raw and shown 90% coverage, median raw and shown width
    (high over low); per channel the same over twins."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by.setdefault(r["setup"], []).append(r)
    out: dict[str, Any] = {}
    for s, recs in by.items():
        ok = [r for r in recs if r["status"] == "ok"]
        rows = [c for r in ok for c in r["channels"] if c.get("scored")]
        per: dict[str, list[dict[str, Any]]] = {}
        for c in rows:
            per.setdefault(c["channel"], []).append(c)

        def agg(cs: list[dict[str, Any]]) -> dict[str, Any]:
            err = [c["log_err"] for c in cs if c["log_err"] is not None]
            return {
                "n": len(cs),
                "abs_log_err": _med([abs(e) for e in err]),
                "signed_log_err": _med(err),
                "coverage": _rate([c["covered"] for c in cs]),
                "shown_coverage": _rate(
                    [c["shown_covered"] for c in cs if c["shown_covered"] is not None]
                ),
                "width": _med([c["hi"] / c["lo"] for c in cs if c["lo"] > 0]),
                "shown_width": _med(
                    [c["shown_hi"] / c["shown_lo"] for c in cs if (c["shown_lo"] or 0) > 0]
                ),
            }

        out[s] = {
            "twins": len(recs),
            "fitted": len(ok),
            "converged": sum(bool(r.get("converged")) for r in ok),
            "errors": sum(r["status"] == "error" for r in recs),
            "refused": sum(r["status"] == "refused" for r in recs),
            "unscored_channels": sum(not c.get("scored") for r in ok for c in r["channels"]),
            "media_credit": _med(
                [r["media_credit"] for r in ok if r.get("media_credit") is not None]
            ),
            "media_over_kpi": sum((r.get("media_share_est") or 0) > 1 for r in ok),
            **agg(rows),
            "channels": {c: agg(cs) for c, cs in sorted(per.items())},
        }
    return out

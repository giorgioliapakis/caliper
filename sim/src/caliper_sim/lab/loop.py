"""One world unit: the whole measurement loop on one simulated brand, scored (D212).

`run_world(task, settings)` is a pure function of its inputs (every random
choice is seeded from the task), returning a JSON-able record. It never raises
for a world that fails a step: the failure is recorded (`errors`) and the
remaining steps run, because "the fit was refused" or "no test could be
designed" is itself a result the atlas reports.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
import traceback
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from caliper_sim.lab import LAB_VERSION, arms, experiments, longrun, scenarios, score
from caliper_sim.lab.grid import PROGRAMMES, WorldTask
from caliper_sim.lab.settings import Settings


def versions() -> dict[str, str]:
    """What a record depends on besides its world and settings: engine versions and the
    identity of the Python source that simulates, loads, tests and scores it. Part of
    every record's key, so a change to any of them never reuses a stale record."""
    import _caliper_engine as eng

    return {
        "lab": LAB_VERSION,
        "core": str(eng.core_version),
        "geo": str(eng.GEO_ENGINE_VERSION),
        "worlds": str(eng.WORLDS_GENERATOR_VERSION),
        "source": source_hash(),
    }


#: Python packages whose source a record depends on (relative to their package root).
SOURCE_PACKAGES = (
    "caliper_sim.lab",
    "caliper_sim.worlds",
    "caliper_sim.brands",
    "caliper.data",
    "caliper.geo",
    "caliper.screen",
    "caliper.engines",
    "caliper.contracts",
)
#: Single modules (a package here means its `__init__.py` only). The test
#: `test_source_hash_covers_the_record_path` runs a world and checks that every
#: `caliper` / `caliper_sim` module it loads is covered by one of these two lists.
SOURCE_MODULES = (
    "caliper",
    "caliper.calibration",
    "caliper.clock",
    "caliper.diagnostics",
    "caliper.manifest",
    "caliper.runs",
    "caliper_sim",
    "caliper_sim.chaos",
    "caliper_sim.export",
    "caliper_sim.geo",
)
#: Files in those packages that can't change a record (reporting, dispatch, budget).
SOURCE_IGNORE = ("atlas.py", "report.py", "runner.py", "budget.py", "modal_app.py", "commands.py")


def source_files() -> list[tuple[str, Path]]:
    """The files `source_hash` covers, as (stable name, path), sorted."""
    import importlib

    files: list[tuple[str, Path]] = []
    for name in SOURCE_PACKAGES:
        root = Path(importlib.import_module(name).__file__).parent
        for f in sorted(root.rglob("*.py")):
            if name == "caliper_sim.lab" and f.name in SOURCE_IGNORE:
                continue
            files.append((f"{name}/{f.relative_to(root).as_posix()}", f))
    for name in SOURCE_MODULES:
        files.append((name, Path(importlib.import_module(name).__file__)))
    return sorted(files)


def source_hash() -> str:
    import hashlib

    h = hashlib.sha256()
    for rel, f in source_files():
        h.update(rel.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def _history(world, n_hist: int):
    """The world as the brand sees it today: its first `n_hist` days."""
    import pyarrow.compute as pc

    from caliper_sim.worlds import TABLES, World

    cfg = world.config.model_copy(update={"n_days": n_hist})
    last = cfg.start_date + timedelta(days=n_hist - 1)
    tables = {}
    for name in TABLES:
        t = getattr(world, name)
        if t.num_rows:
            t = t.filter(pc.less_equal(t["date"], last))
        tables[name] = t
    return World(config=cfg, truth=world.truth, interventions=[], **tables)


class DataRefusedError(RuntimeError):
    """The data contract's validator refused the world's export (e.g. KPI days missing in
    every geo): what a brand with this data would be told, recorded as an outcome."""

    def __init__(self, codes: list[str], message: str) -> None:
        super().__init__(message)
        self.codes = codes


#: The latest last day a lab world's export may have (see `_load`).
CALENDAR_END = date(2026, 10, 18)


def _load(world, promo_control: bool = False):
    """Export through the data contract, validate and load (as a brand's data). With
    `promo_control` the brand also sends its promotion calendar as a `promo` control
    (`export_world`, D382)."""
    from caliper.data.load import to_dataset
    from caliper.data.validate import validate
    from caliper_sim.brands.presets import Brand
    from caliper_sim.export import export_world

    cfg = world.config
    brand = Brand(brand_id=cfg.world_id, name="lab brand", timezone="UTC", world=cfg)
    fixes: list[str] = []
    # Sampled calendars can run past today, which the validator refuses
    # (E_DATA_COMPLETE_IN_FUTURE) and which would make records depend on the run date.
    # Such worlds are moved back by whole weeks to end by CALENDAR_END (a fixed date, so
    # the result doesn't change with the day it runs); other worlds keep their dates.
    end = None
    last = cfg.start_date + timedelta(days=cfg.n_days - 1)
    if last > CALENDAR_END:
        end = last - timedelta(days=7 * -(-(last - CALENDAR_END).days // 7))
        fixes.append(f"calendar moved back to end {end.isoformat()} (it ran past today)")
    with tempfile.TemporaryDirectory() as tmp:
        export_world(brand, world, Path(tmp), warts=False, end=end, promo_control=promo_control)
        report, src = validate(tmp)
        codes = {e.code for e in report.errors}
        if codes == {"E_DATA_KPI_DAY_EMPTY"}:
            # what the validator's hint tells the brand to do: send days the KPI wasn't
            # recorded anywhere (a tracking outage) as rows with observed: false
            n = _mark_unrecorded_days(Path(tmp))
            fixes.append(f"sent {n} KPI day(s) recorded in no geo as observed: false rows")
            report, src = validate(tmp)
        if not report.ok:
            raise DataRefusedError(
                sorted({e.code for e in report.errors}),
                "; ".join(f"{e.code}: {e.message}" for e in report.errors)[:500],
            )
        ds = to_dataset(src, report.manifest)
        kpi_def = report.manifest.kpi.model_dump(mode="json") if report.manifest.kpi else None
    return ds, kpi_def, fixes


def _mark_unrecorded_days(d: Path) -> int:
    """Add `observed: false` rows (every geo) for the modelled KPI's days with no row."""
    from datetime import date as _date
    from datetime import timedelta

    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    m = yaml.safe_load((d / "dataset.yaml").read_text())
    kpi = m["kpi"]["name"]
    start = _date.fromisoformat(str(m["complete"]["start"]))
    end = _date.fromisoformat(str(m["complete"]["end"]))
    t = pq.read_table(d / "kpi_daily.parquet")
    rows = t.to_pydict()
    have = {dt for dt, k in zip(rows["date"], rows["kpi_name"], strict=True) if k == kpi}
    geos = pq.read_table(d / "geos.parquet")["geo_id"].to_pylist()
    missing = [
        start + timedelta(days=i)
        for i in range((end - start).days + 1)
        if start + timedelta(days=i) not in have
    ]
    add = {
        "date": [x for x in missing for _ in geos],
        "geo_id": [g for _ in missing for g in geos],
        "kpi_name": [kpi] * (len(missing) * len(geos)),
        "value": [None] * (len(missing) * len(geos)),
        "observed": [False] * (len(missing) * len(geos)),
    }
    pq.write_table(pa.concat_tables([t, pa.table(add, schema=t.schema)]), d / "kpi_daily.parquet")
    return len(missing)


#: Which window the estimand's marginal truth is computed over (stored in every record):
#: `history`, +1% of the channel's spend on the history's days, the KPI it adds on those
#: days. Records without it (the first eval run) took the generator's mROI, which is +1%
#: over the whole simulated span (history plus test months) (D225).
TRUTH_WINDOW = "history"


def history_mroi(world_full, n_hist: int, channels: list[str], rpk: float | None) -> dict:
    """Marginal ROI over the history, by finite difference under common random numbers:
    +1% of a channel's spend on days [0, n_hist) in every geo, the KPI that adds on those
    days, per unit of the added spend (times revenue per KPI for count KPIs)."""
    import pyarrow.compute as pc

    from caliper.contracts import Intervention
    from caliper_sim.worlds import simulate

    cfg = world_full.config
    geos = [g.geo_id for g in cfg.geos]
    f = 1.0 if rpk is None else float(rpk)

    def kpi(w) -> float:
        h = _history(w, n_hist)
        return float(pc.sum(h.kpi["true_value"]).as_py())

    def spend(w, ch) -> float:
        h = _history(w, n_hist)
        return float(
            pc.sum(pc.filter(h.media["spend"], pc.equal(h.media["channel_id"], ch))).as_py() or 0
        )

    k0 = kpi(world_full)
    out = {}
    for ch in channels:
        s0 = spend(world_full, ch)
        if s0 <= 0:
            continue
        w = simulate(
            cfg,
            [
                Intervention(
                    channel_id=ch,
                    geo_ids=geos,
                    start_day=0,
                    end_day=n_hist,
                    spend_multiplier=1.01,
                    label="mroi",
                )
            ],
        )
        ds = spend(w, ch) - s0
        if ds > 0:
            out[ch] = f * (kpi(w) - k0) / ds
    return out


def truth_for(world_hist, world_full, n_hist: int, rpk: float | None) -> dict[str, Any]:
    """`_truth`, with the estimand's mROI over the history window (`history_mroi`)."""
    tr = _truth(world_hist, world_full, rpk)
    m = history_mroi(world_full, n_hist, list(tr["estimand"]), rpk)
    for ch, v in tr["estimand"].items():
        v["mroi"] = m.get(ch)
    return tr


def _truth(world_hist, world_full, rpk: float | None) -> dict[str, Any]:
    """Two truths per channel, in revenue per unit of spend (`truth_for` replaces the
    estimand's mROI with the history-window one, D225).

    - `estimand`: what the MMM's ROI means: KPI caused by the channel over the
      history / its spend over the history (from the contributions table), times
      revenue per KPI unit for count KPIs; mROI from the generator (+1% spend).
    - `business`: long-run revenue ROI and mROI where the world has a funnel
      (revenue each unit eventually brings, word of mouth included), else the KPI's.
    """
    f = 1.0 if rpk is None else float(rpk)
    contrib = world_hist.contributions.group_by("channel_id").aggregate([("value", "sum")])
    spend = world_hist.media.group_by("channel_id").aggregate([("spend", "sum")])
    c = dict(zip(contrib["channel_id"].to_pylist(), contrib["value_sum"].to_pylist(), strict=True))
    s = dict(zip(spend["channel_id"].to_pylist(), spend["spend_sum"].to_pylist(), strict=True))
    tr = world_full.truth
    gen = {ch.channel_id: ch for ch in tr.channels}
    est = {}
    for ch, sp in s.items():
        if sp > 0 and ch in gen:
            est[ch] = {
                "roi": f * c.get(ch, 0.0) / sp,
                "mroi": f * gen[ch].mroi,
                "spend": sp,
                "contribution": c.get(ch, 0.0),
            }
    lr = {ch.channel_id: ch for ch in (tr.long_run.channels if tr.long_run else tr.channels)}
    scale = 1.0 if tr.long_run else f
    bus = {
        ch: {"roi": scale * lr[ch].roi, "mroi": scale * lr[ch].mroi}
        for ch in est
        if ch in lr and lr[ch].spend > 0
    }
    return {
        "estimand": est,
        "business": bus,
        "long_run_stage": tr.long_run.stage if tr.long_run else None,
    }


def _describe(task: WorldTask, cfg, ds, n_hist: int) -> dict[str, Any]:
    chans = cfg.channels
    on_model = [
        c.channel_id
        for c in chans
        if c.adstock.family in ("geometric", "none")
        and c.saturation.family == "hill"
        and c.has_geo
        and getattr(c.spend_policy, "kind", None) != "demand_following"
    ]
    out = {
        "world_id": cfg.world_id,
        "world_hash": cfg.world_hash(),
        "kpi": cfg.kpi_name,
        "kpi_type": "revenue" if ds.revenue_per_kpi is None else "count",
        "revenue_per_kpi": ds.revenue_per_kpi,
        "n_geos": len(cfg.geos),
        "history_days": n_hist,
        "history_weeks": len(ds.dates) // 7,
        "n_channels": len(chans),
        "n_national_channels": sum(not c.has_geo for c in chans),
        "on_model_share": len(on_model) / len(chans) if chans else None,
        "n_controls": len(ds.control_names),
        "kpi_unobserved_share": None
        if ds.kpi_observed is None
        else float(1 - np.asarray(ds.kpi_observed, bool).mean()),
        "off_model_kind": task.off_model_kind,
    }
    return out


def _realism(task: WorldTask) -> dict[str, Any] | None:
    """Realism metrics of the sampled world against its documented ranges
    (`caliper_sim.worlds.realism`, docs/research/world-realism.md). Sampled worlds of
    the business models only (off-model variants change shapes, not targets)."""
    from caliper_sim.lab.grid import _extra

    extra = _extra(task.cell)
    if task.variant != "sampled" or (extra is not None and extra.build is not None):
        return None
    from caliper_sim.worlds import sample, simulate
    from caliper_sim.worlds.business import BUSINESS_MODELS, CHANNEL_TYPES
    from caliper_sim.worlds.realism import metrics

    s = sample(task.business_model, task.profile, task.seed)
    m = metrics(s, simulate(s.config))
    bm = BUSINESS_MODELS[task.business_model]
    checks: dict[str, Any] = {}
    for name, r in bm.realism.items():
        v = m.get(name)
        if isinstance(v, (int, float)) and math.isfinite(v):
            checks[name] = {
                "value": float(v),
                "lo": r.lo,
                "hi": r.hi,
                "basis": r.basis,
                "pass": bool(r.lo <= v <= r.hi),
            }
    roi_pass = []
    for _cid, (ctype, roi) in m["roi"].items():
        item = next((x for x in bm.menu if x.type == ctype and x.roi), None)
        r = item.roi if item else CHANNEL_TYPES[ctype].roi
        roi_pass.append(bool(r.lo * 0.8 <= roi <= r.hi * 1.2))
    checks["channel_roi_in_type_range"] = {
        "value": float(np.mean(roi_pass)) if roi_pass else None,
        "basis": "mixed",
        "pass": bool(all(roi_pass)),
    }
    if m.get("lift") is not None:
        checks["holdout_lift"] = {
            "value": float(m["lift"]),
            "lo": 0.0,
            "hi": 0.6,
            "basis": "sourced",
            "pass": bool(0.0 <= m["lift"] <= 0.6),
        }
    return checks


def _spec(ds, s: Settings, seed: int):
    from caliper.contracts import ModelSpec

    n_weeks = len(ds.dates) // 7
    return ModelSpec.model_validate(
        {
            "kpi": "kpi",
            "kpi_is_revenue": ds.revenue_per_kpi is None,
            "channels": [
                {
                    "name": ch,
                    "spend_column": f"{ch}_spend",
                    "adstock": {"family": "geometric", "max_lag": s.max_lag_weeks},
                }
                for ch in ds.channels
            ],
            "controls": list(ds.control_names),
            "knots": max(1, n_weeks // s.knot_spacing_weeks),
            "sampler": {
                "chains": s.sampler.chains,
                "warmup": s.sampler.warmup,
                "draws": s.sampler.draws,
                "seed": seed % (2**31),
            },
        }
    )


def _fit_output(spec, wk) -> dict[str, Any]:
    """One core fit, summarised (draws of ROI and mROI kept under `_roi` / `_mroi`)."""
    from caliper.engines.caliper_rust import ENGINE

    t0 = time.perf_counter()
    f = ENGINE.fit(spec, wk)
    d = f.diagnostics
    roi = np.asarray(f.draws["roi"], float)
    mroi = np.asarray(f.draws["mroi"], float)
    return {
        "status": "ok",
        "seconds": time.perf_counter() - t0,
        "converged": bool(d.converged),
        "rhat_max": d.rhat_max,
        "ess_bulk_min": d.ess_bulk_min,
        "ess_tail_min": getattr(d, "ess_tail_min", None),
        "divergences": int(f.extra["divergences"]),
        "mean_tree_depth": f.extra.get("mean_tree_depth"),
        "problems": list(d.problems)[:5],
        "shape": [len(wk.geos), len(wk.dates), len(wk.channels)],
        "channels": [c.name for c in spec.channels],
        "_roi": roi.reshape(-1, roi.shape[-1]),
        "_mroi": mroi.reshape(-1, mroi.shape[-1]),
    }


def _child_fit(spec_json: str, wk) -> dict[str, Any]:
    """`_fit_output` in a child process (`_run_fit` with a deadline)."""
    import warnings

    from caliper.contracts import ModelSpec

    warnings.simplefilter("ignore")
    return _fit_output(ModelSpec.model_validate_json(spec_json), wk)


class TooSlowError(Exception):
    """A job stopped at the world's deadline (D253)."""

    def __init__(self, reason: str, seconds: float) -> None:
        super().__init__(reason)
        self.reason, self.seconds = reason, seconds


def run_with_deadline(fn, args: tuple, deadline_s: float | None):
    """`fn(*args)` in this process (no deadline), or in a child process stopped at
    `deadline_s` seconds, raising `TooSlowError` (D253). `fn` must be importable (spawn)."""
    if deadline_s is None:
        return fn(*args)
    if deadline_s <= 0:
        raise TooSlowError("no time left in the world's budget", 0.0)
    import multiprocessing as mp

    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(1) as pool:
        job = pool.apply_async(fn, args)
        try:
            return job.get(timeout=deadline_s)
        except mp.TimeoutError:
            pool.terminate()
            raise TooSlowError(
                f"stopped at its deadline of {deadline_s:.0f} s", time.perf_counter() - t0
            ) from None


def _run_fit(spec, wk, deadline_s: float | None) -> dict[str, Any]:
    """Fit in this process (no deadline), or in a child process stopped at `deadline_s`
    seconds: a fit that can't finish in the world's time budget is `too_slow` (D253),
    and the rest of the world's record is kept."""
    if deadline_s is None:
        return _fit_output(spec, wk)
    try:
        return run_with_deadline(_child_fit, (spec.model_dump_json(), wk), deadline_s)
    except TooSlowError as exc:
        out = {"status": "too_slow", "reason": exc.reason, "seconds": exc.seconds}
        if exc.seconds > 0:
            out["shape"] = [len(wk.geos), len(wk.dates), len(wk.channels)]
        return out


def _size(wk) -> int:
    """Geo-weeks x channels: what a fit's time scales with."""
    return len(wk.geos) * len(wk.dates) * len(wk.channels)


class Clock:
    """The world's time budget (D253): deadlines for fits that run in a child process."""

    def __init__(self, s: Settings, t_start: float, wk=None) -> None:
        self.t, self.start = s.time, t_start
        self.on = wk is not None and _size(wk) >= self.t.deadline_min_size

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def deadline(self, reserve: float = 0.0) -> float | None:
        if not self.on:
            return None
        return self.t.world_budget_s - self.elapsed() - reserve

    def room_for(self, seconds: float, reserve: float = 0.0) -> bool:
        """Whether a fit expected to take `seconds` (times the margin) still fits."""
        if not self.on:
            return True
        return self.elapsed() + reserve + self.t.extra_fit_margin * seconds <= self.t.world_budget_s


def _prepare(ds, s: Settings, seed: int):
    """(spec, conformed data) for the core, or (None, refusal)."""
    from caliper.engines.caliper_rust import ENGINE
    from caliper.engines.checks import conform

    if len(ds.geos) < 2:
        return None, {"status": "refused", "reason": "one geo: the Caliper engine fits geo models"}
    spec = _spec(ds, s, seed)
    wk, _ = conform(spec, ds)
    try:
        ENGINE.validate(spec, wk)
    except Exception as exc:  # noqa: BLE001
        return None, {"status": "refused", "reason": f"{type(exc).__name__}: {exc}"[:400]}
    return (spec, wk), None


def _fit(ds, s: Settings, seed: int, clock_start: float | None = None) -> dict[str, Any]:
    prep, refused = _prepare(ds, s, seed)
    if prep is None:
        return refused
    spec, wk = prep
    clock = Clock(s, time.perf_counter() if clock_start is None else clock_start, wk)
    out = _run_fit(spec, wk, clock.deadline(s.time.experiments_reserve_s))
    out["deadline_mode"] = clock.on
    out["_spec"], out["_wk"], out["_clock"] = spec, wk, clock
    return out


def _public(fit: dict[str, Any]) -> dict[str, Any]:
    """A fit's summary without its draws and private handles."""
    return {k: v for k, v in fit.items() if not k.startswith("_")}


def extra_fits_allowed(task: WorldTask, s: Settings) -> bool:
    """The calibrated and count arms' extra fits: every world, except large ones past
    `extra_fits_large_max_index` (by index, never by results; D252)."""
    return task.profile != "large" or task.index < s.extra_fits_large_max_index


def count_arm(main: dict[str, Any], s: Settings) -> tuple[dict | None, dict[str, Any]]:
    """The `count` arm (D251): the same spec with a count likelihood, same seed."""
    from caliper.engines.caliper_rust import ENGINE

    spec, wk, clock = main["_spec"], main["_wk"], main["_clock"]
    cspec = spec.model_copy(update={"likelihood": s.count.likelihood})
    try:
        ENGINE.validate(cspec, wk)
    except Exception as exc:  # noqa: BLE001
        return None, {"status": "refused", "reason": f"{type(exc).__name__}: {exc}"[:400]}
    if not clock.room_for(main.get("seconds") or 0.0):
        return None, {"status": "too_slow", "reason": "not started: no room in the time budget"}
    f = _run_fit(cspec, wk, clock.deadline())
    f["likelihood"] = s.count.likelihood
    roi, mroi = f.pop("_roi", None), f.pop("_mroi", None)
    arm = None if roi is None else score.arm_from_draws(f["channels"], roi, mroi)
    return arm, f


def experiment_rows(results, kpi_name: str, wk) -> list[dict]:
    """A programme's read-out tests as `experiments` rows for `caliper.calibration` (D250).

    Unit `roi` (the readout's iROAS, revenue per unit of spend, with its 90% interval),
    national, dated to the fitted history: the lab's tests run after the history (D212),
    so their dates are outside the fit, and the calibrated arm uses each test's ROI as
    the channel's ROI over the history, the assumption `pooled` makes too."""
    from caliper.calibration import _period_len

    first = wk.dates[0]
    last = wk.dates[-1] + timedelta(days=_period_len(list(wk.dates)) - 1)
    rows = []
    for tid, r in results:
        if not r.get("ran"):
            continue
        method, m = experiments.primary(r)
        if m is None or m.get("ci_low") is None or m.get("ci_high") is None:
            continue
        rows.append(
            {
                "experiment_id": tid,
                "channel_id": r["channel"],
                "kind": "go_dark",
                "start_date": first,
                "end_date": last,
                "kpi_name": kpi_name,
                "estimate": m["iroas"],
                "ci_low": m["ci_low"],
                "ci_high": m["ci_high"],
                "ci_level": 0.9,
                "unit": "roi",
                "notes": f"lab test {tid}, read out with {method}, days {r.get('start_day')}+"
                f"{r.get('days')} after the history start",
            }
        )
    return rows


def calibrated_arm(
    main: dict[str, Any],
    rows: list[dict],
    kpi_def: dict | None,
    prior: str = "product",
) -> tuple[dict | None, dict[str, Any]]:
    """The `calibrated` arm (D250): refit the core with the tests in the ROI prior
    (`caliper.calibration.calibrate`, `prior` its rule, D258), same seed as the
    uncalibrated fit."""
    from caliper.calibration import calibrate

    spec, wk, clock = main["_spec"], main["_wk"], main["_clock"]
    if not rows:
        return None, {"status": "no_tests", "reason": "no test with an interval to calibrate on"}
    cspec, report = calibrate(spec, wk, rows, kpi_def, prior=prior)
    info: dict[str, Any] = {
        "prior_rule": prior,
        "calibrated_channels": [
            {
                "channel": c.channel,
                "roi": c.calibration.roi,
                "roi_se": c.calibration.roi_se,
                "prior_mu": c.prior.mu,
                "prior_sigma": c.prior.sigma,
                "prior_mean": c.roi_mean,
                "prior_sd": c.roi_sd,
            }
            for c in report.channels
        ],
        "skipped": [{"experiment_id": x.experiment_id, "code": x.code} for x in report.skipped],
    }
    if not report.channels:
        return None, {**info, "status": "no_tests", "reason": "calibrate used no experiment"}
    if not clock.room_for(main.get("seconds") or 0.0):
        return None, {**info, "status": "too_slow", "reason": "not started: no room in the budget"}
    f = _run_fit(cspec, wk, clock.deadline())
    roi, mroi = f.pop("_roi", None), f.pop("_mroi", None)
    arm = None if roi is None else score.arm_from_draws(f["channels"], roi, mroi)
    return arm, {**info, **f}


def _screen(ds, kpi_def, s: Settings, seed: int) -> tuple[dict, float]:
    from caliper.screen import screen

    t0 = time.perf_counter()
    r = screen(
        ds,
        {"workers": 1},
        iterations=s.screen_iterations,
        trials=s.screen_trials,
        seed=seed % (2**31),
        kpi=kpi_def,
    )
    arm = {}
    for ch in r.models[0].channels:
        v = ch.revenue_roi if ch.revenue_roi is not None else ch.roi
        arm[ch.channel_id] = {
            "roi": v,
            "roi_lo": None,
            "roi_hi": None,
            "mroi": None,
            "mroi_lo": None,
            "mroi_hi": None,
        }
    return arm, time.perf_counter() - t0


def _scores(arm, truth, s: Settings) -> dict[str, dict]:
    return {k: score.score(arm, truth[k], s.close) for k in ("business", "estimand")}


def _tested_errors(arm_before, arm_after, truth, channels) -> list[dict]:
    out = []
    for c in channels:
        t = truth["business"].get(c, {}).get("roi")
        b, a = arm_before.get(c, {}).get("roi"), arm_after.get(c, {}).get("roi")
        if t and b is not None and a is not None:
            out.append({"channel": c, "before": abs(b - t) / t, "after": abs(a - t) / t})
    return out


def run_world(task: WorldTask, s: Settings) -> dict[str, Any]:
    from caliper_sim.worlds import simulate

    t_start = time.perf_counter()
    timing: dict[str, float] = {}
    errors: list[str] = []
    rec: dict[str, Any] = {
        "task": task.to_dict(),
        "settings_hash": s.settings_hash(),
        "sampler": s.sampler.model_dump(),
        "versions": versions(),
        "arms_pending": arms.pending(),
    }

    def step(name):
        timing[name] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cfg = task.config()
    n_hist = cfg.n_days
    full_cfg = cfg.model_copy(update={"n_days": n_hist + experiments.future_days(s)})
    base = simulate(full_cfg)
    hist = _history(base, n_hist)
    step("simulate")
    t0 = time.perf_counter()
    try:
        ds, kpi_def, fixes = _load(hist)
    except DataRefusedError as exc:
        step("load")
        timing["total"] = time.perf_counter() - t_start
        rec["data_refused"] = {"codes": exc.codes, "message": str(exc)}
        rec["errors"] = []
        rec["timing"] = timing
        return _clean(rec)
    step("load")
    rec["data_fixes"] = fixes
    rpk = ds.revenue_per_kpi
    truth = truth_for(hist, base, n_hist, rpk)
    rec["truth_window"] = TRUTH_WINDOW
    rec["world"] = _describe(task, cfg, ds, n_hist)
    rec["truth"] = truth
    t0 = time.perf_counter()
    try:
        rec["realism"] = _realism(task)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"realism: {type(exc).__name__}: {exc}"[:300])
        rec["realism"] = None
    step("realism")

    base_arms: dict[str, dict] = {}
    t0 = time.perf_counter()
    try:
        base_arms["screen"], _ = _screen(ds, kpi_def, s, task.seed)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"screen: {type(exc).__name__}: {exc}"[:300])
    step("screen")

    t0 = time.perf_counter()
    try:
        fit = _fit(ds, s, task.seed + 1, clock_start=t_start)
    except Exception as exc:  # noqa: BLE001
        fit = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:400]}
        errors.append("fit: " + traceback.format_exc()[-600:])
    step("fit")
    roi_d, mroi_d = fit.pop("_roi", None), fit.pop("_mroi", None)
    rec["fit"] = _public(fit)
    fchans = fit.get("channels") or []
    if roi_d is not None:
        base_arms["mmm"] = score.arm_from_draws(fchans, roi_d, mroi_d)
    extra = roi_d is not None and extra_fits_allowed(task, s)
    fits: dict[str, Any] = {}
    # growth-loop worlds: the brand's estimate of its loop, which carries each test from
    # its window to the long run before pooling (`pooled_lr`, D235, D240, D241)
    lm = longrun.loop_estimate(cfg, task.seed)
    rec["loop_multiplier"] = lm.record() if lm is not None else None
    rec["arms"] = base_arms

    # experiments under every programme
    t0 = time.perf_counter()
    runner = experiments.Runner(full_cfg, base, n_hist, s, rpk, task.seed)
    rec["test_candidates"] = runner.cands
    tests_out: dict[str, dict] = {}
    programmes: dict[str, Any] = {}
    prog_results: dict[str, list] = {}
    for p in PROGRAMMES:
        specs = experiments.programme_tests(runner.cands, p.n_tests, p.size, p.power)
        results = []
        for t in specs:
            try:
                r = runner.run(t, p.quality)
            except Exception as exc:  # noqa: BLE001
                r = {
                    "channel": t.channel,
                    "slot": t.slot,
                    "power": t.power,
                    "quality": p.quality,
                    "ran": False,
                    "reason": f"error: {type(exc).__name__}: {exc}"[:300],
                }
                errors.append(f"test {t}: {traceback.format_exc()[-400:]}")
            tid = f"{t.channel}|{t.slot}|{t.power}|{p.quality}"
            tests_out[tid] = r
            results.append((tid, r))
        prog: dict[str, Any] = {
            "tests": [tid for tid, _ in results],
            "n_planned": p.n_tests,
            "n_run": sum(bool(r.get("ran")) for _, r in results),
            "n_significant": sum(
                bool((experiments.primary(r)[1] or {}).get("significant")) for _, r in results
            ),
        }
        arm_scores: dict[str, Any] = {}
        for name, arm in base_arms.items():
            arm_scores[name] = _scores(arm, truth, s)
        if roi_d is not None and p.n_tests:
            ran = [
                (r["channel"], experiments.primary(r)[1], r["days"])
                for _, r in results
                if r.get("ran")
            ]
            ran = [(c, m, d) for c, m, d in ran if m is not None]
            gauss = [(c, m["iroas"], m["se"]) for c, m, _ in ran]
            sig = [(c, m["iroas"], m["se"]) for c, m, _ in ran if m["significant"]]
            pa, pinfo = score.pooled(fchans, roi_d, mroi_d, gauss, s.pooled_min_ess)
            sa, sinfo = score.pooled(fchans, roi_d, mroi_d, sig, s.pooled_min_ess)
            oa = score.override(
                base_arms["mmm"],
                [(c, m["iroas"], m["ci_low"], m["ci_high"]) for c, m, _ in ran if m["significant"]],
            )
            # the estimates themselves, so a later truth or scoring fix can rescore them
            prog["arms"] = {"pooled": pa, "pooled_sig": sa, "override": oa}
            if lm is not None:
                plr, lrinfo = longrun.pooled(
                    fchans,
                    roi_d,
                    mroi_d,
                    [(c, m["iroas"], m["se"], d) for c, m, d in ran],
                    lm,
                    s.pooled_min_ess,
                )
                prog["arms"]["pooled_lr"] = plr
                prog["pooled_lr_info"] = lrinfo
                arm_scores["pooled_lr"] = _scores(plr, truth, s)
            arm_scores["pooled"] = _scores(pa, truth, s)
            arm_scores["pooled_sig"] = _scores(sa, truth, s)
            arm_scores["override"] = _scores(oa, truth, s)
            prog["pooled_info"] = pinfo
            prog["pooled_sig_info"] = sinfo
            tested = [c for c, _, _ in ran]
            prog["tested_error"] = {
                "pooled": _tested_errors(base_arms["mmm"], pa, truth, tested),
                "pooled_sig": _tested_errors(base_arms["mmm"], sa, truth, tested),
                "override": _tested_errors(base_arms["mmm"], oa, truth, tested),
            }
        prog["scores"] = arm_scores
        programmes[p.id] = prog
        prog_results[p.id] = results
    step("experiments")

    # the calibrated arm: refit with ROI priors from the tests (D250), on the listed
    # programmes; programmes whose usable tests are the same share one refit
    t0 = time.perf_counter()
    kpi_name = (kpi_def or {}).get("name")
    refits: dict[str, tuple[dict | None, dict]] = {}
    for pid in s.calibrated.programmes if roi_d is not None else ():
        prog = programmes[pid]
        if not extra:
            prog["calibrated_info"] = {
                "status": "skipped",
                "reason": "large world past the extra-fit index",
            }
            continue
        try:
            rows = experiment_rows(prog_results[pid], kpi_name, fit["_wk"])
            sig = json.dumps(
                [[r["channel_id"], r["estimate"], r["ci_low"], r["ci_high"]] for r in rows]
            )
            if sig not in refits:
                refits[sig] = calibrated_arm(fit, rows, kpi_def, s.calibrated.prior)
            carm, cinfo = refits[sig]
        except Exception as exc:  # noqa: BLE001
            carm, cinfo = None, {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:400]}
            errors.append(f"calibrated fit {pid}: " + traceback.format_exc()[-600:])
        prog["calibrated_info"] = cinfo
        if carm is not None:
            prog.setdefault("arms", {})["calibrated"] = carm
            prog["scores"]["calibrated"] = _scores(carm, truth, s)
            tested = sorted({r["channel"] for _, r in prog_results[pid] if r.get("ran")})
            prog.setdefault("tested_error", {})["calibrated"] = _tested_errors(
                base_arms["mmm"], carm, truth, tested
            )
    fits["calibrated_refits"] = len(refits)
    step("calibrated_fits")

    # the count arm: a count likelihood on count-KPI worlds (D251), after the calibrated
    # refits (which matter more where the time budget binds), scored in every programme
    if roi_d is not None and rpk is not None:
        t0 = time.perf_counter()
        if not extra:
            fits["count"] = {"status": "skipped", "reason": "large world past the extra-fit index"}
        else:
            try:
                carm, fits["count"] = count_arm(fit, s)
                if carm is not None:
                    base_arms["count"] = carm
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, RuntimeError) and "finite starting point" in str(exc):
                    # an outcome, not a lab fault: the identity link's support (every
                    # expected count positive) gave the sampler nowhere to start (D251)
                    fits["count"] = {"status": "init_failed", "reason": str(exc)[:400]}
                else:
                    fits["count"] = {
                        "status": "error",
                        "reason": f"{type(exc).__name__}: {exc}"[:400],
                    }
                    errors.append("count fit: " + traceback.format_exc()[-600:])
        step("count_fit")
    if "count" in base_arms:
        for prog in programmes.values():
            prog["scores"]["count"] = _scores(base_arms["count"], truth, s)

    # scenario programmes (plug-ins, D254)
    t0 = time.perf_counter()
    rec["scenarios"] = scenarios.run_all(
        scenarios.Context(
            task=task,
            settings=s,
            config=full_cfg,
            world=base,
            n_hist=n_hist,
            dataset=ds,
            kpi_def=kpi_def,
            truth=truth,
            arms=base_arms,
            fit=fit if roi_d is not None else None,
            draws=None if roi_d is None else (fchans, roi_d, mroi_d),
            extra_fits=extra,
        ),
        errors,
    )
    step("scenarios")
    rec["fits"] = fits
    rec["tests"] = tests_out
    rec["programmes"] = programmes
    rec["errors"] = errors
    timing["total"] = time.perf_counter() - t_start
    rec["timing"] = timing
    return _clean(rec)


def _clean(x):
    """JSON-safe: numpy scalars to Python, non-finite floats to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x

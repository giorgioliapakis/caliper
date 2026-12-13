"""`caliper forecast`: the predictions of one advice run (`recommend-test --gate`), recorded
as a replayable `forecast` analysis (D693).

The advice run fixes the fit, the decision (its weeks, limits and widening) and the
confident re-plan. This module rebuilds that decision on the fit's full posterior (the fit
is refitted, bit-identical per seed and checked against its recorded hash: the draws cache
keeps only what the re-plan needs), and states:

- the national KPI over the plan's 26 weeks under today's plan and, when the re-plan moves,
  under the suggested plan (`core.seasonal_nonmedia` + media from the response curves +
  observation noise; the `naive_shrunk` band), exactly as `bench/forecast/kpi_dev.py` and
  `holdout.py` computed them on the holdout;
- the suggested shift's gain draws as the re-plan stated them (raw; D692).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from caliper.forecast import core
from caliper.voi.service import VoiError


class ForecastError(VoiError):
    pass


def _advice_manifest(session, advice_run_id: str):
    from caliper.runs.store import load_manifest

    got = load_manifest(session, advice_run_id)
    if got is None or got[0].engine.name != "recommend_test":
        what = "no run" if got is None else f"a {got[0].engine.name} run"
        raise ForecastError(
            "E_FORECAST_ADVICE",
            f"{advice_run_id} is {what}, not an advice run (`caliper recommend-test`).",
            hint="Pass the run id `caliper recommend-test <fit> --gate 0.8` printed.",
        )
    return got[0]


def _refit(session, fit_run_id: str):
    """(spec, weekly, daily, full fit output, recorded diagnostics)."""
    from caliper.datasets import load_snapshot
    from caliper.db.models import Run
    from caliper.engines.caliper_rust import ENGINE, load_fit_data
    from caliper.manifest import result_hash as hash_of
    from caliper.voi.service import _fit_manifest

    manifest, want = _fit_manifest(session, fit_run_id)
    weekly = load_fit_data(session, manifest)
    daily = load_snapshot(session, manifest.data_snapshot_id)
    fit = ENGINE.fit(manifest.spec, weekly, seed=manifest.seeds.get("engine"))
    if want and hash_of(fit.estimates) != want:
        raise ForecastError(
            "E_FORECAST_REFIT",
            f"Refitting run {fit_run_id} didn't reproduce its result (hash mismatch).",
            hint="Check `caliper replay` on the fit; fit again if the data or engine changed.",
        )
    row = session.get(Run, fit_run_id)
    rd = (row.diagnostics or {}) if row is not None else {}
    diag = {"rhat_max": rd.get("rhat_max"), "converged": rd.get("converged", True)}
    return manifest.spec, weekly, daily, fit, diag


def history_parts(spec, wk, fit, d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(non-media national KPI per draw and fitted week (N, T), outcome scale (G,), sigma
    per draw and region (N, G)): the fit's expected KPI less its media part, on the draws
    `d` (`voi.Draws`) was thinned to (`bench/forecast/kpi_dev._history_parts`)."""
    from caliper.engines.caliper_rust import arrays, calibrated_config
    from caliper.voi.model import _engine

    eng = _engine()
    names = fit.extra["param_names"]
    roi = np.asarray(fit.draws["roi"], float)
    n_all = int(np.prod(roi.shape[:2]))
    thin = max(1, -(-n_all // 1000))
    x = np.stack([np.asarray(fit.draws[n], float).reshape(-1) for n in names], axis=1)[::thin]
    if len(x) != d.alpha.shape[0]:
        raise ForecastError("E_FORECAST_DRAWS", "the fit's draws don't match the re-plan's")
    model = (fit.extra.get("config") or {}).get("model") or calibrated_config(spec, wk)
    mu = np.asarray(
        eng.expected_kpi(json.dumps(model), np.ascontiguousarray(x), **arrays(spec, wk)), float
    )
    nat = mu.sum(axis=1)  # (N, T)
    xm = d.hist_media / d.scale[:, :, None]
    c = eng.VoiCurves(
        np.ascontiguousarray(d.beta * d.value[None, :, None]),
        np.ascontiguousarray(d.ec),
        np.ascontiguousarray(d.alpha),
        np.ascontiguousarray(d.slope),
        np.ascontiguousarray(xm),
        d.window,
    )
    media = np.zeros_like(nat)
    for t in range(d.n_weeks):
        for j in range(len(d.channels)):
            media[:, t] += np.asarray(c.channel_revenue(j, t, t + 1))
    media /= d.revenue_per_kpi
    sig_idx = [i for i, n in enumerate(names) if n == "sigma" or n.startswith("sigma.")]
    sig = x[:, sig_idx]
    if sig.shape[1] == 1:
        sig = np.repeat(sig, len(d.geos), axis=1)
    return nat - media, d.value / d.revenue_per_kpi, sig


def kpi_forecast(d, nm, out_scale, sig, plan, start_week: int, seed: int) -> dict:
    """Draws of the national KPI over `core.KPI_WEEKS` weeks from future week `start_week`
    under the (G, M, F) weekly `plan`: median, the rule used, the media share."""
    from caliper.voi.model import ResponseModel

    h = core.KPI_WEEKS
    rm = ResponseModel.build(d, plan[:, :, : start_week + h])
    media = np.zeros((d.alpha.shape[0], h))
    for k, w in enumerate(range(start_week, start_week + h)):
        a = rm.future(w)
        for j in range(len(d.channels)):
            media[:, k] += np.asarray(rm.curves.channel_revenue(j, a, a + 1))
    media /= d.revenue_per_kpi
    weeks = d.n_weeks + np.arange(start_week, start_week + h)
    base, used = core.seasonal_nonmedia(nm, weeks)
    m = (base + media).sum(axis=1)
    sd = np.sqrt(h * ((sig * out_scale[None, :]) ** 2).sum(axis=1))
    pred = m + np.random.default_rng(seed).standard_normal(len(m)) * sd
    total = float(np.median(m))
    return {
        "median": float(np.median(pred)),
        "centre": used,
        "media_share": float(np.median(media.sum(axis=1)) / total) if total > 0 else 0.0,
    }


def _window(wk, first_week: int, weeks: int) -> dict:
    """Future weeks [first_week, first_week + weeks) as dates (week 0 starts the week
    after the last fitted week)."""
    d0 = wk.dates[-1] + dt.timedelta(days=7 * (first_week + 1))
    return {
        "first_day": d0.isoformat(),
        "last_day": (d0 + dt.timedelta(days=7 * weeks - 1)).isoformat(),
        "weeks": weeks,
    }


def as_tested(opt) -> bool:
    """Whether the advice's re-plan is the rule D692 measured: gate 0.8, the shipped loss
    guard, widening 0.5, 26 plan weeks and 8 carryover weeks, no cap or channel limits
    beyond the defaults."""
    from caliper.voi.gate import LOSS_GUARD

    return (
        opt.gate == 0.8
        and opt.loss_guard is not None
        and tuple(opt.loss_guard) == tuple(LOSS_GUARD)
        and str(opt.widen) in ("0.5", "0.50")
        and (opt.horizon_weeks, opt.tail_weeks) == (26, 8)
        and opt.loop_k is None
    )


@dataclass
class Decision:
    """An advice run's decision rebuilt on its fit's full posterior."""

    fit_run_id: str
    opt: Any
    dec: Any
    ctx: Any
    spec: Any
    wk: Any
    daily: Any
    fit: Any
    diag: dict
    d: Any

    @property
    def start_week(self) -> int:
        return int(self.ctx.decision_start_week)

    def history(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
        """(non-media part, outcome scale, sigma, the brand's naive scale)."""
        nm, out_scale, sig = history_parts(self.spec, self.wk, self.fit, self.d)
        y, full = core.national(np.asarray(self.wk.kpi, float), self.wk.kpi_observed)
        return nm, out_scale, sig, core.naive_scale(y, full) or None  # zero is none (D691)


def decision(session, advice_run_id: str) -> Decision:
    """The advice run's fit refitted and its decision set up again (no re-plan)."""
    from caliper.voi import Panel, draws_from_fit
    from caliper.voi.rank import setup
    from caliper.voi.service import Loaded, Options, _widening, decision_settings

    adv = _advice_manifest(session, advice_run_id)
    p = adv.params or {}
    opt = Options.from_params(p["options"])
    if opt.gate is None:
        raise ForecastError(
            "E_FORECAST_NO_PLAN",
            f"Advice run {advice_run_id} has no confident re-plan to forecast.",
            hint="Run `caliper recommend-test <fit> --gate 0.8` and forecast that run.",
        )
    fit_id = p["fit_run_id"]
    spec, wk, daily, fit, diag = _refit(session, fit_id)
    d = draws_from_fit(spec, wk, fit.draws, {"run_id": fit_id})
    loaded = Loaded(spec, wk, daily, fit.draws, diag)
    wd, _note = _widening(opt, d, loaded)
    dec, settings = decision_settings(opt, wd)
    try:
        ctx, _ = setup(
            d,
            Panel.from_dataset(daily, d.channels),
            dec,
            settings=settings,
            candidate_options={
                "weeks": tuple(opt.weeks),
                "shares": tuple(opt.shares),
                "designs": tuple(opt.designs),
            },
        )
    except ValueError as exc:  # as the advice run's own E_VOI_SETUP
        raise ForecastError("E_FORECAST_SETUP", f"the advice's decision: {exc}") from exc
    return Decision(fit_id, opt, dec, ctx, spec, wk, daily, fit, diag, d)


def _seed(advice_run_id: str) -> int:
    return int.from_bytes(hashlib.sha256(advice_run_id.encode()).digest()[:4], "little")


def kpi_entry(dc: Decision, hist, name: str, plan: np.ndarray, seed: int) -> dict | None:
    """The KpiForecast (as JSON) of the KPI over the decision's first 26 plan weeks under
    the (G, M, >= s0 + 26) weekly `plan`; None when its centre isn't positive (the holdout
    dropped those rows, D691)."""
    nm, out_scale, sig, scale = hist
    s0 = dc.start_week
    f = kpi_forecast(dc.d, nm, out_scale, sig, plan, s0, seed)
    if not f["median"] > 0:
        return None
    ranges, band = core.kpi_ranges(f["median"], scale)
    spend = plan[:, :, s0 : s0 + core.KPI_WEEKS].sum(axis=(0, 2))
    return {
        "id": f"kpi.{name}",
        "plan": name,
        "window": _window(dc.wk, s0, core.KPI_WEEKS),
        "kpi": dc.spec.kpi,
        "median": f["median"],
        "ranges": ranges,
        "band": band,
        "centre": f["centre"],
        "brand_scale": scale,
        "spend": {c: float(spend[j]) for j, c in enumerate(dc.d.channels)},
        "media_share": f["media_share"],
    }


def forecast_for_advice(session, advice_run_id: str, issued_on: str) -> dict[str, Any]:
    """The predictions (`contracts.forecast.Predictions`, as JSON) of advice run
    `advice_run_id`, issued on `issued_on`. Computes only."""
    from caliper.contracts.forecast import Predictions
    from caliper.voi import gate

    dc = decision(session, advice_run_id)
    opt, dec, ctx, spec, wk, daily, diag, d = (
        dc.opt, dc.dec, dc.ctx, dc.spec, dc.wk, dc.daily, dc.diag, dc.d
    )  # fmt: skip
    fit_id = dc.fit_run_id
    pb, chans = ctx.problem, list(d.channels)
    try:
        g = gate.gated_plan(pb, opt.gate, chans, guard=opt.loss_guard)
    except ValueError as exc:
        raise ForecastError("E_FORECAST_SETUP", f"the advice's decision: {exc}") from exc
    s0, h = ctx.decision_start_week, int(dec.horizon_weeks)
    caveats = [
        "Ranges come from rules that held on simulated brands (D691, D692); on a real brand "
        "their width is an assumption until later data has scored some.",
        "The KPI forecast is mostly a forecast of the baseline (sales the brand would make "
        "without paid media): a hit or miss says little about the budget advice (D689).",
        "On simulated DTC and omnichannel brands the KPI's 90% ranges held the truth only "
        "about two times in three (D692).",
    ]
    if s0 < 8:
        caveats.append(
            f"The plan starts {s0} weeks after the data ends; the holdout's forecasts started "
            "about 10-12 weeks after (D692)."
        )
    if diag.get("converged") is False:
        caveats.insert(0, "The fit didn't converge: treat every number here as unreliable.")

    # the KPI over the plan's first 26 weeks, today's plan and the suggested one
    plan0 = np.asarray(ctx.model.plan, float)
    plans = [("today", np.ones(len(chans)))]
    if g["moves"]:
        plans.append(("suggested", np.array([g["multipliers"][c] for c in chans], float)))
    kpis = []
    seed = _seed(advice_run_id)
    if h >= core.KPI_WEEKS:
        hist = dc.history()
        for i, (name, mults) in enumerate(plans):
            plan = plan0.copy()
            plan[:, :, s0 : s0 + h] *= mults[None, :, None]
            k = kpi_entry(dc, hist, name, plan, seed + i)
            if k is None:
                caveats.append(f"No KPI forecast for {name}'s plan: its centre isn't positive.")
                continue
            kpis.append(k)
    else:
        caveats.append(
            f"No KPI forecast: the plan covers {h} weeks and the forecast's ranges were "
            f"tested over {core.KPI_WEEKS}."
        )

    shift = None
    if g["moves"]:
        choice = [int(np.argmin(np.abs(pb.grid - g["multipliers"][c]))) for c in chans]
        cost = np.asarray(pb.cost, float)
        sq = [int(x) for x in pb.status_quo]
        gains = gate.gain_draws(pb.table, cost, sq)[np.arange(len(chans)), choice].sum(axis=0)
        raw = core.raw_summary(gains)
        rel = None
        if as_tested(opt):
            rel = dict(core.calibration()["suggested_shift_reliability"])
        else:
            caveats.append(
                "The re-plan ran with settings other than the shipped ones, so how its stated "
                "numbers hold on simulated brands is not known (D692 measured the shipped rule)."
            )
        shift = {
            "window": _window(wk, s0, h + int(dec.tail_weeks)),
            "plan_weeks": h,
            "carryover_weeks": int(dec.tail_weeks),
            "multipliers": {c: float(g["multipliers"][c]) for c in chans},
            "spend_change": float(
                sum(cost[j, choice[j]] - cost[j, sq[j]] for j in range(len(chans)))
            ),
            "currency": opt.currency,
            "gain_mean": raw["mean"],
            "gain_median": raw["median"],
            "ranges": raw["ranges"],
            "chance_gain": raw["chance_gain"],
            "reliability": rel,
        }
    out = Predictions(
        issued_on=issued_on,
        data_end=daily.dates[-1].isoformat(),
        kpi=spec.kpi,
        kpi_is_revenue=bool(spec.kpi_is_revenue),
        currency=opt.currency,
        fit_run_id=fit_id,
        advice_run_id=advice_run_id,
        fit_converged=diag.get("converged"),
        kpi_forecasts=kpis,
        shift=shift,
        method={
            "kpi_centre": "seasonal (last4 under 56 fitted weeks): D689",
            "kpi_ranges": "naive_shrunk band, pooled without a brand scale: D690, D692",
            "shift": "the confident re-plan's gain draws, raw: D624, D679, D692",
            "calibration": f"caliper/forecast/calibration.json version "
            f"{core.calibration()['version']}",
        },
        caveats=caveats,
    )
    return out.model_dump(mode="json")


def as_run_plan(dc: Decision, later) -> np.ndarray:
    """The (G, M, s0 + 26) weekly spend that actually ran from the first week after the fit
    to the end of the KPI forecast's window, on the fit's regions and channels, from the
    later data (`check.Later`). A channel the later data doesn't carry spent nothing (a
    missing media row is zero spend, D111). Raises ForecastError when the data doesn't
    cover those days or lacks a fitted region."""
    n = dc.start_week + core.KPI_WEEKS
    day0 = dc.wk.dates[-1] + dt.timedelta(days=7)
    last = day0 + dt.timedelta(days=7 * n - 1)
    if later.start is None or later.start > day0 or later.end < last:
        raise ForecastError(
            "E_CHECK_AS_RUN_DAYS",
            f"The later data must cover every day from the fit's end to the window's end "
            f"({day0.isoformat()}..{last.isoformat()}) to re-forecast under the spend that ran.",
            hint="Check against data that runs on from the fitted history.",
        )
    missing = [g for g in dc.d.geos if g not in later.geo_names]
    if missing:
        raise ForecastError(
            "E_CHECK_AS_RUN_GEOS",
            f"The later data has no {', '.join(missing[:3])} (regions the fit used).",
            hint="Check against data with the same regions as the fit.",
        )
    i0 = later.dates.index(day0)
    gi = [later.geo_names.index(g) for g in dc.d.geos]
    out = np.zeros((len(dc.d.geos), len(dc.d.channels), n))
    for j, c in enumerate(dc.d.channels):
        if c in later.channels:
            x = later.spend[gi, i0 : i0 + 7 * n, later.channels.index(c)]
            out[:, j, :] = x.reshape(len(gi), n, 7).sum(axis=2)
    return out


def as_run_forecast(dc: Decision, later, advice_run_id: str) -> dict | None:
    """The KPI forecast (KpiForecast JSON, plan `as_run`) over the same 26 weeks as the
    predictions', from the same fit and rules, under the weekly spend that actually ran
    (D695). Reads only the later data's spend, never its KPI. Deterministic: the seed is
    the one the predictions' `today` forecast used, so spend equal to today's plan gives
    today's forecast exactly."""
    if int(dc.dec.horizon_weeks) < core.KPI_WEEKS:
        return None
    plan = as_run_plan(dc, later)
    return kpi_entry(dc, dc.history(), "as_run", plan, _seed(advice_run_id))


def same_rules(dc: Decision, today, advice_run_id: str) -> bool:
    """Whether this checkout, on this fit, still makes the set's `kpi.today` forecast
    (`today`, a KpiForecast) exactly: the same decision, centre, band and calibration as
    when the predictions were issued, so a re-forecast here uses the rules they were made
    with (D695)."""
    plan0 = np.asarray(dc.ctx.model.plan, float)
    again = kpi_entry(dc, dc.history(), "today", plan0, _seed(advice_run_id))
    if again is None:
        return False

    def close(a: float, b: float) -> bool:
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1.0)

    return (
        again["window"] == today.window.model_dump()
        and close(again["median"], today.median)
        and set(again["ranges"]) == set(today.ranges)
        and all(
            close(x, y)
            for lv in today.ranges
            for x, y in zip(again["ranges"][lv], today.ranges[lv], strict=True)
        )
    )


def as_run_for_sets(session, sets, later, workspace: str) -> tuple[list[dict], list[dict]]:
    """For each predictions set with a KPI forecast whose window the later data covers:
    ({set key, forecast}, ...) and ({set key, code, message}, ...) for sets it couldn't
    re-forecast. One refit per set (bit-identical, as `caliper forecast`)."""
    from caliper.db.models import Run
    from caliper.forecast import check as ck

    done, failed = [], []
    for p in sets:
        key = ck._set_key(p)
        if not p.kpi_forecasts:
            continue
        lo = dt.date.fromisoformat(p.kpi_forecasts[0].window.first_day)
        hi = dt.date.fromisoformat(p.kpi_forecasts[0].window.last_day)
        if later.end is None or later.end < hi or later.start > lo:
            continue  # pending or not covered: nothing to score, so no refit
        row = session.get(Run, p.advice_run_id)
        if row is None or (row.workspace_id is not None and row.workspace_id != workspace):
            failed.append(
                {
                    "set": key,
                    "code": "E_RUN_NOT_FOUND",
                    "message": f"No advice run {p.advice_run_id} in workspace {workspace}.",
                }
            )
            continue
        try:
            dc = decision(session, p.advice_run_id)
            if dc.fit_run_id != p.fit_run_id:
                raise ForecastError(
                    "E_CHECK_AS_RUN_FIT",
                    f"Advice run {p.advice_run_id} is on fit {dc.fit_run_id}, the predictions "
                    f"say {p.fit_run_id}.",
                )
            today = next((k for k in p.kpi_forecasts if k.plan == "today"), None)
            if today is None or not same_rules(dc, today, p.advice_run_id):
                raise ForecastError(
                    "E_CHECK_AS_RUN_RULES",
                    "This checkout no longer makes the set's own `kpi.today` forecast from its "
                    "fit (the forecast rules, calibration or decision changed since it was "
                    "issued), so a re-forecast here wouldn't use the rules it was made with.",
                )
            f = as_run_forecast(dc, later, p.advice_run_id)
            if f is None:
                raise ForecastError("E_CHECK_AS_RUN_NONE", "No KPI forecast under the spend run.")
            if f["window"] != p.kpi_forecasts[0].window.model_dump():
                raise ForecastError(
                    "E_CHECK_AS_RUN_WINDOW",
                    f"The re-forecast's window {f['window']} isn't the predictions'.",
                )
        except VoiError as exc:
            failed.append({"set": key, "code": exc.code, "message": str(exc)})
            continue
        except ValueError as exc:
            failed.append({"set": key, "code": "E_FORECAST_SETUP", "message": str(exc)})
            continue
        except Exception as exc:  # noqa: BLE001 - one set's failure isn't the whole check's
            failed.append(
                {"set": key, "code": "E_CHECK_AS_RUN", "message": f"{type(exc).__name__}: {exc}"}
            )
            continue
        done.append({"set": key, "forecast": f})
    return done, failed


def replay_output(manifest, session) -> dict:
    p = manifest.params
    return forecast_for_advice(session, p["advice_run_id"], p["issued_on"])


def record_forecast(session, advice_run_id: str, issued_on: str, actor, workspace: str):
    """Compute and record the predictions as a `forecast` analysis run in `workspace` (the
    advice run must belong to it). Returns (run id, predictions)."""
    from caliper import analyses
    from caliper.db.models import Run

    row = session.get(Run, advice_run_id)
    if row is None or (row.workspace_id is not None and row.workspace_id != workspace):
        raise ForecastError(
            "E_RUN_NOT_FOUND",
            f"No advice run {advice_run_id} in workspace {workspace}.",
            hint="List runs: caliper runs list",
        )
    adv = _advice_manifest(session, advice_run_id)
    rid, out = analyses.record(
        session,
        "forecast",
        adv.data_snapshot_id,
        actor,
        workspace_id=workspace,
        params={"advice_run_id": advice_run_id, "issued_on": issued_on},
        reason="forecast",
    )
    return rid, {**out, "forecast_run_id": rid}

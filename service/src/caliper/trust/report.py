"""Build a trust report for one fit (D500-D504): the product's and the bench's one path.

`build` takes the fitted spec, the weekly data it was fitted on (conformed), the daily
snapshot (for readiness), the main fit's output with its pointwise log-likelihood, and a
fit function for the extra fits. It returns a `TrustReport` as a dict. It never touches
the database: `caliper.trust.service` records it as a run.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from caliper.contracts import ModelSpec
from caliper.engines import FitOutput, MMMDataset
from caliper.trust import checks as ck
from caliper.trust import grade as gr
from caliper.trust import recover

VERSION = "1"
#: With the fit checks (D665): in-sample and held-out-weeks fit.
VERSION_FIT_CHECKS = "2"
#: With refit stability (D666): the model refitted without its last 8 weeks.
VERSION_REFIT = "3"
#: With prior sensitivity (D667): the model refitted under a more sceptical ROI prior.
VERSION_PRIOR = "4"
#: Version 5 (D687): the recalibrated model-check lines (D686) that passed their holdout, the
#: prior check as per-channel notes.
VERSION_RECAL = "5"


@dataclass(frozen=True)
class Options:
    """What a report depends on besides the fit (recorded in the run's params)."""

    ensemble: bool = True
    backtests: bool = True
    region: bool = True
    #: the extra fits' sampler (chains as the fit's): they compare posterior medians
    aux_warmup: int = 500
    aux_draws: int = 500
    horizon_weeks: int = 13
    n_origins: int = 2
    min_train_weeks: int = 26

    def __post_init__(self) -> None:
        if not (self.aux_warmup >= 50 and self.aux_draws >= 50):
            raise ValueError("the extra fits need at least 50 warm-up and 50 kept draws")
        if not (1 <= self.horizon_weeks <= 52 and 0 <= self.n_origins <= 4):
            raise ValueError("horizon is 1-52 weeks and origins 0-4")
        if self.min_train_weeks < 8:
            raise ValueError("backtests train on at least 8 weeks")

    def to_params(self) -> dict:
        return asdict(self)

    @classmethod
    def from_params(cls, d: dict) -> Options:
        fields = set(cls.__dataclass_fields__)
        if set(d) != fields:
            raise ValueError(
                f"recorded options don't match this version's (unknown {sorted(set(d) - fields)}, "
                f"missing {sorted(fields - set(d))})"
            )
        return cls(**d)


FitFn = Callable[[ModelSpec, MMMDataset, bool], FitOutput]


def default_fit(spec: ModelSpec, data: MMMDataset, log_lik: bool = False) -> FitOutput:
    from caliper.engines.caliper_rust import ENGINE

    return ENGINE.fit(spec, data, log_lik=log_lik)


def _readiness(daily: MMMDataset | None, channels: list[str]) -> dict[str, dict]:
    """Per channel, readiness's values (D501): variation, collinearity, lockstep,
    demand_following, detectability."""
    if daily is None:
        return {c: {} for c in channels}
    from caliper.readiness import assess

    try:
        rep = assess(daily)
    except Exception:  # noqa: BLE001 - readiness unavailable: those checks are too
        return {c: {} for c in channels}
    out = {}
    for ch in rep.channels:
        out[ch.channel] = {k.name: k.value for k in ch.checks}
    return {c: out.get(c, {}) for c in channels}


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _claim_interval(fit: FitOutput, channel: str) -> tuple[float, float, float]:
    for e in fit.estimates:
        if e.channel == channel and e.metric == "roi":
            return float(e.estimate), float(e.ci_low), float(e.ci_high)
    raise KeyError(channel)


def calibration_features(spec: ModelSpec, wk: MMMDataset, rhat_max: float | None):
    """The interval calibration's features for a fit made here (as VOI builds them)."""
    from caliper import interval_calibration as ic

    n_weeks = len(wk.dates)
    return ic.Features(
        n_geos=len(wk.geos),
        n_weeks=n_weeks,
        n_channels=len(wk.channels),
        rhat_max=rhat_max,
        unsupported=tuple(ic.unsupported_config(spec.model_dump(mode="json"), {}, n_weeks)),
        tested=tuple(ic.tested_channels(spec.model_dump(mode="json"), n_weeks * 7)),
    )


def build(
    spec: ModelSpec,
    wk: MMMDataset,
    daily: MMMDataset | None,
    main: FitOutput,
    *,
    options: Options | None = None,
    fit_fn: FitFn = default_fit,
    business_model: str | None = None,
    business_model_source: str | None = None,
    tests: dict[str, dict] | None = None,
    features=None,
    grading: dict | None | bool = True,
    fit_run_id: str | None = None,
    fit_checks: bool = False,
    refit_stability: bool = False,
    prior_sensitivity: bool = False,
    recalibrated: bool = False,
) -> dict[str, Any]:
    """The trust report as a dict (`TrustReport`). `main` must carry `log_lik` (fit with
    `log_lik=True`). `tests`: per channel, a geo test's ROI readout {estimate, ci_low,
    ci_high, ci_level, ...}. `grading`: True for the installed table, None for none (the
    bench's dev runs), or a table. `fit_checks`: add the in-sample and held-out-weeks fit
    metrics (version 2, D665); version 1 reports, recorded before them, replay without.
    `refit_stability`: refit without the last 8 weeks and say how far each channel's median
    moves (version 3, D666; it needs `fit_checks`). `prior_sensitivity`: refit under a
    more sceptical ROI prior and say how far each channel's median follows it (version 4,
    D667; it needs `refit_stability`). `recalibrated`: the model-check lines recalibrated on
    D668's runs that passed D686's holdout (`checks.ADOPTED`), the regions' shared misses, the
    held-out bootstrap, each channel's recent share of spend, and the prior check as notes
    (version 5, D687; it needs `prior_sensitivity`)."""
    from caliper import claims
    from caliper import interval_calibration as ic
    from caliper.queries import raw_label

    if refit_stability and not fit_checks:
        raise ValueError("refit stability is version 3, which has the fit checks")
    if prior_sensitivity and not refit_stability:
        raise ValueError("prior sensitivity is version 4, which has refit stability")
    if recalibrated and not prior_sensitivity:
        raise ValueError("the recalibrated checks are version 5, which has prior sensitivity")
    t0 = time.perf_counter()
    opt = options or Options()
    table = gr.load() if grading is True else (grading or None)
    channels = [c.name for c in spec.channels]
    n_weeks = len(wk.dates)
    timing: dict[str, float] = {}
    warnings: list[str] = []
    diag = main.diagnostics
    converged = bool(diag.converged)
    if features is None:
        features = calibration_features(spec, wk, diag.rhat_max)
    main_med = ck.medians(main, channels)
    aux = {
        "warmup": min(opt.aux_warmup, spec.sampler.warmup),
        "draws": min(opt.aux_draws, spec.sampler.draws),
    }

    # --- robustness: the spec ensemble --------------------------------------------------
    t = time.perf_counter()
    ens: dict[str, Any] = {"members": [], "sampler": aux}
    member_med: dict[str, dict[str, float]] = {}
    member_fits: dict[str, FitOutput] = {"fitted": main}
    if opt.ensemble:
        for name, sp, what in ck.ensemble_members(spec, n_weeks):
            sp = ck.with_sampler(sp, opt.aux_warmup, opt.aux_draws)
            try:
                f = fit_fn(sp, wk, True)
            except Exception as exc:  # noqa: BLE001 - a member the engine refuses is reported
                ens["members"].append(
                    {"name": name, "change": what, "status": "refused", "reason": str(exc)[:300]}
                )
                continue
            member_med[name] = ck.medians(f, channels)
            member_fits[name] = f
            ens["members"].append(
                {
                    "name": name,
                    "change": what,
                    "status": "ok",
                    "rhat_max": _f(f.diagnostics.rhat_max),
                    "seconds": _f(f.wall_seconds),
                    "median_roi": member_med[name],
                }
            )
        if len(member_fits) > 1:
            ens["stacking"] = ck.stacking(member_fits, channels)
        for f in member_fits.values():
            if f is not main:
                f.draws.pop("log_lik", None)
    rob = ck.robustness(main_med, member_med, channels) if member_med else {}
    timing["robustness"] = time.perf_counter() - t

    # --- backtests: rolling origins against a seasonal baseline --------------------------
    t = time.perf_counter()
    bt: dict[str, Any] = {"origins": [], "horizon_weeks": opt.horizon_weeks, "sampler": aux}
    drift: dict[str, list[float]] = {c: [] for c in channels}
    held_points: list | None = [] if fit_checks else None
    if opt.backtests and opt.n_origins:
        from caliper.contracts.spec import Holdout
        from caliper.engines.caliper_rust import region_seasonality_as

        for o in ck.origins_for(n_weeks, opt.horizon_weeks, opt.n_origins, opt.min_train_weeks):
            end = o + opt.horizon_weeks
            sub = wk.head(end)
            sp = ck.scaled_knots(spec, n_weeks, end).model_copy(
                update={"holdout": Holdout(last_n_periods=opt.horizon_weeks)}
            )
            sp = ck.with_sampler(sp, opt.aux_warmup, opt.aux_draws)
            try:
                # a shorter history refits the fitted model, not one without its terms (D626)
                with region_seasonality_as(spec, list(wk.dates)):
                    f = fit_fn(sp, sub, False)
                err = ck.forecast_errors(f, sp, sub, o, opt.horizon_weeks, held_points)
            except Exception as exc:  # noqa: BLE001
                bt["origins"].append({"origin": o, "status": "refused", "reason": str(exc)[:300]})
                continue
            med = ck.medians(f, channels)
            for c in channels:
                s = ck.log_shift(med.get(c), main_med.get(c))
                if s is not None:
                    drift[c].append(s)
            bt["origins"].append(
                {"origin": o, "status": "ok", **(err or {"note": "no baseline"}), "median_roi": med}
            )
        ok = [x for x in bt["origins"] if x.get("mae_baseline")]
        if ok:
            mm = float(np.mean([x["mae_model"] for x in ok]))
            mb = float(np.mean([x["mae_baseline"] for x in ok]))
            bt["forecast_ratio"] = mm / mb if mb > 0 else None
    if not bt["origins"]:
        bt["note"] = (
            f"{n_weeks} weeks of history: backtests need at least "
            f"{opt.min_train_weeks + opt.horizon_weeks}"
        )
    timing["backtest"] = time.perf_counter() - t

    # --- refit stability: without the last weeks (D666) --------------------------------------
    rs: dict[str, Any] | None = None
    if refit_stability:
        t = time.perf_counter()
        k = ck.REFIT_DROP_WEEKS
        left = n_weeks - k - spec.holdout.last_n_periods
        if left < opt.min_train_weeks:
            rs = {
                "dropped_weeks": k,
                "status": "skipped",
                "reason": f"{n_weeks} weeks of history: dropping {k} would leave {left} to fit "
                f"on, under {opt.min_train_weeks}",
                "channels": [],
            }
        else:
            from caliper.engines.caliper_rust import region_seasonality_as

            short = wk.head(n_weeks - k)
            sp, notes = ck.refit_spec(spec, short)
            sp = ck.with_sampler(
                ck.scaled_knots(sp, n_weeks, n_weeks - k), opt.aux_warmup, opt.aux_draws
            )
            try:
                if not sp.channels:
                    raise ValueError("no channel spent before the dropped weeks")
                with region_seasonality_as(spec, list(wk.dates)):
                    f = fit_fn(sp, short, False)
                rs = ck.refit_stability(
                    main_med,
                    ck.log_sds(main, channels),
                    ck.medians(f, [c.name for c in sp.channels]),
                    k,
                    notes,
                    _f(f.diagnostics.rhat_max),
                )
            except Exception as exc:  # noqa: BLE001 - reported, never fatal
                rs = {
                    "dropped_weeks": k,
                    "status": "refused",
                    "reason": f"{type(exc).__name__}: {exc}"[:300],
                    "channels": [],
                }
        rs["sampler"] = aux
        if recalibrated:
            rs["recent_spend"] = ck.recent_spend(wk, k, channels)
        rs["warnings"] = ck.refit_warnings(rs)
        timing["refit_stability"] = time.perf_counter() - t

    # --- prior sensitivity: a more sceptical ROI prior (D667) --------------------------------
    ps: dict[str, Any] | None = None
    if prior_sensitivity:
        t = time.perf_counter()
        sp, priors = ck.prior_spec(spec)
        sds = ck.log_sds(main, channels)
        try:
            f = fit_fn(ck.with_sampler(sp, opt.aux_warmup, opt.aux_draws), wk, False)
            ps = ck.prior_sensitivity(
                main_med, sds, ck.medians(f, channels), priors, _f(f.diagnostics.rhat_max)
            )
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            # the per-channel width part needs no refit, so it is kept (D667 review)
            ps = {
                **ck.prior_sensitivity(main_med, sds, {}, priors),
                "status": "refused",
                "reason": f"{type(exc).__name__}: {exc}"[:300],
            }
        ps["sampler"] = aux
        if recalibrated:  # a note per channel, not a warning (D686, the owner's call)
            ps["warnings"] = []
            ps["notes"] = ck.prior_notes(ps)
        else:
            ps["warnings"] = ck.prior_warnings(ps)
        timing["prior_sensitivity"] = time.perf_counter() - t

    # --- fit checks: in-sample and held-out weeks (D665) -------------------------------------
    fc: dict[str, Any] | None = None
    if fit_checks:
        try:
            ins = ck.in_sample_fit(main, spec, wk, regional=recalibrated)
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            ins = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        held = ck.held_out_fit(held_points or [], ins.get("kpi_range"))
        held["horizon_weeks"] = opt.horizon_weeks
        if not held["weeks"]:
            held["note"] = bt.get("note") or (
                "no backtest origin could be compared (KPI gaps, or the refits were refused)"
            )
        if recalibrated:
            held["comparison"] = ck.held_out_comparison(held_points or [])
            fc = {
                "in_sample": ins,
                "held_out": held,
                "adopted": dict(ck.ADOPTED),
                "warnings": ck.fit_warnings_v5(ins, held),
            }
        else:
            fc = {"in_sample": ins, "held_out": held, "warnings": ck.fit_warnings(ins, held)}

    # --- influence: weeks (PSIS), the largest region (a refit), channels (readiness) ------
    t = time.perf_counter()
    inf: dict[str, Any] = {}
    try:
        inf["weeks"] = ck.week_influence(main, channels)
    except Exception as exc:  # noqa: BLE001
        inf["weeks"] = {"error": str(exc)[:300], "shift": dict.fromkeys(channels)}
    region_shift: dict[str, float | None] = dict.fromkeys(channels)
    if opt.region and len(wk.geos) >= 3:
        g = ck.largest_region(wk)
        sp = ck.with_sampler(spec, opt.aux_warmup, opt.aux_draws)
        try:
            f = fit_fn(sp, ck.drop_region(wk, g), False)
            med = ck.medians(f, channels)
            region_shift = {c: ck.log_shift(med.get(c), main_med.get(c)) for c in channels}
            inf["region"] = {"left_out": wk.geos[g], "status": "ok", "median_roi": med}
        except Exception as exc:  # noqa: BLE001
            inf["region"] = {"left_out": wk.geos[g], "status": "refused", "reason": str(exc)[:300]}
    else:
        inf["region"] = {"status": "skipped", "reason": f"{len(wk.geos)} regions"}
    main.draws.pop("log_lik", None)
    ready = _readiness(daily, channels)
    timing["influence"] = time.perf_counter() - t

    # --- recoverability ---------------------------------------------------------------------
    profile, pnote = recover.profile_for(n_weeks, len(wk.geos), len(channels))
    cell = recover.lookup(spec.geo_scale, business_model, profile)
    rec = {
        "profile": profile,
        "profile_note": pnote,
        "business_model": business_model,
        "cell": cell,
    }
    if business_model is None:
        warnings.append(
            "No business model was given, so recoverability uses simulated brands of every model."
        )

    # --- claims -------------------------------------------------------------------------------
    wb = inf["weeks"]
    infl_share = (
        wb["khat_bad_weeks"] / wb["n_weeks"]
        if wb.get("khat_bad_weeks") is not None and wb.get("n_weeks")
        else None
    )
    out_claims = []
    for c in channels:
        mean, lo, hi = _claim_interval(main, c)
        cal = ic.calibrated_block("roi", lo, hi, 0.9, features, converged, channel=c)
        rule = claims.ruling("roi", lo, hi, converged, 0.9, cal)
        r = ready.get(c, {})
        rb = rob.get(c, {})
        values = {
            "ensemble_spread": rb.get("spread") if member_med else None,
            "ensemble_sides": (1.0 if rb.get("sides_disagree") else 0.0) if member_med else None,
            "cell_error": None if cell is None else cell["median_abs_log_error"],
            "demand_following": _f(r.get("demand_following")),
            "detectability": _f(r.get("detectability")),
            "variation": _f(r.get("variation")),
            "vif": _f(r.get("collinearity")),
            "lockstep": _f(r.get("lockstep")),
            "forecast_ratio": _f(bt.get("forecast_ratio")),
            "roi_drift": max(drift[c]) if drift[c] else None,
            "region_shift": region_shift.get(c),
            "week_shift": _f((wb.get("shift") or {}).get(c)),
            "influential_weeks": infl_share,
        }
        test = (tests or {}).get(c)
        ag = ck.agreement(main_med[c], lo, hi, test) if test else None
        g = gr.grade(values, table, None if ag is None else ag["z"])
        out_claims.append(
            {
                "channel": c,
                "metric": "roi",
                "estimate": mean,
                "median": main_med[c],
                "ci_low": lo,
                "ci_high": hi,
                "ci_level": 0.9,
                "interval_label": raw_label(0.9),
                "calibrated_interval": cal,
                "decision_ready": rule["ready"],
                "decision_ready_reason": rule["reason"],
                **g,
            }
        )
    graded = [x for x in out_claims if x["grade"]]
    counts = {k: sum(x["grade"] == k for x in graded) for k in gr.GRADES}
    if graded:
        summary = (
            f"{len(graded)} channel ROI claims graded: "
            + ", ".join(f"{n} {k}" for k, n in counts.items() if n)
            + f". {sum(x['decision_ready'] for x in out_claims)} decision-ready. "
            "A grade says how well a claim held up against the checks below; "
            "decision-ready says whether its calibrated interval clears break-even."
        )
    else:
        summary = "Checks ran; no grading table is installed, so nothing is graded."
    out = {
        "trust_report_version": VERSION_RECAL
        if recalibrated
        else VERSION_PRIOR
        if prior_sensitivity
        else VERSION_REFIT
        if refit_stability
        else VERSION_FIT_CHECKS
        if fit_checks
        else VERSION,
        "grading_version": (table or {}).get("version"),
        "fit_run_id": fit_run_id,
        "status": "ok",
        "refusal": None,
        "summary": summary,
        "business_model": business_model,
        "business_model_source": business_model_source,
        "claims": out_claims,
        "ensemble": ens,
        "backtest": bt,
        "influence": {**inf, "readiness": ready},
        "recoverability": rec,
        "seconds": time.perf_counter() - t0,
        "timing": timing,
        "warnings": warnings,
        "converged": converged,
    }
    if fc is not None:
        out["fit_checks"] = fc
    if rs is not None:
        out["refit_stability"] = rs
    if ps is not None:
        out["prior_sensitivity"] = ps
    return out


def refused(reason: str, fit_run_id: str | None = None) -> dict[str, Any]:
    """A report for a fit the engine refused or data it can't use: no grade, the reason."""
    return {
        "trust_report_version": VERSION,
        "grading_version": (gr.load() or {}).get("version"),
        "fit_run_id": fit_run_id,
        "status": "refused",
        "refusal": reason,
        "summary": f"Not graded: {reason}",
        "claims": [],
        "warnings": [],
    }


__all__ = ["Options", "VERSION", "build", "calibration_features", "default_fit", "refused"]

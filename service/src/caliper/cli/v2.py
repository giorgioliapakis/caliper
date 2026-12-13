"""Caliper v2 CLI commands: `caliper multiverse`, `caliper spikein`, `caliper diagnose` (D715).

Registered on the main app by `register(app)`. Every command takes `--json` and
returns the standard envelope.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from caliper.cli.main import JsonOpt, WsOpt, _require_workspace, _txn
from caliper.cli.output import emit
from caliper.contracts import ChannelSpec, Envelope, ModelSpec
from caliper.contracts.spec import SamplerSettings


def _load_folder_dataset(folder: Path):
    """Validate a data-contract folder and return `(weekly_dataset, default_spec, manifest)`."""
    from caliper.data.load import to_dataset
    from caliper.data.validate import validate
    from caliper.engines.checks import conform

    rep, src = validate(folder)
    try:
        if not rep.ok or src is None or rep.manifest is None:
            raise ValueError(
                "Dataset failed validation: "
                + "; ".join(f"{e.code}: {e.message}" for e in rep.errors)
            )
        ds = to_dataset(src, rep.manifest)
    finally:
        if src is not None and hasattr(src, "con"):
            src.con.close()
    kpi_is_rev = bool(rep.manifest.kpi.is_revenue)
    spec = ModelSpec(
        kpi=rep.manifest.kpi.name,
        kpi_is_revenue=kpi_is_rev,
        time_grain="week",
        geo_level=rep.manifest.geo_unit,
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
    )
    wk, _ = conform(spec, ds)
    knots = max(2, len(wk.dates) // 4)
    spec = spec.model_copy(update={"knots": knots})
    return wk, spec, rep.manifest


def multiverse_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    chains: Annotated[int, typer.Option(help="MCMC chains per spec.")] = 4,
    warmup: Annotated[int, typer.Option(help="Warmup draws per chain.")] = 500,
    draws: Annotated[int, typer.Option(help="Posterior draws per chain.")] = 500,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    sceptical: Annotated[
        bool, typer.Option("--sceptical/--no-sceptical", help="Include sceptical-prior spec.")
    ] = True,
    json_: JsonOpt = False,
) -> None:
    """Fit a causal specification multiverse (baseline, geo_trend, long_carryover,
    smoother_baseline, optional sceptical_prior), stack via PSIS-LOO, decompose
    within- vs between-model uncertainty, and rank geo-test priorities."""
    from caliper.multiverse import (
        default_multiverse_specs,
        rank_experiments_by_disagreement,
        run_multiverse,
    )

    try:
        wk, base_spec, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    base_spec = base_spec.model_copy(
        update={
            "sampler": SamplerSettings(
                chains=chains,
                warmup=warmup,
                draws=draws,
                seed=seed,
                target_accept=0.9,
                init_radius=0.5,
            )
        }
    )
    specs = default_multiverse_specs(base_spec, n_weeks=len(wk.dates), include_sceptical=sceptical)
    mv = run_multiverse(base_spec, wk, specs=specs, seed=seed)
    ranked = rank_experiments_by_disagreement(mv)
    data = {
        **mv.to_summary(),
        "experiment_priority": [
            {
                "rank": idx + 1,
                "channel": c.channel,
                "priority_score": round(c.priority_score, 4),
                "spend_share": round(c.spend_share, 4),
                "between_log_sd": round(c.between_log_sd, 4),
                "spec_spread_ratio": round(c.spec_spread_ratio, 2),
                "driving_spec": c.driving_spec,
            }
            for idx, c in enumerate(ranked)
        ],
    }
    emit(
        Envelope.success(
            data,
            next_steps=[
                f"Design a geo test for top-disagreement channel '{ranked[0].channel}'."
                if ranked
                else "Inspect stacked intervals."
            ],
        ),
        json_,
    )


def spikein_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    true_roi: Annotated[
        float, typer.Option(help="Planted ground-truth ROI of probe channel.")
    ] = 2.0,
    spend_share: Annotated[
        float, typer.Option(help="Probe spend as fraction of total media spend.")
    ] = 0.08,
    geo_trend: Annotated[
        bool, typer.Option("--geo-trend/--no-geo-trend", help="Enable shrunk per-region trend.")
    ] = True,
    chains: Annotated[int, typer.Option(help="MCMC chains.")] = 4,
    warmup: Annotated[int, typer.Option(help="Warmup draws per chain.")] = 500,
    draws: Annotated[int, typer.Option(help="Posterior draws per chain.")] = 500,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    json_: JsonOpt = False,
) -> None:
    """Inject a synthetic probe channel with known ground-truth ROI directly onto this
    dataset's real KPI panel, refit, and score recovery with proper scoring rules."""
    from caliper.spikein import run_spikein

    try:
        wk, spec, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    spec = spec.model_copy(
        update={
            "geo_trend": geo_trend,
            "sampler": SamplerSettings(
                chains=chains,
                warmup=warmup,
                draws=draws,
                seed=seed,
                target_accept=0.9,
                init_radius=0.5,
            ),
        }
    )
    res = run_spikein(spec, wk, true_roi=true_roi, spend_share=spend_share, seed=seed)
    emit(
        Envelope.success(
            res.to_dict(),
            next_steps=[
                "Check `covered_90` and `winkler_90` to verify recoverability on this brand's noise."
            ],
        ),
        json_,
    )


def diagnose_cmd(
    workspace: WsOpt = "default",
    json_: JsonOpt = False,
) -> None:
    """Diagnose a workspace's measurement setup and list optimization actions split into
    `agent_executable` vs `human_or_external_required`."""
    from caliper import decisions, queries
    from caliper.mcp.advisor import build_diagnosis
    from caliper.trust.service import TrustError, get_report

    def go(s):
        _require_workspace(s, workspace)
        dh = queries.data_health(s, workspace)
        answers = [a.model_dump(mode="json") for a in queries.channel_roi(s, workspace)]
        fit = queries.latest_fit(s, workspace)
        pending = len(decisions.list_proposals(s, workspace, status="pending"))
        fit_meta = None
        if fit is not None:
            spec = (fit.manifest or {}).get("spec") or {}
            diag = (fit.result or {}).get("diagnostics") or {}
            has_trust = False
            try:
                get_report(s, workspace, fit.id)
                has_trust = True
            except TrustError:
                has_trust = False
            fit_meta = {
                "run_id": fit.id,
                "engine": (fit.manifest or {}).get("engine"),
                "converged": diag.get("converged"),
                "geo_trend": bool(spec.get("geo_trend")),
                "controls": list(spec.get("controls") or []),
                "has_trust_report": has_trust,
            }
        return build_diagnosis(
            data_health=dh,
            answers=answers,
            fit_meta=fit_meta,
            pending_proposals=pending,
        )

    data = _txn(go, json_)
    emit(Envelope.success(data), json_)


def anomalies_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    z_threshold: Annotated[
        float, typer.Option(help="Robust MAD |z-score| threshold to flag an anomaly.")
    ] = 3.0,
    top: Annotated[int, typer.Option(help="Maximum anomalies to return.")] = 25,
    json_: JsonOpt = False,
) -> None:
    """Detect unexplained national and per-geo KPI residual anomalies (D718).

    Fits a fast deterministic panel baseline (geo levels, per-geo linear trends,
    smooth national seasonality, media spend, and controls) and returns pure
    (scope, date, geo, observed, expected, residual, pct_surprise, z_score, direction)
    records with zero assumptions about cause.
    """
    from caliper.anomalies import detect_anomalies

    try:
        wk, _, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    res = detect_anomalies(wk, z_threshold=z_threshold, top_n=top)
    emit(Envelope.success(res), json_)


def iterate_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    chains: Annotated[int, typer.Option(help="MCMC chains per candidate spec.")] = 2,
    warmup: Annotated[int, typer.Option(help="Warmup draws per chain.")] = 250,
    draws: Annotated[int, typer.Option(help="Posterior draws per chain.")] = 250,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    verify_spikein: Annotated[
        bool, typer.Option(help="Verify promoted spec with a planted-truth spike-in check.")
    ] = True,
    json_: JsonOpt = False,
) -> None:
    """Run one safe autonomous model-improvement cycle on a dataset folder.

    Scores candidate specs strictly on out-of-sample PSIS-LOO ELPD + spike-in
    truth recovery (never ROI), promotes improvements only when verified, and
    returns prioritized `data_requests` for the user.
    """
    from caliper.data.validate import validate
    from caliper.iterate import iterate_model

    try:
        rep, src = validate(folder)
        if src is not None and hasattr(src, "con"):
            src.con.close()
        val_warnings = [w.model_dump(mode="json") for w in rep.warnings]
        wk, base_spec, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    spec = base_spec.model_copy(
        update={
            "sampler": SamplerSettings(
                chains=chains,
                warmup=warmup,
                draws=draws,
                seed=seed,
                target_accept=0.9,
                init_radius=0.5,
            )
        }
    )
    res = iterate_model(
        spec,
        wk,
        validation_warnings=val_warnings,
        verify_spikein=verify_spikein,
    )
    emit(Envelope.success(res.to_dict()), json_)


def register(app: typer.Typer) -> None:
    app.command("multiverse")(multiverse_cmd)
    app.command("spikein")(spikein_cmd)
    app.command("diagnose")(diagnose_cmd)
    app.command("anomalies")(anomalies_cmd)
    app.command("iterate")(iterate_cmd)
    app.command("screen-controls")(screen_controls_cmd)
    app.command("tv-roi")(tv_roi_cmd)
    app.command("voi-roadmap")(voi_roadmap_cmd)
    app.command("blindspot")(blindspot_cmd)
    app.command("playbook")(playbook_cmd)


def screen_controls_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    min_gain: Annotated[
        float, typer.Option(help="Minimum out-of-sample RMSE reduction fraction to accept.")
    ] = 0.005,
    mediator_corr: Annotated[
        float, typer.Option(help="Lagged spend correlation threshold for mediator rejection.")
    ] = 0.65,
    json_: JsonOpt = False,
) -> None:
    """Proactively screen control columns in `controls_daily` without requiring an anomaly.

    Checks each control for post-treatment mediator leakage, spend collinearity, and
    time-blocked out-of-sample KPI prediction gain.
    """
    from caliper.controls_screen import screen_controls

    try:
        wk, _, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    res = screen_controls(
        wk,
        min_oos_gain_pct=min_gain,
        mediator_corr_threshold=mediator_corr,
    )
    emit(Envelope.success(res.to_dict()), json_)


def tv_roi_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    knots: Annotated[int, typer.Option(help="Smooth time knots across the date range.")] = 5,
    json_: JsonOpt = False,
) -> None:
    """Estimate smooth time-varying channel ROI with 90% intervals and drift diagnosis."""
    from caliper.time_varying import estimate_time_varying_roi

    try:
        wk, _, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    res = estimate_time_varying_roi(wk, n_knots=knots)
    emit(Envelope.success(res.to_dict()), json_)


def voi_roadmap_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    horizon_quarters: Annotated[int, typer.Option(help="Planning horizon in quarters.")] = 4,
    test_weeks: Annotated[int, typer.Option(help="Holdout duration in weeks.")] = 4,
    holdout_share: Annotated[float, typer.Option(help="Share of geos held out.")] = 0.20,
    chains: Annotated[int, typer.Option(help="MCMC chains per multiverse member.")] = 2,
    warmup: Annotated[int, typer.Option(help="Warmup draws per chain.")] = 250,
    draws: Annotated[int, typer.Option(help="Posterior draws per chain.")] = 250,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    json_: JsonOpt = False,
) -> None:
    """Compute multi-quarter net expected dollar VOI for geo-testing each channel."""
    from caliper.engines.response import StackedResponseSurface
    from caliper.multiverse import run_multiverse
    from caliper.voi_multi import compute_multi_quarter_voi

    try:
        wk, base_spec, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    spec = base_spec.model_copy(
        update={
            "sampler": SamplerSettings(
                chains=chains,
                warmup=warmup,
                draws=draws,
                seed=seed,
                target_accept=0.9,
                init_radius=0.5,
            )
        }
    )
    mv = run_multiverse(spec, wk)
    surf = StackedResponseSurface.from_multiverse(
        mv, wk, horizon_weeks=13, n_mixture_draws=800, seed=seed
    )
    res = compute_multi_quarter_voi(
        surf,
        mv.stacked_roi_draws,
        horizon_quarters=horizon_quarters,
        test_weeks=test_weeks,
        holdout_share=holdout_share,
        seed=seed,
    )
    emit(Envelope.success(res.to_dict()), json_)


def blindspot_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    shares: Annotated[
        str, typer.Option(help="Comma-separated spend shares to probe (e.g. 0.02,0.05,0.10,0.20).")
    ] = "0.02,0.05,0.10,0.20",
    true_roi: Annotated[float, typer.Option(help="Planted ground-truth ROI for each probe.")] = 2.0,
    chains: Annotated[int, typer.Option(help="MCMC chains per probe.")] = 2,
    warmup: Annotated[int, typer.Option(help="Warmup draws per chain.")] = 250,
    draws: Annotated[int, typer.Option(help="Posterior draws per chain.")] = 250,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    json_: JsonOpt = False,
) -> None:
    """Map the minimum spend share where MMM reliably recovers planted truth on this dataset."""
    from caliper.blindspot import run_blindspot_map

    try:
        wk, base_spec, _ = _load_folder_dataset(folder)
        share_vals = tuple(float(s.strip()) for s in shares.split(",") if s.strip())
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    spec = base_spec.model_copy(
        update={
            "sampler": SamplerSettings(
                chains=chains,
                warmup=warmup,
                draws=draws,
                seed=seed,
                target_accept=0.9,
                init_radius=0.5,
            )
        }
    )
    res = run_blindspot_map(spec, wk, spend_shares=share_vals, true_roi=true_roi, seed=seed)
    emit(Envelope.success(res.to_dict()), json_)


def playbook_cmd(
    folder: Annotated[Path, typer.Argument(help="Validated data-contract folder.")],
    test_channel: Annotated[
        str | None, typer.Option(help="Channel to lock in Q1 while geo-testing (default: highest uncertainty).")
    ] = None,
    total_mult: Annotated[
        float, typer.Option(help="Quarterly total budget multiplier (1.0 flat, 0.8 cut, 1.2 scale).")
    ] = 1.0,
    chains: Annotated[int, typer.Option(help="MCMC chains per multiverse member.")] = 2,
    warmup: Annotated[int, typer.Option(help="Warmup draws per chain.")] = 250,
    draws: Annotated[int, typer.Option(help="Posterior draws per chain.")] = 250,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    json_: JsonOpt = False,
) -> None:
    """Simulate a Q1 (test-locked) -> Q2 (conditional on Low/Mid/High test readout) budget playbook."""
    from caliper.engines.response import StackedResponseSurface
    from caliper.multiverse import run_multiverse
    from caliper.playbook import build_contingency_playbook

    try:
        wk, base_spec, _ = _load_folder_dataset(folder)
    except Exception as exc:
        emit(Envelope.failure("E_BAD_DATA", str(exc)), json_)

    spec = base_spec.model_copy(
        update={
            "sampler": SamplerSettings(
                chains=chains,
                warmup=warmup,
                draws=draws,
                seed=seed,
                target_accept=0.9,
                init_radius=0.5,
            )
        }
    )
    mv = run_multiverse(spec, wk)
    surf = StackedResponseSurface.from_multiverse(
        mv, wk, horizon_weeks=13, n_mixture_draws=800, seed=seed
    )
    res = build_contingency_playbook(
        surf,
        mv.stacked_roi_draws,
        test_channel=test_channel,
        total_mult=total_mult,
    )
    emit(Envelope.success(res.to_dict()), json_)

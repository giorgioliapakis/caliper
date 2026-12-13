"""MCP server: read tools plus one write tool, `propose` (brief section 6.6).

Agents connect over stdio (`caliper mcp`) or streamable HTTP. Tools return the
standard envelope as structured output. The server authenticates with an
agent token (CALIPER_TOKEN) and refuses any other kind of token, so it can read
and propose but never approve. Every tool that touches a workspace's data needs
that token to have been issued for the workspace (D100), like the HTTP API.
"""

from __future__ import annotations

import os
from typing import Any

from mcp.server.mcpserver import MCPServer
from sqlalchemy.orm import Session

from caliper import decisions, queries
from caliper.auth import resolve
from caliper.contracts import Actor, Envelope, Problem
from caliper.contracts.envelope import validation_problems
from caliper.contracts.proposal import ProposalIn
from caliper.db import get_engine
from caliper.decisions import DecisionError
from caliper.workspaces import AccessError, require_access

INSTRUCTIONS = """Caliper answers marketing measurement questions with intervals and provenance.
Every answer says whether it is decision-ready: the fit converged and the whole
90% interval sits on one side of break-even (1.0 for ROI; zero for a contribution),
with `decision_ready_reason` saying why. The trust grade (A-D) is a separate field:
how well the claim held up in the fit's trust report (`trust_report`); it is null
until someone runs `caliper trust run`. You can read anything and create
proposals with `propose`, citing converged fits of the current model; a person
approves them. Never present an estimate without its interval and caveats."""

server = MCPServer(name="caliper", instructions=INSTRUCTIONS)
_engine = None


def _session() -> Session:
    global _engine
    _engine = _engine or get_engine()
    return Session(_engine)


def _actor(s: Session) -> Actor | None:
    """The agent behind CALIPER_TOKEN. A person's token is refused: the MCP server never acts as a person."""
    who = resolve(s, os.environ.get("CALIPER_TOKEN"))
    return who if who is not None and who.kind in ("agent", "schedule") else None


def _no_token() -> dict[str, Any]:
    return Envelope.failure(
        "E_UNAUTHENTICATED",
        "The MCP server needs an agent token in CALIPER_TOKEN.",
        hint="An admin issues one for a workspace: caliper auth token --for agent:<name> -w <ws>",
    ).model_dump(mode="json")


def _gate(s: Session, workspace: str) -> dict[str, Any] | None:
    """None if the agent may use the workspace; otherwise the error envelope to return."""
    who = _actor(s)
    if who is None:
        return _no_token()
    try:
        require_access(s, workspace, who)
    except AccessError as exc:
        return Envelope(ok=False, errors=exc.problems).model_dump(mode="json")
    return None


def _not_yet(tool: str, milestone: str) -> dict[str, Any]:
    return Envelope.failure("E_NOT_AVAILABLE", f"{tool} arrives in {milestone}.").model_dump(
        mode="json"
    )


@server.tool(
    description="Return on ad spend per channel from the latest model, with 90% intervals."
)
def channel_roi(workspace: str = "default", channel: str | None = None) -> dict[str, Any]:
    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        answers = queries.channel_roi(s, workspace, channel)
    if not answers:
        return Envelope.success(
            [], warnings=[Problem(code="W_NO_FIT", message="No model has been fitted yet.")]
        ).model_dump(mode="json")
    return Envelope.success([a.model_dump(mode="json") for a in answers]).model_dump(mode="json")


@server.tool(
    description="Freshness, volume and geo coverage of a workspace's loaded data, per channel. "
    "Missing days are null."
)
def data_health(workspace: str = "default") -> dict[str, Any]:
    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        return Envelope.success(queries.data_health(s, workspace)).model_dump(mode="json")


@server.tool(
    description="What changed in return on ad spend between the latest model fit and the newest "
    "earlier fit comparable with it (same engine, KPI, spec and dataset, only newer data): each "
    "channel's estimate, interval, decision-ready flag and caveats, before and after, plus each "
    "fit's run id, spec hash and data window. Empty, with the reason and a next step, otherwise."
)
def what_changed(workspace: str = "default") -> dict[str, Any]:
    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        out = queries.roi_changes(s, workspace)
    warnings, next_steps = queries.roi_changes_guidance(out)
    return Envelope.success(
        out.model_dump(mode="json"), warnings=warnings, next_steps=next_steps
    ).model_dump(mode="json")


@server.tool(
    description="Create a proposal (budget change, test launch, stop test, spec change). "
    "Checked against hard caps. A budget change must cite a converged fit of the current "
    "model in evidence_run_ids (else E_EVIDENCE_NOT_CONVERGED). A person must approve it."
)
def propose(
    proposal: dict[str, Any], workspace: str = "default", dry_run: bool = False
) -> dict[str, Any]:
    try:
        body = ProposalIn.model_validate(proposal)
    except ValueError as exc:  # every error, with its field path and a hint (D166)
        problems = validation_problems(exc, "E_BAD_PROPOSAL", "proposal", "proposal_in", proposal)
        return Envelope(ok=False, errors=problems).model_dump(mode="json")
    with _session() as s:
        who = _actor(s)
        if who is None:
            return _no_token()
        try:
            out = decisions.create(s, workspace, who, body, dry_run=dry_run)
            data = (
                out.model_dump(mode="json") if out else decisions.dry_run_result(s, workspace, body)
            )
            s.commit()
        except (DecisionError, AccessError) as exc:
            return Envelope(ok=False, errors=exc.problems).model_dump(mode="json")
    return Envelope.success(
        data, next_steps=["A person reviews it on the Approvals page."]
    ).model_dump(mode="json")


@server.tool(
    description="Status of proposals in a workspace, optionally filtered by status. "
    "decided_by says who approved or rejected each one, as kind:id (user:<email> or "
    "system:auto-approve), like the audit log's actor; approved_by is the same decider in "
    "its old form, kept for compatibility."
)
def proposal_status(workspace: str = "default", status: str | None = None) -> dict[str, Any]:
    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        items = [p.model_dump(mode="json") for p in decisions.list_proposals(s, workspace, status)]
    return Envelope.success(items).model_dump(mode="json")


@server.tool(
    description="Advice on which test to run next: candidate geo tests (pause, raise or "
    "alternate a channel in some regions) ranked by the model's estimate of how much each "
    "would improve the budget plan (value of information against the plan, net of the "
    "test's own cost), with the chance each changes the plan and how. Says plainly when no "
    "test is worth running. Advice, not a proven pick: on simulated brands the ranking has "
    "not chosen a better channel to test than chance (D642), so present it as a starting "
    "point (warning W_VOI_ADVICE_ONLY, field `advice_note`). "
    "`run_id` is a fit of the Caliper engine (default: the workspace's latest fit); "
    "`widen` is a model-error tau (default 0.5, which corrects the fit's too-narrow "
    "intervals), 'none' or 'calibrated'. `gate` (opt-in, 0.8 chosen on dev) adds the "
    "confident re-plan at that confidence: only channels the data has informed move, to the "
    "plan whose bad case (its gain at the 1 - gate quantile) is best. Records a replayable analysis run."
)
def recommend_test(
    workspace: str = "default",
    run_id: str | None = None,
    weeks: list[int] | None = None,
    shares: list[float] | None = None,
    designs: list[str] | None = None,
    cap_monthly: float | None = None,
    adjustable: list[str] | None = None,
    widen: str | float | None = 0.5,
    gate: float | None = None,
    top: int = 10,
) -> dict[str, Any]:
    from caliper.voi.service import Options, VoiError, compute_recommendation, parse_widen, slim

    try:
        opt = Options(
            **{
                k: tuple(v) if isinstance(v, list) else v
                for k, v in {
                    "weeks": weeks,
                    "shares": shares,
                    "designs": designs,
                    "adjustable": adjustable,
                }.items()
                if v is not None
            },
            cap_monthly=cap_monthly,
            widen=parse_widen(widen),
            gate=gate,
        )
    except (TypeError, ValueError) as exc:
        return Envelope.failure("E_VOI_OPTION", str(exc)).model_dump(mode="json")
    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        rid = run_id
        if rid is None:
            fit = queries.latest_fit(s, workspace)
            if fit is None:
                return Envelope.failure(
                    "E_NO_FIT", "No model has been fitted yet.", hint="Fit one first: caliper fit"
                ).model_dump(mode="json")
            rid = fit.id
        try:
            # read-only (brief 6.6: `propose` is the only MCP write): nothing recorded,
            # no draws cached; `caliper recommend-test` records a replayable run
            out = compute_recommendation(s, rid, opt, workspace)
        except VoiError as exc:
            return Envelope.failure(exc.code, str(exc), hint=exc.hint).model_dump(mode="json")
        finally:
            s.rollback()
    warnings = [Problem(code="W_VOI", message=m) for m in out.get("warnings", [])]
    warnings.append(Problem(code="W_VOI_ADVICE_ONLY", message=out["advice_note"]))
    return Envelope.success(
        {"fit_run_id": rid, "recorded": False, **slim(out, top)},
        warnings=warnings,
        next_steps=[f"To record a replayable run: caliper recommend-test {rid}"],
    ).model_dump(mode="json")


@server.tool(
    description="Design a geo test on the workspace's newest loaded data (or `snapshot`): "
    "which regions to treat and which stay in control, the smallest effect it would detect "
    "(MDE), its power against the effect the latest fit expects, the revenue it puts at risk "
    "(read by the holdout cap), flags such as underpowered, and the launch change list "
    "(regions, channel, dates, treatment). `treatment`: geo_holdout, geo_scale_down or "
    "geo_scale_up. Read-only: nothing is recorded; `caliper design` records the design run a "
    "launch_test proposal must cite."
)
def design_test(
    channel: str,
    start_date: str,
    end_date: str,
    workspace: str = "default",
    treatment: str = "geo_holdout",
    scale: float | None = None,
    max_share: float = 0.3,
    post_period_days: int = 14,
    exclude_geos: list[str] | None = None,
    snapshot: str | None = None,
) -> dict[str, Any]:
    from datetime import date

    from caliper.data import latest_snapshot, loaded_in
    from caliper.experiments.design import DesignError, DesignOptions
    from caliper.experiments.store import design_summary, preview_design

    try:
        opt = DesignOptions(
            channel=channel,
            start_date=date.fromisoformat(start_date),
            end_date=date.fromisoformat(end_date),
            treatment_type=treatment,  # type: ignore[arg-type]
            scale=scale,
            max_share=max_share,
            post_period_days=post_period_days,
            excluded_geos=tuple(sorted(set(exclude_geos or ()))),
        )
    except ValueError as exc:
        return Envelope.failure("E_DESIGN_OPTION", f"Invalid option: {exc}.").model_dump(
            mode="json"
        )
    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        sid = snapshot if snapshot and loaded_in(s, snapshot, workspace) else None
        if snapshot and sid is None:
            return Envelope.failure(
                "E_SNAPSHOT_NOT_FOUND", f"No data snapshot {snapshot} in {workspace}."
            ).model_dump(mode="json")
        sid = sid or latest_snapshot(s, workspace)
        if sid is None:
            return Envelope.failure("E_NO_DATA", f"No data loaded in {workspace}.").model_dump(
                mode="json"
            )
        try:
            td, _ = preview_design(s, workspace, sid, opt)
        except DesignError as exc:
            return Envelope.failure(exc.code, exc.message, hint=exc.hint).model_dump(mode="json")
        finally:
            s.rollback()
    warnings = [Problem(code=f"W_DESIGN_{f.code.upper()}", message=f.message) for f in td.flags]
    cmd = (
        f"caliper design -w {workspace} --channel {channel} --start {start_date} "
        f"--end {end_date} --treatment {treatment}"
    )
    return Envelope.success(
        {"recorded": False, **design_summary(td)},
        warnings=warnings,
        next_steps=[f"To record the design run a launch proposal cites: {cmd}"],
    ).model_dump(mode="json")


@server.tool(
    description="Where geo tests stand. Without `experiment_id`: every test in the workspace "
    "with its status (designed, launched, ended, read_out, calibrated, stopped). With it: "
    "the design and change list, the setup audit before launch, daily monitoring (spend or "
    "impressions leaking into holdout regions, campaigns without the exclusions, mid-test "
    "edits, delivery drops), the alerts and fix proposals they raised, the reversal list, "
    "and the readout with its interval."
)
def test_status(workspace: str = "default", experiment_id: str | None = None) -> dict[str, Any]:
    from caliper.experiments.design import DesignError
    from caliper.experiments.store import experiment_status, list_experiments

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        try:
            data = (
                list_experiments(s, workspace)
                if experiment_id is None
                else experiment_status(s, workspace, experiment_id)
            )
        except DesignError as exc:
            return Envelope.failure(exc.code, exc.message, hint=exc.hint).model_dump(mode="json")
    return Envelope.success(data).model_dump(mode="json")


@server.tool(
    description="The trust report on a fit (default: the latest fit's newest report): per "
    "channel ROI claim an A-D grade (A held up best) with a one-sentence reason, every check "
    "behind it (robustness across a small spec ensemble, recoverability on simulated brands "
    "like this one, rolling backtests against a seasonal baseline, the influence of single "
    "weeks and the largest region, agreement with geo tests), and the decision-ready flag, "
    "which is separate. Read-only: it returns a stored report and never refits; "
    "`caliper trust run <fit>` makes one. `full=false` returns only the grades."
)
def trust_report(
    workspace: str = "default", run_id: str | None = None, full: bool = True
) -> dict[str, Any]:
    from caliper.trust.service import TrustError, get_report, summary

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        rid = run_id
        if rid is None:
            fit = queries.latest_fit(s, workspace)
            if fit is None:
                return Envelope.failure(
                    "E_NO_FIT", "No model has been fitted yet.", hint="Fit one first: caliper fit"
                ).model_dump(mode="json")
            rid = fit.id
        try:
            rep = get_report(s, workspace, rid)
        except TrustError as exc:
            return Envelope.failure(exc.code, str(exc), hint=exc.hint).model_dump(mode="json")
        finally:
            s.rollback()
    return Envelope.success(rep if full else summary(rep)).model_dump(mode="json")


@server.tool(
    description="Diagnose the workspace's current measurement setup and return a structured "
    "optimization plan explicitly split into `agent_executable` actions (what you can run "
    "inside Caliper: enabling `geo_trend`, running multiverse/spike-in checks, sizing geo "
    "tests, drafting proposals) and `human_or_external_required` actions (what requires a "
    "marketer or data team outside Caliper: running a geo holdout in ad platforms, pulling "
    "missing ad accounts or promotion/demand controls, fixing tracking breaks, approving "
    "proposals). Includes architectural notes on what observational MMM can and cannot identify."
)
def diagnose_model(workspace: str = "default") -> dict[str, Any]:
    from caliper.mcp.advisor import build_diagnosis
    from caliper.trust.service import TrustError, get_report

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        answers = [a.model_dump(mode="json") for a in queries.channel_roi(s, workspace)]
        fit = queries.latest_fit(s, workspace)
        pending = len(decisions.list_proposals(s, workspace, status="pending"))
        fit_meta: dict[str, Any] | None = None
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
    data = build_diagnosis(
        data_health=dh,
        answers=answers,
        fit_meta=fit_meta,
        pending_proposals=pending,
    )
    return Envelope.success(data).model_dump(mode="json")


@server.tool(
    description="Run a causal specification multiverse (baseline, geo_trend, long_carryover, "
    "smoother_baseline, optional sceptical_prior) on the workspace's latest loaded snapshot "
    "and stack via PSIS-LOO. Returns stacked ROI intervals, within-model vs between-model "
    "structural sensitivity per channel, and bias-aware geo-experiment priorities ranked by "
    "spend-weighted structural disagreement. Read-only (records nothing)."
)
def run_multiverse(
    workspace: str = "default",
    chains: int = 4,
    warmup: int = 500,
    draws: int = 500,
    seed: int = 0,
    include_sceptical: bool = True,
) -> dict[str, Any]:
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.contracts.spec import SamplerSettings
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform
    from caliper.multiverse import (
        default_multiverse_specs,
        rank_experiments_by_disagreement,
    )
    from caliper.multiverse import (
        run_multiverse as _run_mv,
    )

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure(
                "E_NO_DATA",
                "No data snapshot is loaded in this workspace.",
                hint="Load data first with `caliper data load`.",
            ).model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
        fit = queries.latest_fit(s, workspace)
        if fit is not None and (fit.manifest or {}).get("spec"):
            base_spec = ModelSpec.model_validate(fit.manifest["spec"])
        else:
            base_spec = ModelSpec(
                kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
                kpi_is_revenue=ds.revenue_per_kpi is None,
                time_grain="week",
                geo_level="region",
                channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
                controls=list(ds.control_names),
                seasonality="knots",
                geo_scale="kpi",
            )
    wk, _ = conform(base_spec, ds)
    knots = base_spec.knots or max(2, len(wk.dates) // 4)
    base_spec = base_spec.model_copy(
        update={
            "knots": knots,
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
    specs = default_multiverse_specs(
        base_spec, n_weeks=len(wk.dates), include_sceptical=include_sceptical
    )
    mv = _run_mv(base_spec, wk, specs=specs, seed=seed)
    ranked = rank_experiments_by_disagreement(mv)
    return Envelope.success(
        {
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
    ).model_dump(mode="json")


@server.tool(
    description="Run a semi-synthetic spike-in validation directly on the workspace's loaded "
    "data snapshot: injects a flighted synthetic probe channel calibrated to exact known "
    "`true_roi` onto the brand's actual KPI panel, refits, and returns recovery accuracy "
    "(covered_90, winkler_90, crps, abs_log_err, existing-channel spillover). Read-only."
)
def run_spikein(
    workspace: str = "default",
    true_roi: float = 2.0,
    spend_share: float = 0.08,
    geo_trend: bool = True,
    chains: int = 4,
    warmup: int = 500,
    draws: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.contracts.spec import SamplerSettings
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform
    from caliper.spikein import run_spikein as _run_sp

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure(
                "E_NO_DATA",
                "No data snapshot is loaded in this workspace.",
                hint="Load data first with `caliper data load`.",
            ).model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
        geo_trend=geo_trend,
    )
    wk, _ = conform(base_spec, ds)
    spec = base_spec.model_copy(
        update={
            "knots": max(2, len(wk.dates) // 4),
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
    res = _run_sp(spec, wk, true_roi=true_roi, spend_share=spend_share, seed=seed)
    return Envelope.success(res.to_dict()).model_dump(mode="json")


@server.tool(
    description="Detect unexplained national and per-geo KPI residual anomalies on the "
    "workspace's loaded data snapshot (D718). Removes geo levels, per-geo linear trends, "
    "smooth national seasonality, media spend, and controls, then returns pure "
    "(scope, date, geo, observed, expected, residual, pct_surprise, z_score, direction) "
    "records so your agent can cross-reference them against company launches, promos, "
    "tracking changes, or creative shifts. Read-only and instant."
)
def detect_anomalies(
    workspace: str = "default",
    z_threshold: float = 3.0,
    top_n: int = 25,
) -> dict[str, Any]:
    from caliper.anomalies import detect_anomalies as _detect
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure(
                "E_NO_DATA",
                "No data snapshot is loaded in this workspace.",
                hint="Load data first with `caliper data load`.",
            ).model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
    )
    wk, _ = conform(base_spec, ds)
    return Envelope.success(_detect(wk, z_threshold=z_threshold, top_n=top_n)).model_dump(
        mode="json"
    )


@server.tool(
    description="Run one safe autonomous model-improvement cycle on the workspace's loaded data. "
    "Evaluates candidate specs strictly on out-of-sample PSIS-LOO ELPD plus planted-truth "
    "spike-in recovery (never ROI), promotes a candidate only when verified, and returns "
    "prioritized `data_requests` (specific questions for the user about anomalies, geo tests, "
    "and data hygiene)."
)
def improve_model(
    workspace: str = "default",
    chains: int = 2,
    warmup: int = 250,
    draws: int = 250,
    seed: int = 42,
    verify_spikein: bool = True,
) -> dict[str, Any]:
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.contracts.spec import SamplerSettings
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform
    from caliper.iterate import iterate_model

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure(
                "E_NO_DATA",
                "No data snapshot is loaded in this workspace.",
                hint="Load data first with `caliper data load`.",
            ).model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(
            chains=chains,
            warmup=warmup,
            draws=draws,
            seed=seed,
            target_accept=0.9,
            init_radius=0.5,
        ),
    )
    wk, _ = conform(base_spec, ds)
    res = iterate_model(
        base_spec,
        wk,
        validation_warnings=list((dh or {}).get("warnings") or []),
        verify_spikein=verify_spikein,
    )
    return Envelope.success(res.to_dict()).model_dump(mode="json")


@server.tool(
    description="Proactively screen control columns in the workspace's loaded dataset without "
    "requiring an anomaly. Flags post-treatment mediator leakage, spend collinearity, and "
    "time-blocked out-of-sample KPI RMSE gain, returning `accept` or `reject_*` per control."
)
def screen_controls(
    workspace: str = "default",
    min_oos_gain_pct: float = 0.005,
    mediator_corr_threshold: float = 0.65,
) -> dict[str, Any]:
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.controls_screen import screen_controls as _screen
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure("E_NO_DATA", "No data snapshot loaded.").model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
    )
    wk, _ = conform(base_spec, ds)
    res = _screen(
        wk,
        min_oos_gain_pct=min_oos_gain_pct,
        mediator_corr_threshold=mediator_corr_threshold,
    )
    return Envelope.success(res.to_dict()).model_dump(mode="json")


@server.tool(
    description="Estimate smooth time-varying channel ROI with 90% intervals and diagnose "
    "whether efficiency drops are consistent with saturation vs. creative fatigue or drift."
)
def time_varying_roi(
    workspace: str = "default",
    n_knots: int = 5,
) -> dict[str, Any]:
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform
    from caliper.time_varying import estimate_time_varying_roi

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure("E_NO_DATA", "No data snapshot loaded.").model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
    )
    wk, _ = conform(base_spec, ds)
    return Envelope.success(estimate_time_varying_roi(wk, n_knots=n_knots).to_dict()).model_dump(
        mode="json"
    )


@server.tool(
    description="Compute multi-quarter net expected dollar Value of Information (VOI) for "
    "geo-testing each channel, comparing expected multi-quarter budget profit gain against "
    "the holdout cost and returning `run_test` or `skip_test` per channel."
)
def voi_roadmap(
    workspace: str = "default",
    horizon_quarters: int = 4,
    test_weeks: int = 4,
    holdout_share: float = 0.20,
    chains: int = 2,
    warmup: int = 250,
    draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.contracts.spec import SamplerSettings
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform
    from caliper.engines.response import StackedResponseSurface
    from caliper.multiverse import run_multiverse
    from caliper.voi_multi import compute_multi_quarter_voi

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure("E_NO_DATA", "No data snapshot loaded.").model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(
            chains=chains,
            warmup=warmup,
            draws=draws,
            seed=seed,
            target_accept=0.9,
            init_radius=0.5,
        ),
    )
    wk, _ = conform(base_spec, ds)
    mv = run_multiverse(base_spec, wk)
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
    return Envelope.success(res.to_dict()).model_dump(mode="json")


@server.tool(
    description="Run a Brand Blind-Spot Map on the workspace's loaded dataset: sweeps planted-truth "
    "spike-in probes across multiple spend shares (e.g. 2%, 5%, 10%, 20%) to find the exact "
    "minimum channel size MMM can reliably detect on this dataset vs. channels that need geo tests."
)
def blindspot_map(
    workspace: str = "default",
    spend_shares: list[float] | None = None,
    true_roi: float = 2.0,
    chains: int = 2,
    warmup: int = 250,
    draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    from caliper.blindspot import run_blindspot_map
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.contracts.spec import SamplerSettings
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure("E_NO_DATA", "No data snapshot loaded.").model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(
            chains=chains,
            warmup=warmup,
            draws=draws,
            seed=seed,
            target_accept=0.9,
            init_radius=0.5,
        ),
    )
    wk, _ = conform(base_spec, ds)
    shares = tuple(spend_shares) if spend_shares else (0.02, 0.05, 0.10, 0.20)
    res = run_blindspot_map(base_spec, wk, spend_shares=shares, true_roi=true_roi, seed=seed)
    return Envelope.success(res.to_dict()).model_dump(mode="json")


@server.tool(
    description="Simulate a Q1 (geo-test locked) -> Q2 (conditional on Low / Expected / High "
    "geo-test lift) contingency budget playbook across the workspace's stacked posterior."
)
def contingency_playbook(
    workspace: str = "default",
    test_channel: str | None = None,
    total_mult: float = 1.0,
    chains: int = 2,
    warmup: int = 250,
    draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    from caliper.contracts import ChannelSpec, ModelSpec
    from caliper.contracts.spec import SamplerSettings
    from caliper.datasets import load_snapshot
    from caliper.engines.checks import conform
    from caliper.engines.response import StackedResponseSurface
    from caliper.multiverse import run_multiverse
    from caliper.playbook import build_contingency_playbook

    with _session() as s:
        if (denied := _gate(s, workspace)) is not None:
            return denied
        dh = queries.data_health(s, workspace)
        snap_id = (dh or {}).get("snapshot_id")
        if not snap_id:
            return Envelope.failure("E_NO_DATA", "No data snapshot loaded.").model_dump(mode="json")
        ds = load_snapshot(s, snap_id)
    base_spec = ModelSpec(
        kpi="revenue" if ds.revenue_per_kpi is None else "conversions",
        kpi_is_revenue=ds.revenue_per_kpi is None,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        geo_scale="kpi",
        sampler=SamplerSettings(
            chains=chains,
            warmup=warmup,
            draws=draws,
            seed=seed,
            target_accept=0.9,
            init_radius=0.5,
        ),
    )
    wk, _ = conform(base_spec, ds)
    mv = run_multiverse(base_spec, wk)
    surf = StackedResponseSurface.from_multiverse(
        mv, wk, horizon_weeks=13, n_mixture_draws=800, seed=seed
    )
    res = build_contingency_playbook(
        surf,
        mv.stacked_roi_draws,
        test_channel=test_channel,
        total_mult=total_mult,
    )
    return Envelope.success(res.to_dict()).model_dump(mode="json")


def main() -> None:  # pragma: no cover
    server.run("stdio")

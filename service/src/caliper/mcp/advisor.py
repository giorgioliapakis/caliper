"""Architectural self-awareness and model optimization advisor for Caliper MCP (D712).

Inspects a workspace's loaded data health, latest model fit, convergence, and channel
answers, then returns structured optimization recommendations explicitly separated into:
- `agent_executable`: model/spec/diagnostic actions the agent can take inside Caliper.
- `human_or_external_required`: upstream data, tracking, or experiment actions that
  require a human or external system outside Caliper.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ARCHITECTURE_SUMMARY = {
    "engine": (
        "Geo-hierarchical Bayesian MMM (Meridian-style adstock + Hill saturation in Rust via "
        "nuts-rs), plus optional shrunk per-region linear trends (`geo_trend`), PSIS-LOO "
        "multiverse stacking (`caliper.multiverse`), semi-synthetic spike-in validation "
        "(`caliper.spikein`), and unified geo-experiment design/readout (`engine/geo`: "
        "meridian-geox TBR, Meta GeoLift/ASCM, trimmed_match, placebo ratio)."
    ),
    "identifiable_from_observational_data": [
        "Channels with strong geo-level spend variation and low correlation with demand.",
        "Relative baseline seasonality and differential regional growth (when `geo_trend=True`).",
        "Within-model sampling uncertainty vs between-model structural sensitivity (via multiverse).",
    ],
    "not_identifiable_from_observational_data_alone": [
        "Capture channels whose spend follows demand (e.g., branded search) without a demand proxy or geo test.",
        "Missing ad accounts or unrecorded promotion calendars.",
        "Long-run delayed effects past `max_lag` or creative wear-out drift without experiments/time-varying specs.",
        "Exact marginal ROI saturation slope without spend-level variation or a lift test.",
    ],
}


@dataclass(frozen=True)
class OptimizationAction:
    id: str
    owner: Literal["agent_executable", "human_or_external_required"]
    priority: Literal["high", "medium", "low"]
    category: Literal[
        "model_spec", "diagnostics", "data_source", "data_quality", "experiment", "governance"
    ]
    title: str
    why: str
    how: str
    channel: str | None = None


def build_diagnosis(
    *,
    data_health: dict[str, Any] | None,
    answers: list[dict[str, Any]],
    fit_meta: dict[str, Any] | None,
    pending_proposals: int = 0,
) -> dict[str, Any]:
    """Build a deterministic diagnosis & optimization plan from workspace state."""
    agent_actions: list[OptimizationAction] = []
    human_actions: list[OptimizationAction] = []

    warnings = list((data_health or {}).get("warnings") or [])
    warn_codes = {w.get("code") for w in warnings if isinstance(w, dict)}

    # 1. No data loaded yet.
    if not data_health or not data_health.get("snapshot_id"):
        human_actions.append(
            OptimizationAction(
                id="data:prepare_initial_dataset",
                owner="human_or_external_required",
                priority="high",
                category="data_source",
                title="Prepare and load initial geo-level dataset",
                why="No data snapshot is loaded in this workspace yet.",
                how=(
                    "Export daily geo-level media spend, KPI, geos, and channels (plus optional "
                    "controls_daily and past experiments) into a data-contract folder, validate "
                    "with `caliper data validate`, and load with `caliper data load`."
                ),
            )
        )
        return _pack(agent_actions, human_actions, fit_meta, warnings)

    # 2. Data-quality & missing-source diagnostics.
    if "W_DATA_REGIONAL_TREND" in warn_codes:
        geo_trend_on = bool((fit_meta or {}).get("geo_trend"))
        if not geo_trend_on:
            agent_actions.append(
                OptimizationAction(
                    id="spec:enable_geo_trend",
                    owner="agent_executable",
                    priority="high",
                    category="model_spec",
                    title="Enable shrunk per-region linear trends (`geo_trend=True`)",
                    why=(
                        "Data health flagged differential regional growth (`W_DATA_REGIONAL_TREND`), "
                        "which inflates media credit ~1.8x when regions share one national trend."
                    ),
                    how="Set `geo_trend: true` in ModelSpec and refit (or run the causal multiverse).",
                )
            )
        human_actions.append(
            OptimizationAction(
                id="data:check_regional_confounders",
                owner="human_or_external_required",
                priority="medium",
                category="data_source",
                title="Check for regional market launches, store openings, or competitor entries",
                why="Regions are trending apart; adding an explicit regional control improves attribution.",
                how="Add regional distribution, store-count, or competitor indicators to `controls_daily`.",
            )
        )

    if "W_DATA_KPI_LEVEL_SHIFT" in warn_codes:
        human_actions.append(
            OptimizationAction(
                id="data:verify_tracking_break",
                owner="human_or_external_required",
                priority="high",
                category="data_quality",
                title="Verify KPI tracking/attribution migration and add a step control",
                why=(
                    "A sudden KPI level shift (`W_DATA_KPI_LEVEL_SHIFT`) can bias channel ROI "
                    "unless modeled as a step change or fixed at the source."
                ),
                how="Confirm whether analytics/POS tracking changed on the flagged date; if real, add a 0/1 step column to `controls_daily`.",
            )
        )

    if "W_DATA_SPEND_UNIT" in warn_codes:
        human_actions.append(
            OptimizationAction(
                id="data:fix_spend_units",
                owner="human_or_external_required",
                priority="high",
                category="data_quality",
                title="Fix spend-unit scaling errors (cents vs currency / thousands)",
                why="Spend-unit jumps corrupt both ROI scale and saturation curves.",
                how="Audit the flagged channel export in the warehouse and reload a clean snapshot.",
            )
        )

    # Check per-channel geo coverage & missing KPI share.
    obs_share = (data_health or {}).get("kpi_observed_share")
    if isinstance(obs_share, (int, float)) and obs_share < 0.95:
        human_actions.append(
            OptimizationAction(
                id="data:fill_missing_kpi_days",
                owner="human_or_external_required",
                priority="medium",
                category="data_quality",
                title=f"Backfill missing KPI observations (currently {obs_share:.1%} observed)",
                why="Caliper treats missing KPI days as unobserved rather than zero, which widens uncertainty.",
                how="Backfill missing geo-days from the warehouse and reload the snapshot.",
            )
        )

    for ch_info in (data_health or {}).get("channels") or []:
        if not isinstance(ch_info, dict):
            continue
        ch_name = ch_info.get("name") or ch_info.get("channel")
        cov = ch_info.get("geo_coverage")
        if ch_name and isinstance(cov, (int, float)) and cov < 0.90:
            human_actions.append(
                OptimizationAction(
                    id=f"data:geo_coverage:{ch_name}",
                    owner="human_or_external_required",
                    priority="medium",
                    category="data_source",
                    title=f"Improve geo-level spend attribution for {ch_name} ({cov:.0%} mapped)",
                    why="Unmapped/national spend cannot use cross-region variation to separate media from baseline.",
                    how=f"Pull geo-level delivery or regional impressions for {ch_name} from the ad platform.",
                )
            )

    # 3. Fit-level diagnostics.
    if not fit_meta:
        agent_actions.append(
            OptimizationAction(
                id="fit:run_initial_model",
                owner="agent_executable",
                priority="high",
                category="diagnostics",
                title="Run initial MMM fit and causal multiverse",
                why="Data is loaded, but no model fit exists in this workspace yet.",
                how="Run `caliper fit` (or `caliper report`) to obtain posterior ROI estimates and diagnostics.",
            )
        )
        return _pack(agent_actions, human_actions, fit_meta, warnings)

    if fit_meta.get("converged") is False:
        agent_actions.append(
            OptimizationAction(
                id="fit:resolve_convergence",
                owner="agent_executable",
                priority="high",
                category="diagnostics",
                title="Refit to resolve MCMC convergence failure",
                why="The latest fit failed strict R-hat/ESS convergence; budget moves should be withheld until resolved.",
                how="Refit with a fresh seed, higher `target_accept` (0.95), or inspect outlier controls.",
            )
        )

    # Always recommend multiverse & spike-in if no trust/structural sensitivity has been run.
    if not fit_meta.get("has_trust_report"):
        agent_actions.append(
            OptimizationAction(
                id="diag:run_multiverse_and_spikein",
                owner="agent_executable",
                priority="medium",
                category="diagnostics",
                title="Run causal multiverse stacking and semi-synthetic spike-in check",
                why=(
                    "Single-model posteriors understate structural uncertainty. Fitting the "
                    "multiverse decomposes sampling vs structural sensitivity, and a spike-in "
                    "test verifies recoverability directly on this brand's real residual structure."
                ),
                how="Run `caliper.multiverse.run_multiverse` and `caliper.spikein.run_spikein` (or `caliper trust run`).",
            )
        )

    # 4. Channel-level decision readiness, confounding, and experiment recommendations.
    non_ready: list[dict[str, Any]] = []
    ready: list[dict[str, Any]] = []
    for ans in answers:
        if ans.get("decision_ready"):
            ready.append(ans)
        else:
            non_ready.append(ans)

        ch_name = ans.get("channel")
        grade = ans.get("trust_grade")
        if ch_name and grade in ("C", "D"):
            human_actions.append(
                OptimizationAction(
                    id=f"experiment:geo_test:{ch_name}",
                    owner="human_or_external_required",
                    priority="high",
                    category="experiment",
                    title=f"Run a geo-holdout or heavy-up test on {ch_name} (trust grade {grade})",
                    why=(
                        f"{ch_name} has low observational trust (grade {grade}). More historical "
                        "weeks rarely resolve demand confounding or collinearity; a geo test "
                        "cuts calibrated interval width by ~60%."
                    ),
                    how=(
                        f"Ask the agent to size the holdout with `design_test(channel={ch_name!r})`, "
                        "then execute the regional geo exclusions in the ad platform and import the readout."
                    ),
                    channel=ch_name,
                )
            )
            agent_actions.append(
                OptimizationAction(
                    id=f"agent:design_test:{ch_name}",
                    owner="agent_executable",
                    priority="high",
                    category="experiment",
                    title=f"Size a geo-experiment design for {ch_name}",
                    why="Prepare power, MDE, geo split, and revenue-at-risk before asking the team to launch.",
                    how=f"Call MCP tool `design_test(workspace=..., channel={ch_name!r})`.",
                    channel=ch_name,
                )
            )

    if non_ready and not any(a.category == "experiment" for a in human_actions):
        top_ch = non_ready[0].get("channel")
        if top_ch:
            agent_actions.append(
                OptimizationAction(
                    id=f"agent:design_test:{top_ch}",
                    owner="agent_executable",
                    priority="medium",
                    category="experiment",
                    title=f"Design a geo test for non-decision-ready channel {top_ch}",
                    why=f"{len(non_ready)} of {len(answers)} channels span break-even and cannot support confident budget shifts yet.",
                    how=f"Call MCP tool `design_test(channel={top_ch!r})` to size a holdout or heavy-up.",
                    channel=top_ch,
                )
            )
            human_actions.append(
                OptimizationAction(
                    id=f"experiment:geo_test:{top_ch}",
                    owner="human_or_external_required",
                    priority="high",
                    category="experiment",
                    title=f"Execute a geo experiment on {top_ch} to narrow its ROI range",
                    why="Observational spend and sales alone leave this channel's range spanning break-even.",
                    how="Approve the agent's geo-test design, apply geo exclusions in the ad platform, and log the readout in `experiments`.",
                    channel=top_ch,
                )
            )

    # Check if controls are completely absent.
    if not (fit_meta or {}).get("controls"):
        human_actions.append(
            OptimizationAction(
                id="data:add_controls",
                owner="human_or_external_required",
                priority="medium",
                category="data_source",
                title="Add exogenous controls (promotions, pricing, organic demand proxy)",
                why="Fitting without controls forces promotions and organic demand spikes into media attribution.",
                how="Add `controls_daily` with promo flags, price indices, or organic search volume (avoiding post-treatment mediators).",
            )
        )

    if pending_proposals > 0:
        human_actions.append(
            OptimizationAction(
                id="governance:review_proposals",
                owner="human_or_external_required",
                priority="medium",
                category="governance",
                title=f"Review {pending_proposals} pending proposal(s) on the Approvals page",
                why="Agents can only propose changes; a human must approve or reject them.",
                how="Open the Caliper web app `/approvals` page to review cap checks and approve/reject.",
            )
        )
    elif ready and fit_meta.get("converged"):
        agent_actions.append(
            OptimizationAction(
                id="agent:draft_budget_proposal",
                owner="agent_executable",
                priority="medium",
                category="governance",
                title="Evaluate budget scenarios and draft a capped proposal for decision-ready channels",
                why=f"{len(ready)} channel(s) have converged, decision-ready intervals.",
                how="Use `recommend_test(gate=0.8)` and `propose(dry_run=True)` to validate a capped reallocation.",
            )
        )

    return _pack(agent_actions, human_actions, fit_meta, warnings)


def _pack(
    agent_actions: list[OptimizationAction],
    human_actions: list[OptimizationAction],
    fit_meta: dict[str, Any] | None,
    warnings: list[Any],
) -> dict[str, Any]:
    return {
        "architecture": ARCHITECTURE_SUMMARY,
        "fit_summary": fit_meta,
        "data_warnings_count": len(warnings),
        "agent_executable": [asdict(a) for a in agent_actions],
        "human_or_external_required": [asdict(a) for a in human_actions],
    }

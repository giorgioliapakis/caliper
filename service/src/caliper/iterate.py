"""Safe autonomous model-improvement loop (`caliper iterate` / MCP `improve_model`).

Evaluates candidate model specifications strictly against out-of-sample predictive
accuracy (PSIS-LOO ELPD) and planted-truth recoverability (`spikein`) -- NEVER
against ROI -- so an AI agent can auto-tune model structure without p-hacking.

Also inspects residual anomalies (`anomalies`), structural model risk (`multiverse`),
and data validation warnings to generate specific, prioritized `data_requests`
that the agent should ask the user to supply next.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from caliper.anomalies import detect_anomalies
from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset
from caliper.multiverse import default_multiverse_specs, run_multiverse
from caliper.spikein import run_spikein


@dataclass(frozen=True)
class CandidateEvaluation:
    name: str
    elpd_loo: float
    stacking_weight: float
    converged: bool
    changes: dict[str, Any]


@dataclass(frozen=True)
class DataRequest:
    id: str
    priority: Literal["high", "medium", "low"]
    category: Literal["control_column", "geo_experiment", "data_quality"]
    prompt_for_user: str
    why: str
    expected_impact: str


@dataclass(frozen=True)
class IterationResult:
    promoted: bool
    winning_candidate: str
    reason: str
    baseline_elpd: float
    winning_elpd: float
    elpd_gain: float
    winning_spec: dict[str, Any]
    candidates: list[CandidateEvaluation]
    spikein_passed: bool | None
    spikein_summary: dict[str, Any] | None
    data_requests: list[DataRequest]

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "winning_candidate": self.winning_candidate,
            "reason": self.reason,
            "baseline_elpd": round(self.baseline_elpd, 3),
            "winning_elpd": round(self.winning_elpd, 3),
            "elpd_gain": round(self.elpd_gain, 3),
            "winning_spec": self.winning_spec,
            "candidates": [asdict(c) for c in self.candidates],
            "spikein_passed": self.spikein_passed,
            "spikein_summary": self.spikein_summary,
            "data_requests": [asdict(r) for r in self.data_requests],
        }


def _spec_diff(base: ModelSpec, cand: ModelSpec) -> dict[str, Any]:
    b = base.model_dump(mode="json")
    c = cand.model_dump(mode="json")
    diff: dict[str, Any] = {}
    for k in ("geo_trend", "knots", "seasonality", "controls"):
        if b.get(k) != c.get(k):
            diff[k] = {"from": b.get(k), "to": c.get(k)}
    b_lags = [ch.get("max_lag") for ch in b.get("channels", [])]
    c_lags = [ch.get("max_lag") for ch in c.get("channels", [])]
    if b_lags != c_lags:
        diff["max_lag"] = {"from": b_lags[0] if b_lags else None, "to": c_lags[0] if c_lags else None}
    return diff


def iterate_model(
    base_spec: ModelSpec,
    data: MMMDataset,
    *,
    validation_warnings: list[dict[str, Any]] | None = None,
    verify_spikein: bool = True,
    min_elpd_gain: float = 2.0,
    anomaly_z: float = 3.0,
) -> IterationResult:
    """Run one safe autonomous improvement cycle on `(base_spec, data)`.

    1. Fits the candidate model multiverse (baseline, geo_trend, long_carryover,
       smoother_baseline) and ranks strictly by PSIS-LOO ELPD + convergence.
    2. Promotes a non-baseline candidate ONLY when:
       - It converged cleanly,
       - Its PSIS-LOO ELPD exceeds baseline by at least `min_elpd_gain`, and
       - When `verify_spikein=True`, it passes a planted-truth `spikein` check
         (`covered_90=True` or relative error <= 35%).
    3. Synthesizes prioritized `data_requests` from residual anomalies,
       multiverse structural risk, and validation warnings for the agent to ask
       the user.
    """
    specs = default_multiverse_specs(base_spec, n_weeks=len(data.dates))
    mv = run_multiverse(base_spec, data, specs=specs)

    candidates: list[CandidateEvaluation] = []
    for name, spec in specs.items():
        converged = bool(mv.converged.get(name, False))
        elpd = float(mv.elpd.get(name, float("-inf")))
        w = float(mv.weights.get(name, 0.0))
        candidates.append(
            CandidateEvaluation(
                name=name,
                elpd_loo=round(elpd, 3),
                stacking_weight=round(w, 4),
                converged=converged,
                changes=_spec_diff(base_spec, spec),
            )
        )

    baseline_elpd = float(mv.elpd.get("baseline", float("-inf")))
    converged_cands = [c for c in candidates if c.converged]
    best = (
        max(converged_cands, key=lambda c: c.elpd_loo)
        if converged_cands
        else candidates[0]
    )
    elpd_gain = best.elpd_loo - baseline_elpd

    promoted = False
    winning_name = "baseline"
    winning_spec = base_spec
    reason = "Baseline spec remained best or within noise threshold."
    spikein_passed: bool | None = None
    spikein_summary: dict[str, Any] | None = None

    if best.name != "baseline" and best.converged and elpd_gain >= min_elpd_gain:
        cand_spec = specs[best.name]
        if verify_spikein:
            sp = run_spikein(cand_spec, data, true_roi=2.0)
            rel_err = abs(sp.estimated_median - sp.true_roi) / max(sp.true_roi, 1e-9)
            spikein_passed = bool(sp.covered_90 or rel_err <= 0.35)
            spikein_summary = {
                "true_roi": sp.true_roi,
                "estimated_roi": round(sp.estimated_median, 3),
                "ci_low": round(sp.lo_90, 3),
                "ci_high": round(sp.hi_90, 3),
                "covered_90": sp.covered_90,
                "rel_error": round(rel_err, 4),
            }
            if spikein_passed:
                promoted = True
                winning_name = best.name
                winning_spec = cand_spec
                reason = (
                    f"Promoted '{best.name}': improved out-of-sample PSIS-LOO ELPD by "
                    f"+{elpd_gain:.1f} and passed spike-in truth check "
                    f"(estimated ${sp.estimated_median:.2f} vs planted ${sp.true_roi:.2f})."
                )
            else:
                reason = (
                    f"Rejected '{best.name}': improved PSIS-LOO ELPD (+{elpd_gain:.1f}) "
                    f"but failed spike-in truth check (estimated ${sp.estimated_median:.2f} vs "
                    f"planted ${sp.true_roi:.2f}, rel_err={rel_err:.1%}). Kept baseline."
                )
        else:
            promoted = True
            winning_name = best.name
            winning_spec = cand_spec
            reason = f"Promoted '{best.name}': improved out-of-sample PSIS-LOO ELPD by +{elpd_gain:.1f}."

    # Build prioritized data requests for the agent to ask the user.
    data_requests: list[DataRequest] = []

    # 1. From multiverse structural risk -> geo experiment requests.
    ranked = sorted(
        mv.channels,
        key=lambda c: c.priority_score,
        reverse=True,
    )
    for ch in ranked[:2]:
        if ch.structural_share >= 0.50:
            data_requests.append(
                DataRequest(
                    id=f"exp:{ch.channel}",
                    priority="high" if ch.structural_share >= 0.70 else "medium",
                    category="geo_experiment",
                    prompt_for_user=(
                        f"Do you have a past geo holdout for '{ch.channel}' to add to "
                        f"`experiments`, or should I design a 4-week geo test for it?"
                    ),
                    why=(
                        f"{round(ch.structural_share * 100)}% of '{ch.channel}' uncertainty "
                        f"comes from model assumptions ({ch.spec_spread_ratio:.2f}x swing across specs), "
                        f"not data noise."
                    ),
                    expected_impact=(
                        f"Anchors '{ch.channel}' ROI to causal truth and unlocks safe budget "
                        f"reallocation for this channel."
                    ),
                )
            )

    # 2. From residual anomalies -> event / control column requests.
    anom = detect_anomalies(data, z_threshold=anomaly_z, top_n=5)
    top_anoms = anom.get("anomalies") or []
    if top_anoms:
        a0 = top_anoms[0]
        dates = sorted({a["date"] for a in top_anoms[:3]})
        geos = sorted({a["geo"] for a in top_anoms if a["geo"] != "ALL"})[:4]
        geo_str = f" (especially {', '.join(geos)})" if geos else ""
        data_requests.append(
            DataRequest(
                id=f"ctrl:anomaly_{a0['date']}",
                priority="high" if abs(float(a0["z_score"])) >= 4.5 else "medium",
                category="control_column",
                prompt_for_user=(
                    f"What happened around {', '.join(dates)}{geo_str}? "
                    f"If there was a product launch, pricing change, promo, or tracking shift, "
                    f"give me a 0/1 indicator column for `controls_daily` and I will test if it "
                    f"reduces out-of-sample error."
                ),
                why=(
                    f"Unexplained {a0['direction']} KPI surprise of {a0['pct_surprise']:+.1%} "
                    f"(z={a0['z_score']:+.2f}) on {a0['date']} ({a0['scope']})."
                ),
                expected_impact="Removes unmodeled shocks so media channels are not miscredited.",
            )
        )

    # 3. From validation warnings -> data quality requests.
    for w in (validation_warnings or []):
        code = w.get("code", "")
        if code in ("W_DATA_UNKNOWN_GEO_SPEND", "W_DATA_CHANNEL_WENT_DARK", "W_DATA_KPI_GAP"):
            data_requests.append(
                DataRequest(
                    id=f"dq:{code.lower()}",
                    priority="medium",
                    category="data_quality",
                    prompt_for_user=f"Can you clarify or fix `{code}`: {w.get('message', '')}",
                    why=w.get("hint") or "Data hygiene warning flagged during validation.",
                    expected_impact="Tightens channel intervals and prevents silent attribution bias.",
                )
            )

    return IterationResult(
        promoted=promoted,
        winning_candidate=winning_name,
        reason=reason,
        baseline_elpd=baseline_elpd,
        winning_elpd=float(mv.elpd.get(winning_name, baseline_elpd)),
        elpd_gain=round(float(mv.elpd.get(winning_name, baseline_elpd)) - baseline_elpd, 3),
        winning_spec=winning_spec.model_dump(mode="json"),
        candidates=candidates,
        spikein_passed=spikein_passed,
        spikein_summary=spikein_summary,
        data_requests=data_requests,
    )

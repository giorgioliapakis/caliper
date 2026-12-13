"""Brand Blind-Spot Map (`caliper blindspot` / MCP `blindspot_map`).

Uses Caliper's fast Rust engine to run a grid of semi-synthetic planted-truth
`spikein` probes across multiple spend shares directly on top of a brand's real
KPI panel (preserving its actual baseline, seasonality, regional trends, and
organic/PLG noise).

Answers a concrete empirical question without black-box heuristics:
"On this specific dataset, how big does a channel need to be before MMM can
recover its true ROI reliably, and below what spend share is MMM blind (so a
geo experiment is required)?"
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset
from caliper.spikein import run_spikein


@dataclass(frozen=True)
class BlindSpotProbe:
    spend_share: float
    true_roi: float
    estimated_median: float
    lo_90: float
    hi_90: float
    width_ratio: float
    rel_error: float
    covered_90: bool
    winkler_90: float
    crps: float
    converged: bool
    detectable: bool


@dataclass(frozen=True)
class BlindSpotMapResult:
    true_roi: float
    max_rel_error: float
    max_width_ratio: float
    min_reliable_spend_share: float | None
    probes: list[BlindSpotProbe]
    channel_assessments: list[dict[str, Any]]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "true_roi": self.true_roi,
            "max_rel_error": self.max_rel_error,
            "max_width_ratio": self.max_width_ratio,
            "min_reliable_spend_share": self.min_reliable_spend_share,
            "probes": [asdict(p) for p in self.probes],
            "channel_assessments": self.channel_assessments,
            "summary": self.summary,
        }


def run_blindspot_map(
    spec: ModelSpec,
    data: MMMDataset,
    *,
    spend_shares: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20),
    true_roi: float = 2.0,
    max_rel_error: float = 0.30,
    max_width_ratio: float = 2.5,
    seed: int = 42,
) -> BlindSpotMapResult:
    """Sweep planted-truth probes across `spend_shares` on `data` to map MMM blind spots.

    A spend share is marked `detectable=True` when the probe's 90% interval covers
    `true_roi`, relative median error is within `max_rel_error`, and the 90%
    interval width ratio (`hi_90 / lo_90`) is at most `max_width_ratio`.
    """
    ordered_shares = sorted({float(s) for s in spend_shares if s > 0})
    probes: list[BlindSpotProbe] = []

    for idx, share in enumerate(ordered_shares):
        sp = run_spikein(
            spec,
            data,
            true_roi=true_roi,
            spend_share=share,
            seed=seed + idx,
        )
        rel_err = abs(sp.estimated_median - sp.true_roi) / max(sp.true_roi, 1e-9)
        detectable = bool(
            sp.covered_90
            and rel_err <= max_rel_error
            and sp.width_ratio <= max_width_ratio
        )
        probes.append(
            BlindSpotProbe(
                spend_share=round(share, 4),
                true_roi=round(sp.true_roi, 4),
                estimated_median=round(sp.estimated_median, 4),
                lo_90=round(sp.lo_90, 4),
                hi_90=round(sp.hi_90, 4),
                width_ratio=round(sp.width_ratio, 3),
                rel_error=round(rel_err, 4),
                covered_90=bool(sp.covered_90),
                winkler_90=round(sp.winkler_90, 4),
                crps=round(sp.crps, 4),
                converged=bool(sp.converged),
                detectable=detectable,
            )
        )

    detectable_shares = [p.spend_share for p in probes if p.detectable]
    min_reliable = min(detectable_shares) if detectable_shares else None

    # Compare each actual channel's spend share in `data` against the empirical threshold
    total_spend = float(data.spend.sum())
    channel_assessments: list[dict[str, Any]] = []
    for ci, ch in enumerate(data.channels):
        ch_share = float(data.spend[:, :, ci].sum()) / max(total_spend, 1e-12)
        if min_reliable is None:
            status = "below_detection_floor"
            note = "No tested spend share passed the reliability threshold on this panel; geo experiments required."
        elif ch_share >= min_reliable:
            status = "above_detection_floor"
            note = (
                f"Spend share ({ch_share:.1%}) is at or above the empirical {min_reliable:.0%} "
                "detection floor on this panel."
            )
        else:
            status = "below_detection_floor"
            note = (
                f"Spend share ({ch_share:.1%}) is below the empirical {min_reliable:.0%} "
                "detection floor; MMM alone is noisy here, so prefer a geo experiment."
            )
        channel_assessments.append(
            {
                "channel": ch,
                "spend_share": round(ch_share, 4),
                "status": status,
                "note": note,
            }
        )

    if min_reliable is not None:
        summary = (
            f"On this dataset, planted-truth probes (true ROI ${true_roi:.2f}) were reliably "
            f"recovered at >= {min_reliable:.0%} spend share (within +/-{max_rel_error:.0%} error "
            f"and <= {max_width_ratio:.1f}x interval width). Channels below {min_reliable:.0%} "
            "spend share sit in the MMM blind spot and need geo experiments."
        )
    else:
        summary = (
            f"None of the tested spend shares ({', '.join(f'{s:.0%}' for s in ordered_shares)}) "
            f"cleared the reliability threshold (+/-{max_rel_error:.0%} error, <= {max_width_ratio:.1f}x "
            "width) on this panel. Add stronger controls or anchor channels with geo experiments."
        )

    return BlindSpotMapResult(
        true_roi=true_roi,
        max_rel_error=max_rel_error,
        max_width_ratio=max_width_ratio,
        min_reliable_spend_share=min_reliable,
        probes=probes,
        channel_assessments=channel_assessments,
        summary=summary,
    )

"""Causal specification multiverse, PSIS-LOO stacking, and bias-aware experiment ranking (D712).

Instead of fitting one rigid model and applying a synthetic-fitted 25x widening table,
we fit a small grid of scientifically distinct structural specifications, stack them with
PSIS-LOO (`caliper.ensemble`), and decompose each channel's uncertainty into:
- within-model variance (sampling noise given a spec)
- between-model variance (structural sensitivity across causal assumptions)

Channels with high spend and high structural disagreement are ranked first for geo testing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from caliper.contracts.spec import LogNormalPrior, ModelSpec
from caliper.engines import FitOutput, MMMDataset
from caliper.ensemble import stack as ensemble_stack

_EPS = 1e-12


@dataclass(frozen=True)
class ChannelSensitivity:
    """Within-model vs between-model uncertainty decomposition in log-ROI space."""

    channel: str
    stacked_median: float
    stacked_lo: float
    stacked_hi: float
    stacked_width_ratio: float
    within_log_sd: float
    between_log_sd: float
    total_log_sd: float
    structural_share: float  # between_var / total_var in [0, 1]
    spec_medians: dict[str, float]
    spec_spread_ratio: float  # max(spec_medians) / min(spec_medians)
    driving_spec: str  # spec whose median differs most from the baseline spec
    spend_share: float
    priority_score: float  # spend_share * between_log_sd (bias-aware test priority)


@dataclass
class MultiverseResult:
    specs: dict[str, ModelSpec]
    fits: dict[str, FitOutput]
    weights: dict[str, float]
    elpd: dict[str, float]
    converged: dict[str, bool]
    channels: list[ChannelSensitivity]
    stacked_roi_draws: dict[str, np.ndarray] = field(default_factory=dict)

    def to_summary(self) -> dict[str, Any]:
        return {
            "weights": {k: round(float(v), 4) for k, v in self.weights.items()},
            "elpd": {k: round(float(v), 2) for k, v in self.elpd.items()},
            "converged": dict(self.converged),
            "channels": [
                {
                    "channel": c.channel,
                    "stacked_median": round(c.stacked_median, 4),
                    "stacked_lo": round(c.stacked_lo, 4),
                    "stacked_hi": round(c.stacked_hi, 4),
                    "stacked_width_ratio": round(c.stacked_width_ratio, 2),
                    "within_log_sd": round(c.within_log_sd, 4),
                    "between_log_sd": round(c.between_log_sd, 4),
                    "structural_share": round(c.structural_share, 3),
                    "spec_spread_ratio": round(c.spec_spread_ratio, 2),
                    "driving_spec": c.driving_spec,
                    "spend_share": round(c.spend_share, 4),
                    "priority_score": round(c.priority_score, 4),
                    "spec_medians": {k: round(v, 4) for k, v in c.spec_medians.items()},
                }
                for c in self.channels
            ],
        }


def default_multiverse_specs(
    base_spec: ModelSpec,
    *,
    n_weeks: int | None = None,
    include_sceptical: bool = True,
) -> dict[str, ModelSpec]:
    """Build a compact grid of scientifically distinct structural specifications.

    1. `baseline`: the input spec (default knots, max_lag=8, geo_trend=False).
    2. `geo_trend`: adds shrunk per-region linear trends (tests regional growth confounding).
    3. `long_carryover`: sets max_lag=16 (tests delayed awareness/upper-funnel truncation).
    4. `smoother_baseline`: halves knot density (tests baseline-vs-media tradeoff).
    5. `sceptical_prior`: shifts uncalibrated ROI priors down to LogNormal(-0.3, 0.9)
       (tests prior-driven vs data-identified channels).
    """
    specs: dict[str, ModelSpec] = {"baseline": base_spec}

    specs["geo_trend"] = base_spec.model_copy(update={"geo_trend": True})

    long_channels = [
        c.model_copy(update={"adstock": c.adstock.model_copy(update={"max_lag": 16})})
        for c in base_spec.channels
    ]
    specs["long_carryover"] = base_spec.model_copy(update={"channels": long_channels})

    if base_spec.seasonality == "knots":
        base_knots = base_spec.knots or (max(2, n_weeks // 4) if n_weeks else 12)
        smoother = max(2, base_knots // 2)
        if smoother != base_knots:
            specs["smoother_baseline"] = base_spec.model_copy(update={"knots": smoother})

    if include_sceptical:
        sceptical_channels = [
            c
            if c.calibration is not None
            else c.model_copy(update={"roi_prior": LogNormalPrior(mu=-0.3, sigma=0.9)})
            for c in base_spec.channels
        ]
        specs["sceptical_prior"] = base_spec.model_copy(update={"channels": sceptical_channels})

    return specs


def _channel_spend_shares(spec: ModelSpec, data: MMMDataset) -> dict[str, float]:
    ch_index = {name: i for i, name in enumerate(data.channels)}
    totals: dict[str, float] = {}
    for ch in spec.channels:
        idx = ch_index.get(ch.name)
        totals[ch.name] = float(np.nansum(data.spend[:, :, idx])) if idx is not None else 0.0
    grand = sum(totals.values())
    if grand <= 0:
        n = max(len(spec.channels), 1)
        return {ch.name: 1.0 / n for ch in spec.channels}
    return {k: v / grand for k, v in totals.items()}


def _weighted_mixture_draws(
    per_spec_draws: dict[str, np.ndarray],
    weights: dict[str, float],
    *,
    n_draws: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    names = [k for k, w in weights.items() if w > 0 and k in per_spec_draws]
    probs = np.array([weights[k] for k in names], dtype=float)
    probs /= probs.sum()
    counts = rng.multinomial(n_draws, probs)
    chunks = []
    for name, count in zip(names, counts, strict=True):
        if count <= 0:
            continue
        arr = per_spec_draws[name]
        idx = rng.integers(0, arr.size, size=count)
        chunks.append(arr[idx])
    return np.concatenate(chunks) if chunks else np.array([], dtype=float)


def run_multiverse(
    base_spec: ModelSpec,
    data: MMMDataset,
    *,
    specs: dict[str, ModelSpec] | None = None,
    precomputed_fits: dict[str, FitOutput] | None = None,
    seed: int = 0,
    engine: Any | None = None,
    alpha: float = 0.10,
) -> MultiverseResult:
    """Fit every spec in the multiverse with `log_lik=True`, stack via PSIS-LOO,
    and decompose within- vs between-model uncertainty per channel."""
    from caliper.engines.caliper_rust import CaliperRustEngine

    eng = engine if engine is not None else CaliperRustEngine()
    spec_map = (
        specs if specs is not None else default_multiverse_specs(base_spec, n_weeks=len(data.dates))
    )

    fits: dict[str, FitOutput] = {}
    converged: dict[str, bool] = {}
    pre = precomputed_fits or {}
    for idx, (name, sp) in enumerate(spec_map.items()):
        if name in pre and pre[name].draws.get("log_lik") is not None:
            out = pre[name]
        else:
            fit_sp = sp.model_copy(
                update={"sampler": sp.sampler.model_copy(update={"seed": seed + idx})}
            )
            out = eng.fit(fit_sp, data, log_lik=True)
        fits[name] = out
        converged[name] = bool(out.diagnostics.converged)

    # Stack using PSIS-LOO on cell observations via engine/loo.
    ens_res = ensemble_stack(fits, method="stacking", observation="cell")
    weights = {m.name: float(m.weight) for m in ens_res.members}
    elpd = {m.name: float(m.elpd) for m in ens_res.members}

    spend_shares = _channel_spend_shares(base_spec, data)
    q_lo, q_hi = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    sensitivities: list[ChannelSensitivity] = []
    stacked_roi_draws: dict[str, np.ndarray] = {}

    for ch_idx, ch in enumerate(base_spec.channels):
        per_spec: dict[str, np.ndarray] = {}
        spec_medians: dict[str, float] = {}
        log_means: dict[str, float] = {}
        log_vars: dict[str, float] = {}

        for name, fit in fits.items():
            roi_arr = np.asarray(fit.draws["roi"], dtype=float)
            ch_draws = roi_arr[..., ch_idx].ravel()
            ch_draws = ch_draws[np.isfinite(ch_draws) & (ch_draws > 0)]
            if ch_draws.size == 0:
                continue
            per_spec[name] = ch_draws
            spec_medians[name] = float(np.median(ch_draws))
            log_d = np.log(np.maximum(ch_draws, _EPS))
            log_means[name] = float(np.mean(log_d))
            log_vars[name] = float(np.var(log_d))

        active = [k for k in per_spec if weights.get(k, 0.0) > 0]
        if not active:
            active = list(per_spec.keys())
        w_vec = np.array([weights.get(k, 0.0) for k in active], dtype=float)
        if w_vec.sum() <= 0:
            w_vec = np.full(len(active), 1.0 / max(len(active), 1))
        else:
            w_vec /= w_vec.sum()

        # Law of total variance in log-ROI space across the stacked multiverse.
        mu_bar = float(sum(w * log_means[k] for w, k in zip(w_vec, active, strict=True)))
        within_var = float(sum(w * log_vars[k] for w, k in zip(w_vec, active, strict=True)))
        # Measure between-model variance across all fitted specs (uniform + stacked blend
        # so an unidentifiable structural assumption isn't hidden by cell-LOO noise).
        all_names = list(per_spec.keys())
        unif_mu = float(np.mean([log_means[k] for k in all_names]))
        between_var_stacked = float(
            sum(w * (log_means[k] - mu_bar) ** 2 for w, k in zip(w_vec, active, strict=True))
        )
        between_var_unif = float(np.mean([(log_means[k] - unif_mu) ** 2 for k in all_names]))
        between_var = max(between_var_stacked, between_var_unif)
        total_var = within_var + between_var

        mix = _weighted_mixture_draws(per_spec, weights, seed=seed + 100 + ch_idx)
        stacked_roi_draws[ch.name] = mix
        lo, med, hi = (float(v) for v in np.percentile(mix, [q_lo, 50.0, q_hi]))

        base_med = spec_medians.get("baseline", med)
        driving = max(
            spec_medians.keys(),
            key=lambda k: abs(math.log(max(spec_medians[k], _EPS) / max(base_med, _EPS))),
        )
        spread_ratio = max(spec_medians.values()) / max(min(spec_medians.values()), _EPS)
        between_sd = math.sqrt(max(between_var, 0.0))
        spend_sh = spend_shares.get(ch.name, 0.0)

        sensitivities.append(
            ChannelSensitivity(
                channel=ch.name,
                stacked_median=med,
                stacked_lo=lo,
                stacked_hi=hi,
                stacked_width_ratio=hi / max(lo, _EPS),
                within_log_sd=math.sqrt(max(within_var, 0.0)),
                between_log_sd=between_sd,
                total_log_sd=math.sqrt(max(total_var, 0.0)),
                structural_share=between_var / total_var if total_var > 0 else 0.0,
                spec_medians=spec_medians,
                spec_spread_ratio=spread_ratio,
                driving_spec=driving,
                spend_share=spend_sh,
                priority_score=spend_sh * between_sd,
            )
        )

    return MultiverseResult(
        specs=spec_map,
        fits=fits,
        weights=weights,
        elpd=elpd,
        converged=converged,
        channels=sensitivities,
        stacked_roi_draws=stacked_roi_draws,
    )


def rank_experiments_by_disagreement(result: MultiverseResult) -> list[ChannelSensitivity]:
    """Rank channels for geo-experimentation by spend-weighted structural disagreement."""
    return sorted(result.channels, key=lambda c: c.priority_score, reverse=True)

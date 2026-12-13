"""Semi-synthetic spike-in validation on any brand's real or simulated dataset (D712).

Instead of relying solely on a synthetic brand generator (which risks circularity),
this module takes an existing `MMMDataset`, injects a synthetic probe channel with
known ground-truth ROI directly onto the dataset's actual KPI panel (preserving the
brand's real baseline, seasonality, regional trends, and residual noise), refits the
model, and scores exact recovery using strictly proper scoring rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from caliper.contracts import ChannelSpec, ModelSpec
from caliper.engines import MMMDataset
from caliper.multiverse.scoring import crps_samples, winkler_interval_score

PROBE_CHANNEL = "spikein_probe"
_EPS = 1e-12


@dataclass(frozen=True)
class SpikeInResult:
    probe_channel: str
    true_roi: float
    estimated_median: float
    lo_90: float
    hi_90: float
    covered_90: bool
    width_ratio: float
    abs_log_err: float
    signed_log_err: float
    winkler_90: float
    crps: float
    converged: bool
    max_existing_shift_ratio: float
    existing_channel_shifts: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_channel": self.probe_channel,
            "true_roi": round(self.true_roi, 4),
            "estimated_median": round(self.estimated_median, 4),
            "lo_90": round(self.lo_90, 4),
            "hi_90": round(self.hi_90, 4),
            "covered_90": self.covered_90,
            "width_ratio": round(self.width_ratio, 2),
            "abs_log_err": round(self.abs_log_err, 4),
            "signed_log_err": round(self.signed_log_err, 4),
            "winkler_90": round(self.winkler_90, 4),
            "crps": round(self.crps, 4),
            "converged": self.converged,
            "max_existing_shift_ratio": round(self.max_existing_shift_ratio, 3),
            "existing_channel_shifts": {
                k: round(v, 3) for k, v in self.existing_channel_shifts.items()
            },
        }


def _geometric_adstock(x: np.ndarray, alpha: float, max_lag: int) -> np.ndarray:
    """Normalized geometric adstock along the time axis (G, T)."""
    g_n, t_n = x.shape
    w = min(max_lag + 1, t_n)
    weights = np.array([alpha**k for k in range(w)], dtype=float)
    weights /= weights.sum()
    out = np.zeros_like(x, dtype=float)
    for g in range(g_n):
        for t in range(t_n):
            k_max = min(w, t + 1)
            out[g, t] = float(np.dot(weights[:k_max], x[g, t - k_max + 1 : t + 1][::-1]))
    return out


def inject_spikein_channel(
    spec: ModelSpec,
    data: MMMDataset,
    *,
    true_roi: float = 2.0,
    spend_share: float = 0.08,
    adstock_alpha: float = 0.35,
    ec: float = 0.8,
    seed: int = 42,
    probe_name: str = PROBE_CHANNEL,
) -> tuple[ModelSpec, MMMDataset]:
    """Return a copy of `(spec, data)` with a synthetic probe channel added to `kpi`."""
    rng = np.random.default_rng(seed)
    g_n, t_n = data.kpi.shape

    total_existing_spend = float(np.nansum(data.spend))
    if total_existing_spend <= 0:
        total_existing_spend = float(np.nansum(data.kpi)) * 0.25
    target_spend = total_existing_spend * spend_share

    # Geo-varying, realistic flighted spend so the probe is identifiable in geo panels.
    pop = np.asarray(data.population, dtype=float)
    pop_share = pop / max(float(pop.sum()), _EPS)
    raw = np.zeros((g_n, t_n), dtype=float)
    for g in range(g_n):
        # Independent AR(1) + occasional dark flights per geo.
        z = np.zeros(t_n, dtype=float)
        for t in range(t_n):
            z[t] = (0.65 * z[t - 1] if t > 0 else 0.0) + rng.normal(0.0, 0.7)
        flight = (rng.uniform(0.0, 1.0, size=t_n) > 0.15).astype(float)
        raw[g] = pop_share[g] * np.exp(z) * flight
    raw_sum = float(raw.sum())
    if raw_sum <= 0:
        raw = np.outer(pop_share, np.ones(t_n))
        raw_sum = float(raw.sum())
    probe_spend = raw * (target_spend / raw_sum)

    # Scale per capita by median positive spend, then apply adstock + Hill(slope=1).
    per_cap = probe_spend / np.maximum(pop[:, None], _EPS)
    pos = per_cap[per_cap > 0]
    med = float(np.median(pos)) if pos.size > 0 else 1.0
    scaled = per_cap / max(med, _EPS)
    max_lag = spec.channels[0].adstock.max_lag if spec.channels else 8
    adstocked = _geometric_adstock(scaled, adstock_alpha, max_lag)
    hill = adstocked / (adstocked + ec)

    # Calibrate incremental revenue so total incremental revenue / total spend == true_roi.
    rev_per_kpi = float(data.revenue_per_kpi) if data.revenue_per_kpi is not None else 1.0
    raw_inc_kpi = hill * pop[:, None]
    obs_mask = data.kpi_observed if data.kpi_observed is not None else np.isfinite(data.kpi)
    inc_sum = float(np.sum(raw_inc_kpi[obs_mask]))
    target_inc_kpi = (true_roi * float(probe_spend[obs_mask].sum())) / max(rev_per_kpi, _EPS)
    scale_factor = target_inc_kpi / max(inc_sum, _EPS)
    added_kpi = raw_inc_kpi * scale_factor

    new_kpi = data.kpi.copy()
    new_kpi = np.where(np.isfinite(new_kpi), new_kpi + added_kpi, new_kpi)

    new_spend = np.concatenate([data.spend, probe_spend[:, :, None]], axis=2)
    new_exposure = (
        np.concatenate([data.exposure, probe_spend[:, :, None]], axis=2)
        if data.exposure is not None
        else None
    )
    new_geo_cov = dict(data.geo_coverage)
    new_geo_cov[probe_name] = 1.0

    new_data = MMMDataset(
        dates=list(data.dates),
        geos=list(data.geos),
        channels=[*data.channels, probe_name],
        kpi=new_kpi,
        spend=new_spend,
        population=data.population.copy(),
        exposure=new_exposure,
        controls=data.controls.copy() if data.controls is not None else None,
        control_names=list(data.control_names),
        revenue_per_kpi=data.revenue_per_kpi,
        snapshot_id=None,
        kpi_observed=data.kpi_observed.copy() if data.kpi_observed is not None else None,
        geo_coverage=new_geo_cov,
    )
    probe_spec = ChannelSpec(
        name=probe_name,
        spend_column=probe_name,
        adstock=spec.channels[0].adstock.model_copy(),
        saturation=spec.channels[0].saturation.model_copy(),
    )
    new_spec = spec.model_copy(update={"channels": [*spec.channels, probe_spec]})
    return new_spec, new_data


def run_spikein(
    spec: ModelSpec,
    data: MMMDataset,
    *,
    baseline_roi_medians: dict[str, float] | None = None,
    true_roi: float = 2.0,
    spend_share: float = 0.08,
    adstock_alpha: float = 0.35,
    seed: int = 42,
    engine: Any | None = None,
) -> SpikeInResult:
    """Inject a synthetic probe channel into `data`, fit, and score recovery."""
    from caliper.engines.caliper_rust import CaliperRustEngine

    eng = engine if engine is not None else CaliperRustEngine()
    sp_new, data_new = inject_spikein_channel(
        spec,
        data,
        true_roi=true_roi,
        spend_share=spend_share,
        adstock_alpha=adstock_alpha,
        seed=seed,
    )
    fit = eng.fit(sp_new, data_new)
    roi_arr = np.asarray(fit.draws["roi"], dtype=float)
    probe_idx = len(sp_new.channels) - 1
    probe_draws = roi_arr[..., probe_idx].ravel()
    probe_draws = probe_draws[np.isfinite(probe_draws) & (probe_draws > 0)]

    lo, med, hi = (float(v) for v in np.percentile(probe_draws, [5.0, 50.0, 95.0]))
    signed = math.log(max(med, _EPS) / max(true_roi, _EPS))

    shifts: dict[str, float] = {}
    if baseline_roi_medians:
        for i, ch in enumerate(spec.channels):
            base_m = baseline_roi_medians.get(ch.name)
            if base_m and base_m > 0:
                new_m = float(np.median(roi_arr[..., i].ravel()))
                shifts[ch.name] = max(new_m / base_m, base_m / max(new_m, _EPS))

    return SpikeInResult(
        probe_channel=PROBE_CHANNEL,
        true_roi=true_roi,
        estimated_median=med,
        lo_90=lo,
        hi_90=hi,
        covered_90=bool(lo <= true_roi <= hi),
        width_ratio=hi / max(lo, _EPS),
        abs_log_err=abs(signed),
        signed_log_err=signed,
        winkler_90=winkler_interval_score(lo, hi, true_roi, alpha=0.10),
        crps=crps_samples(probe_draws, true_roi),
        converged=bool(fit.diagnostics.converged),
        max_existing_shift_ratio=max(shifts.values()) if shifts else 1.0,
        existing_channel_shifts=shifts,
    )

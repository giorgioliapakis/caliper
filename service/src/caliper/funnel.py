"""Full-funnel joint modeling (`spend -> upper KPI -> lagged downstream KPI -> revenue`).

Designed for SaaS, PLG, and subscription businesses where downstream paid conversions
are lower-volume and lag behind upper-funnel events (such as 7-day free trials).

1. Fits the Rust MMM on the high-volume upper-funnel KPI (e.g. trial starts) to get
   sharp posterior draws of incremental upper-funnel conversions per $1 spent.
2. Estimates a non-negative distributed-lag conversion bridge from upper KPI to
   downstream KPI (e.g. paid subscriptions) with block-bootstrap uncertainty.
3. Propagates upper-funnel MMM posterior draws through the conversion bridge and
   optional LTV multiplier to produce funnel-stabilized downstream ROI intervals,
   optionally comparing width against a direct downstream MMM fit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from caliper.contracts import ModelSpec
from caliper.engines import MMMDataset
from caliper.engines.caliper_rust import CaliperRustEngine


@dataclass(frozen=True)
class ConversionBridge:
    max_lag_periods: int
    lag_rates: list[float]
    lag_shares: list[float]
    total_rate_median: float
    total_rate_ci_low: float
    total_rate_ci_high: float
    r2: float


@dataclass(frozen=True)
class FunnelChannelROI:
    channel: str
    upper_roi_median: float
    upper_roi_ci_low: float
    upper_roi_ci_high: float
    funnel_roi_median: float
    funnel_roi_ci_low: float
    funnel_roi_ci_high: float
    funnel_width_ratio: float
    direct_roi_median: float | None = None
    direct_roi_ci_low: float | None = None
    direct_roi_ci_high: float | None = None
    direct_width_ratio: float | None = None
    tightening_factor: float | None = None


@dataclass(frozen=True)
class FunnelResult:
    upper_kpi: str
    downstream_kpi: str
    ltv_per_downstream: float
    bridge: ConversionBridge
    channels: list[FunnelChannelROI]

    def to_dict(self) -> dict[str, Any]:
        return {
            "upper_kpi": self.upper_kpi,
            "downstream_kpi": self.downstream_kpi,
            "ltv_per_downstream": self.ltv_per_downstream,
            "bridge": asdict(self.bridge),
            "channels": [asdict(c) for c in self.channels],
        }


def _fit_nonneg_lag_bridge(
    upper: np.ndarray,
    downstream: np.ndarray,
    *,
    max_lag: int = 3,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[ConversionBridge, np.ndarray]:
    """Estimate non-negative distributed-lag conversion rates + bootstrap draws.

    Model: downstream_{g,t} = alpha_g + sum_{l=0..max_lag} w_l * upper_{g,t-l} + e_{g,t}
    with w_l >= 0 (projected least squares / NNLS via active-set coordinate descent).
    """
    g, t = upper.shape
    l_max = max(0, min(max_lag, t - 4))

    # Build lagged matrix on t >= l_max, demeaned within each geo to remove geo intercepts
    t_eff = t - l_max
    x_lags = np.zeros((g, t_eff, l_max + 1), dtype=float)
    for lag in range(l_max + 1):
        sl = upper[:, l_max - lag : t - lag]
        x_lags[:, :, lag] = sl - sl.mean(axis=1, keepdims=True)
    y_dem = downstream[:, l_max:] - downstream[:, l_max:].mean(axis=1, keepdims=True)

    def _nnls(x_2d: np.ndarray, y_1d: np.ndarray) -> np.ndarray:
        p = x_2d.shape[1]
        gram = x_2d.T @ x_2d + 1e-8 * np.eye(p)
        rhs = x_2d.T @ y_1d
        w = np.maximum(0.0, np.linalg.solve(gram, rhs))
        # Projected Gauss-Seidel refinement for exact non-negativity
        for _ in range(40):
            for j in range(p):
                rem = rhs[j] - float(np.dot(gram[j], w)) + gram[j, j] * w[j]
                w[j] = max(0.0, rem / max(gram[j, j], 1e-12))
        return w

    x_full = x_lags.reshape(-1, l_max + 1)
    y_full = y_dem.ravel()
    w_hat = _nnls(x_full, y_full)
    pred = x_full @ w_hat
    ss_res = float(np.sum((y_full - pred) ** 2))
    ss_tot = float(np.sum((y_full - np.mean(y_full)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    # Geo-cluster bootstrap so conversion-rate uncertainty respects geo correlation
    rng = np.random.default_rng(seed)
    total_draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        g_idx = rng.integers(0, g, size=g)
        xb = x_lags[g_idx].reshape(-1, l_max + 1)
        yb = y_dem[g_idx].ravel()
        wb = _nnls(xb, yb)
        total_draws[b] = float(np.sum(wb))

    tot_hat = float(np.sum(w_hat))
    lag_shares = [round(float(w / tot_hat), 4) if tot_hat > 1e-12 else 0.0 for w in w_hat]
    q05, q50, q95 = np.quantile(total_draws, [0.05, 0.50, 0.95])

    bridge = ConversionBridge(
        max_lag_periods=l_max,
        lag_rates=[round(float(w), 5) for w in w_hat],
        lag_shares=lag_shares,
        total_rate_median=round(float(q50), 5),
        total_rate_ci_low=round(float(q05), 5),
        total_rate_ci_high=round(float(q95), 5),
        r2=round(float(r2), 4),
    )
    return bridge, total_draws


def analyze_funnel(
    upper_spec: ModelSpec,
    upper_data: MMMDataset,
    downstream_kpi: np.ndarray,
    *,
    downstream_name: str = "paid_conversions",
    ltv_per_downstream: float = 1.0,
    max_lag_periods: int = 3,
    compare_direct: bool = False,
    seed: int = 42,
) -> FunnelResult:
    """Fit upper-funnel MMM and propagate posterior ROI draws through a lagged conversion bridge."""
    ds_down = np.asarray(downstream_kpi, dtype=float)
    if ds_down.shape != upper_data.kpi.shape:
        raise ValueError(
            f"downstream_kpi shape {ds_down.shape} != upper_data.kpi shape {upper_data.kpi.shape}"
        )

    eng = CaliperRustEngine()
    fit_up = eng.fit(upper_spec, upper_data)

    bridge, rate_draws = _fit_nonneg_lag_bridge(
        upper_data.kpi, ds_down, max_lag=max_lag_periods, n_boot=400, seed=seed
    )

    fit_direct = None
    if compare_direct:
        down_data = MMMDataset(
            dates=list(upper_data.dates),
            geos=list(upper_data.geos),
            channels=list(upper_data.channels),
            kpi=ds_down * float(ltv_per_downstream),
            spend=upper_data.spend.copy(),
            population=upper_data.population.copy(),
            controls=upper_data.controls.copy() if upper_data.controls is not None else None,
            control_names=list(upper_data.control_names),
        )
        down_spec = upper_spec.model_copy(update={"kpi": downstream_name, "kpi_is_revenue": True})
        fit_direct = eng.fit(down_spec, down_data)

    rng = np.random.default_rng(seed + 1)
    roi_up_mat = np.asarray(fit_up.draws["roi"], dtype=float)  # (S, C)
    if roi_up_mat.ndim == 3:
        roi_up_mat = roi_up_mat.reshape(-1, roi_up_mat.shape[-1])
    n_s = roi_up_mat.shape[0]
    sampled_rates = rate_draws[rng.integers(0, len(rate_draws), size=n_s)]

    roi_dir_mat = None
    if fit_direct is not None:
        roi_dir_mat = np.asarray(fit_direct.draws["roi"], dtype=float)
        if roi_dir_mat.ndim == 3:
            roi_dir_mat = roi_dir_mat.reshape(-1, roi_dir_mat.shape[-1])

    out_channels: list[FunnelChannelROI] = []
    for ci, ch in enumerate(upper_data.channels):
        up_d = roi_up_mat[:, ci]
        u05, u50, u95 = np.quantile(up_d, [0.05, 0.50, 0.95])

        fun_d = up_d * sampled_rates * float(ltv_per_downstream)
        f05, f50, f95 = np.quantile(fun_d, [0.05, 0.50, 0.95])
        f_width = float(f95 / max(f05, 1e-9)) if f05 > 0 else float("inf")

        d_med = d_lo = d_hi = d_width = tight = None
        if roi_dir_mat is not None:
            dd = roi_dir_mat[:, ci]
            q05, q50, q95 = np.quantile(dd, [0.05, 0.50, 0.95])
            d_med, d_lo, d_hi = round(float(q50), 4), round(float(q05), 4), round(float(q95), 4)
            d_width = round(float(q95 / max(q05, 1e-9)), 3) if q05 > 0 else None
            if d_width is not None and np.isfinite(f_width) and f_width > 0:
                tight = round(float(d_width / f_width), 3)

        out_channels.append(
            FunnelChannelROI(
                channel=ch,
                upper_roi_median=round(float(u50), 4),
                upper_roi_ci_low=round(float(u05), 4),
                upper_roi_ci_high=round(float(u95), 4),
                funnel_roi_median=round(float(f50), 4),
                funnel_roi_ci_low=round(float(f05), 4),
                funnel_roi_ci_high=round(float(f95), 4),
                funnel_width_ratio=round(f_width, 3) if np.isfinite(f_width) else 999.0,
                direct_roi_median=d_med,
                direct_roi_ci_low=d_lo,
                direct_roi_ci_high=d_hi,
                direct_width_ratio=d_width,
                tightening_factor=tight,
            )
        )

    return FunnelResult(
        upper_kpi=upper_spec.kpi,
        downstream_kpi=downstream_name,
        ltv_per_downstream=float(ltv_per_downstream),
        bridge=bridge,
        channels=out_channels,
    )

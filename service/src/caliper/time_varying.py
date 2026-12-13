"""Time-varying channel efficiency & creative-fatigue vs. saturation decomposition.

Standard MMMs estimate a single static ROI per channel over an entire year.
In practice, channel efficiency drifts as creatives wear out, audiences saturate,
or ad-platform algorithms shift.

This module fits a smooth time-varying efficiency trajectory (via regularized RBF
time knots on top of geo fixed effects, per-geo trends, seasonality, and controls)
with 90% uncertainty intervals, and optionally incorporates per-channel
`creative_freshness` covariates to distinguish:
- `creative_fatigue_likely`: efficiency dropped alongside creative freshness
- `saturation_likely`: efficiency dropped as spend surged
- `improving` / `stable` / `efficiency_drift_investigate`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from caliper.engines import MMMDataset

DriftDiagnosis = Literal[
    "stable",
    "improving",
    "creative_fatigue_likely",
    "saturation_likely",
    "efficiency_drift_investigate",
]


@dataclass(frozen=True)
class TimeVaryingPoint:
    date: str
    roi: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class ChannelTimeVaryingSummary:
    channel: str
    early_roi: float
    late_roi: float
    drift_pct: float
    spend_change_pct: float
    creative_freshness_corr: float | None
    creative_change_pct: float | None
    diagnosis: DriftDiagnosis
    explanation: str
    trajectory: list[TimeVaryingPoint]


@dataclass(frozen=True)
class TimeVaryingResult:
    n_knots: int
    channels: list[ChannelTimeVaryingSummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_knots": self.n_knots,
            "channels": [
                {
                    **{k: v for k, v in asdict(c).items() if k != "trajectory"},
                    "trajectory": [asdict(p) for p in c.trajectory],
                }
                for c in self.channels
            ],
        }


def _rbf_basis(t: int, n_knots: int) -> np.ndarray:
    """Smooth normalized Gaussian RBF time basis of shape (T, n_knots)."""
    grid = np.linspace(0.0, 1.0, t)
    centers = np.linspace(0.0, 1.0, n_knots)
    width = (1.0 / max(n_knots - 1, 1)) * 0.85
    raw = np.exp(-0.5 * ((grid[:, None] - centers[None, :]) / max(width, 1e-6)) ** 2)
    return raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-12)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denom) if denom > 1e-12 else 0.0


def estimate_time_varying_roi(
    data: MMMDataset,
    *,
    n_knots: int = 5,
    creative_freshness: dict[str, np.ndarray] | None = None,
    smooth_penalty: float = 1.0,
    ridge_penalty: float = 1.0,
) -> TimeVaryingResult:
    """Estimate smooth time-varying ROI per channel with 90% intervals and drift diagnosis.

    `creative_freshness` is an optional mapping `{channel_name: array_of_len_T}` (e.g.,
    weekly share of spend on newly launched creatives, or creative diversity index).
    """
    g, t, c_count = data.spend.shape
    k = max(2, min(n_knots, max(2, t // 6)))
    basis = _rbf_basis(t, k)  # (T, K)

    # 1. Build nuisance design matrix: geo FE, per-geo linear trends, Fourier seasonality, controls.
    t_norm = np.linspace(-1.0, 1.0, t)
    nuisance_cols: list[np.ndarray] = []
    for gi in range(g):
        fe = np.zeros((g, t), dtype=float)
        fe[gi, :] = 1.0
        nuisance_cols.append(fe.ravel())
        tr = np.zeros((g, t), dtype=float)
        tr[gi, :] = t_norm
        nuisance_cols.append(tr.ravel())

    idx = np.arange(t, dtype=float)
    for period in (52.0, 26.0):
        nuisance_cols.append(np.broadcast_to(np.sin(2.0 * np.pi * idx / period)[None, :], (g, t)).ravel())
        nuisance_cols.append(np.broadcast_to(np.cos(2.0 * np.pi * idx / period)[None, :], (g, t)).ravel())

    if data.controls is not None and data.controls.shape[2] > 0:
        for ci in range(data.controls.shape[2]):
            ctrl = data.controls[:, :, ci]
            sd = float(np.std(ctrl))
            nuisance_cols.append(((ctrl - float(np.mean(ctrl))) / (sd if sd > 1e-12 else 1.0)).ravel())

    x_nuis = np.column_stack(nuisance_cols)
    p_nuis = x_nuis.shape[1]

    # 2. Build time-varying media columns: for each channel c and knot j, spend_{g,t,c} * basis_{t,j}.
    media_cols: list[np.ndarray] = []
    for ci in range(c_count):
        sp = data.spend[:, :, ci]  # (G, T)
        for j in range(k):
            media_cols.append((sp * basis[None, :, j]).ravel())
    x_media = np.column_stack(media_cols)

    x_all = np.hstack([x_nuis, x_media])
    p_tot = x_all.shape[1]

    # 3. Penalty matrix: light ridge on nuisance (never penalize geo intercepts!),
    #    first-difference smoothness on channel knots.
    pen = np.zeros((p_tot, p_tot), dtype=float)
    nuis_diag = np.full(p_nuis, ridge_penalty, dtype=float)
    nuis_diag[0 : 2 * g : 2] = 1e-6  # unpenalized geo fixed effects
    pen[:p_nuis, :p_nuis] = np.diag(nuis_diag)

    # First-difference smoothness across adjacent knots encourages stable ROI unless data pulls it apart
    diff_mat = np.zeros((k - 1, k), dtype=float)
    for j in range(k - 1):
        diff_mat[j, j] = -1.0
        diff_mat[j, j + 1] = 1.0
    knot_pen = smooth_penalty * (diff_mat.T @ diff_mat) + 1e-4 * np.eye(k)

    # Scale penalty by mean squared spend per channel so smoothness is scale-invariant
    for ci in range(c_count):
        s_scale = float(np.mean(data.spend[:, :, ci] ** 2)) + 1e-6
        sl = slice(p_nuis + ci * k, p_nuis + (ci + 1) * k)
        pen[sl, sl] = knot_pen * (s_scale * g * 0.05)

    y = data.kpi.ravel()
    gram = x_all.T @ x_all + pen
    cov_inv = np.linalg.inv(gram)
    beta = cov_inv @ (x_all.T @ y)
    resid = y - x_all @ beta
    dof = max(1, len(y) - p_tot)
    sigma2 = float(np.dot(resid, resid)) / dof
    cov_beta = sigma2 * cov_inv

    q_len = max(2, t // 4)
    summaries: list[ChannelTimeVaryingSummary] = []

    for ci, ch in enumerate(data.channels):
        sl = slice(p_nuis + ci * k, p_nuis + (ci + 1) * k)
        b_ch = beta[sl]  # (K,)
        cov_ch = cov_beta[sl, sl]  # (K, K)

        roi_t = basis @ b_ch  # (T,)
        var_t = np.einsum("tj,jk,tk->t", basis, cov_ch, basis)
        se_t = np.sqrt(np.maximum(var_t, 0.0))

        early_roi = float(np.mean(roi_t[:q_len]))
        late_roi = float(np.mean(roi_t[-q_len:]))
        drift_pct = (late_roi - early_roi) / max(abs(early_roi), 1e-6)

        sp_t = data.spend[:, :, ci].sum(axis=0)
        early_sp = float(np.mean(sp_t[:q_len]))
        late_sp = float(np.mean(sp_t[-q_len:]))
        spend_chg = (late_sp - early_sp) / max(abs(early_sp), 1e-6)

        cf_corr: float | None = None
        cf_chg: float | None = None
        if creative_freshness and ch in creative_freshness:
            cf = np.asarray(creative_freshness[ch], dtype=float).ravel()
            if cf.shape[0] == t:
                cf_corr = round(_safe_corr(roi_t, cf), 4)
                early_cf = float(np.mean(cf[:q_len]))
                late_cf = float(np.mean(cf[-q_len:]))
                cf_chg = round((late_cf - early_cf) / max(abs(early_cf), 1e-6), 4)

        # Diagnose cause of drift
        if drift_pct <= -0.15:
            if cf_corr is not None and cf_chg is not None and cf_corr >= 0.45 and cf_chg <= -0.15:
                diag: DriftDiagnosis = "creative_fatigue_likely"
                expl = (
                    f"{ch} ROI fell {drift_pct:.0%} ({early_roi:.2f} to {late_roi:.2f}) while "
                    f"creative freshness dropped {cf_chg:.0%} (r={cf_corr:.2f}). Refresh creative "
                    "before cutting channel budget."
                )
            elif spend_chg >= 0.25:
                diag = "saturation_likely"
                expl = (
                    f"{ch} ROI fell {drift_pct:.0%} ({early_roi:.2f} to {late_roi:.2f}) as "
                    f"spend surged +{spend_chg:.0%}, consistent with diminishing returns / saturation."
                )
            else:
                diag = "efficiency_drift_investigate"
                expl = (
                    f"{ch} ROI fell {drift_pct:.0%} ({early_roi:.2f} to {late_roi:.2f}) without a "
                    "major spend increase. Check creative wear-out, targeting changes, or competition."
                )
        elif drift_pct >= 0.15:
            diag = "improving"
            expl = f"{ch} ROI improved +{drift_pct:.0%} ({early_roi:.2f} to {late_roi:.2f}) over the period."
        else:
            diag = "stable"
            expl = f"{ch} ROI stayed relatively stable ({early_roi:.2f} early vs {late_roi:.2f} late)."

        traj = [
            TimeVaryingPoint(
                date=str(data.dates[ti]),
                roi=round(float(roi_t[ti]), 4),
                ci_low=round(float(roi_t[ti] - 1.645 * se_t[ti]), 4),
                ci_high=round(float(roi_t[ti] + 1.645 * se_t[ti]), 4),
            )
            for ti in range(t)
        ]

        summaries.append(
            ChannelTimeVaryingSummary(
                channel=ch,
                early_roi=round(early_roi, 4),
                late_roi=round(late_roi, 4),
                drift_pct=round(drift_pct, 4),
                spend_change_pct=round(spend_chg, 4),
                creative_freshness_corr=cf_corr,
                creative_change_pct=cf_chg,
                diagnosis=diag,
                explanation=expl,
                trajectory=traj,
            )
        )

    return TimeVaryingResult(n_knots=k, channels=summaries)

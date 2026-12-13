"""Generic, un-prescribed residual anomaly detector for geo-panel KPI data (D718).

Fits a fast, deterministic ridge-regularized panel baseline (per-geo intercepts,
national period effects, per-geo linear trends, plus observed media spend and controls)
and scores residuals with robust MAD z-scores at both national and per-geo levels.

Makes zero assumptions about what caused an anomaly: returns pure `(scope, date, geo,
observed, expected, residual, pct_surprise, z_score, direction)` records that any
external agent can cross-reference against its own company context (launches, promos,
PR, creative changes, outages, tracking breaks).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from caliper.engines import MMMDataset

_MAD_SCALE = 0.6744897501960817
_EPS = 1e-12


@dataclass(frozen=True)
class Anomaly:
    scope: Literal["national", "geo"]
    date: str
    geo: str
    observed: float
    expected: float
    residual: float
    pct_surprise: float | None
    z_score: float
    direction: Literal["spike", "drop"]


def _robust_z(x: np.ndarray) -> np.ndarray:
    """Modified z-score using median and MAD (falls back to SD if MAD == 0)."""
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    if mad > _EPS:
        return _MAD_SCALE * (x - med) / mad
    sd = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    if sd > _EPS:
        return (x - med) / sd
    return np.zeros_like(x)


def _fit_panel_expected(data: MMMDataset, *, ridge: float = 1e-2) -> np.ndarray:
    """Fast deterministic expected KPI `(G, T)` removing geo levels, per-geo linear trends,
    smooth national time baseline (yearly Fourier + linear/quadratic trend), media, and controls.

    Uses a smooth national time basis rather than saturated week dummies so national shocks
    (launches, PR spikes, tracking breaks) remain visible in the national residuals.
    """
    g_n, t_n = data.kpi.shape
    obs = (
        np.asarray(data.kpi_observed, dtype=bool)
        if data.kpi_observed is not None
        else np.isfinite(data.kpi)
    )
    obs = obs & np.isfinite(data.kpi)
    y = np.where(obs, np.asarray(data.kpi, dtype=float), 0.0)

    # Scale each geo by its observed mean KPI so ridge penalizes all geos evenly.
    geo_scale = np.zeros(g_n, dtype=float)
    for g in range(g_n):
        vals = y[g, obs[g]]
        m = float(np.mean(vals)) if vals.size > 0 else 1.0
        geo_scale[g] = m if abs(m) > _EPS else 1.0
    y_scaled = y / geo_scale[:, None]

    # Time coordinates in [-1, 1] and yearly Fourier harmonics (2 pairs).
    t_idx = np.linspace(-1.0, 1.0, t_n) if t_n > 1 else np.zeros(1)
    days = np.array([d.toordinal() for d in data.dates], dtype=float)
    ph1 = 2.0 * np.pi * days / 365.25
    ph2 = 4.0 * np.pi * days / 365.25
    nat_basis = np.column_stack(
        [t_idx, t_idx**2, np.sin(ph1), np.cos(ph1), np.sin(ph2), np.cos(ph2)]
    )

    # Build design matrix over all G*T cells:
    # [geo intercepts (G), geo linear trends (G), national smooth basis (6), scaled media (M), controls (K)]
    m_n = data.spend.shape[2]
    k_n = data.controls.shape[2] if data.controls is not None else 0
    n_cols = g_n + g_n + nat_basis.shape[1] + m_n + k_n

    X = np.zeros((g_n * t_n, n_cols), dtype=float)
    for g in range(g_n):
        sl = slice(g * t_n, (g + 1) * t_n)
        X[sl, g] = 1.0
        X[sl, g_n + g] = t_idx
        X[sl, 2 * g_n : 2 * g_n + nat_basis.shape[1]] = nat_basis
        for m in range(m_n):
            col = data.spend[g, :, m] / geo_scale[g]
            sd = float(np.std(col))
            X[sl, 2 * g_n + nat_basis.shape[1] + m] = (
                (col - float(np.mean(col))) / sd if sd > _EPS else 0.0
            )
        if data.controls is not None:
            for k in range(k_n):
                col = data.controls[g, :, k]
                sd = float(np.std(col))
                X[sl, 2 * g_n + nat_basis.shape[1] + m_n + k] = (
                    (col - float(np.mean(col))) / sd if sd > _EPS else 0.0
                )

    mask_flat = obs.ravel()
    X_obs = X[mask_flat]
    y_obs = y_scaled.ravel()[mask_flat]
    if X_obs.shape[0] < 4:
        return np.repeat(geo_scale[:, None], t_n, axis=1)

    # Ridge-regularized normal equations (unpenalized geo intercepts).
    pen = np.full(n_cols, float(ridge), dtype=float)
    pen[:g_n] = 1e-6
    xtx = X_obs.T @ X_obs + np.diag(pen)
    xty = X_obs.T @ y_obs
    beta = np.linalg.solve(xtx, xty)
    pred_scaled = (X @ beta).reshape(g_n, t_n)
    return pred_scaled * geo_scale[:, None]


def detect_anomalies(
    data: MMMDataset,
    *,
    z_threshold: float = 3.0,
    top_n: int = 25,
    ridge: float = 1e-2,
) -> dict[str, Any]:
    """Detect national and per-geo KPI residual anomalies on `data`."""
    g_n, t_n = data.kpi.shape
    obs = (
        np.asarray(data.kpi_observed, dtype=bool)
        if data.kpi_observed is not None
        else np.isfinite(data.kpi)
    )
    obs = obs & np.isfinite(data.kpi)
    expected = _fit_panel_expected(data, ridge=ridge)
    resid = np.where(obs, data.kpi - expected, np.nan)

    anomalies: list[Anomaly] = []

    # 1. National-level weekly anomalies (summed over observed geos each period).
    nat_obs = np.array([float(np.sum(data.kpi[obs[:, t], t])) for t in range(t_n)])
    nat_exp = np.array([float(np.sum(expected[obs[:, t], t])) for t in range(t_n)])
    nat_valid = np.array([bool(np.any(obs[:, t])) for t in range(t_n)])
    nat_res = nat_obs - nat_exp
    if int(nat_valid.sum()) >= 5:
        z_nat = np.zeros(t_n, dtype=float)
        z_nat[nat_valid] = _robust_z(nat_res[nat_valid])
        for t in range(t_n):
            if nat_valid[t] and abs(z_nat[t]) >= z_threshold:
                pct = float(nat_res[t] / nat_exp[t]) if abs(nat_exp[t]) > _EPS else None
                anomalies.append(
                    Anomaly(
                        scope="national",
                        date=data.dates[t].isoformat(),
                        geo="ALL",
                        observed=round(float(nat_obs[t]), 2),
                        expected=round(float(nat_exp[t]), 2),
                        residual=round(float(nat_res[t]), 2),
                        pct_surprise=round(pct, 4) if pct is not None else None,
                        z_score=round(float(z_nat[t]), 3),
                        direction="spike" if nat_res[t] > 0 else "drop",
                    )
                )

    # 2. Per-geo anomalies (residual z-scored within each geo across its observed periods).
    for g in range(g_n):
        valid = obs[g]
        if int(valid.sum()) < 5:
            continue
        r_g = resid[g, valid]
        z_g = _robust_z(r_g)
        t_indices = np.flatnonzero(valid)
        for pos, t in enumerate(t_indices):
            zv = float(z_g[pos])
            if abs(zv) >= z_threshold:
                obs_v = float(data.kpi[g, t])
                exp_v = float(expected[g, t])
                res_v = obs_v - exp_v
                pct = float(res_v / exp_v) if abs(exp_v) > _EPS else None
                anomalies.append(
                    Anomaly(
                        scope="geo",
                        date=data.dates[int(t)].isoformat(),
                        geo=data.geos[g],
                        observed=round(obs_v, 2),
                        expected=round(exp_v, 2),
                        residual=round(res_v, 2),
                        pct_surprise=round(pct, 4) if pct is not None else None,
                        z_score=round(zv, 3),
                        direction="spike" if res_v > 0 else "drop",
                    )
                )

    anomalies.sort(key=lambda a: abs(a.z_score), reverse=True)
    kept = anomalies[:top_n]
    return {
        "n_geos": g_n,
        "n_periods": t_n,
        "z_threshold": z_threshold,
        "total_detected": len(anomalies),
        "national_count": sum(1 for a in anomalies if a.scope == "national"),
        "geo_count": sum(1 for a in anomalies if a.scope == "geo"),
        "anomalies": [asdict(a) for a in kept],
    }

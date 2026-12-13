"""Proactive confounder and control-variable screening (`caliper screen-controls`).

Allows an agent or data pipeline to submit candidate covariates proactively every
week (e.g. product launches, pricing changes, creative metrics, PR/events scraped
from Slack, Notion, or a warehouse) even when no KPI anomaly was flagged.

Every candidate is tested through three scientific gates before entering the MMM:
1. Degeneracy check (non-finite or zero-variance columns rejected).
2. Mediator / bad-control guard: rejects variables that appear downstream of media
   spend (spend at t-1 predicts candidate at t) or nearly collinear with spend,
   preventing post-treatment variables from stealing credit from paid channels.
3. Time-blocked forward-chaining out-of-sample CV: accepts a candidate only if it
   consistently reduces held-out KPI prediction error across time folds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from caliper.engines import MMMDataset

ScreenVerdict = Literal[
    "accept",
    "reject_no_gain",
    "reject_mediator_risk",
    "reject_collinear_with_spend",
    "reject_degenerate",
]


@dataclass(frozen=True)
class ControlScreenItem:
    name: str
    verdict: ScreenVerdict
    oos_rmse_baseline: float
    oos_rmse_candidate: float
    oos_gain_pct: float
    folds_improved: int
    n_folds: int
    max_spend_corr: float
    max_lagged_spend_corr: float
    most_correlated_channel: str | None
    reason: str


@dataclass(frozen=True)
class ControlScreenResult:
    accepted: list[str]
    rejected: list[str]
    items: list[ControlScreenItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rejected": self.rejected,
            "items": [asdict(i) for i in self.items],
        }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 4:
        return 0.0
    xv = x[mask] - np.mean(x[mask])
    yv = y[mask] - np.mean(y[mask])
    denom = float(np.linalg.norm(xv) * np.linalg.norm(yv))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(xv, yv) / denom)


def _broadcast_candidate(arr: np.ndarray, g: int, t: int) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        if a.shape[0] != t:
            raise ValueError(f"1D candidate length {a.shape[0]} != T={t}")
        return np.broadcast_to(a[None, :], (g, t)).copy()
    if a.shape == (g, t):
        return a.copy()
    raise ValueError(f"candidate shape {a.shape} does not match (G={g}, T={t})")


def _panel_design_matrix(
    g: int,
    t: int,
    spend: np.ndarray,
    extra_controls: list[np.ndarray],
) -> np.ndarray:
    """Build deterministic panel regression matrix (G*T, P) for fast OOS CV."""
    t_norm = np.linspace(-1.0, 1.0, t)
    cols: list[np.ndarray] = []

    # Geo fixed effects + per-geo linear trends
    for gi in range(g):
        fe = np.zeros((g, t), dtype=float)
        fe[gi, :] = 1.0
        cols.append(fe.ravel())
        tr = np.zeros((g, t), dtype=float)
        tr[gi, :] = t_norm
        cols.append(tr.ravel())

    # Low-frequency national Fourier seasonality (annual + semi-annual)
    idx = np.arange(t, dtype=float)
    for period in (52.0, 26.0):
        s = np.broadcast_to(np.sin(2.0 * np.pi * idx / period)[None, :], (g, t))
        c = np.broadcast_to(np.cos(2.0 * np.pi * idx / period)[None, :], (g, t))
        cols.append(s.ravel())
        cols.append(c.ravel())

    # Media spend (standardized per channel)
    for ci in range(spend.shape[2]):
        sp = spend[:, :, ci]
        sd = float(np.std(sp))
        cols.append(((sp - float(np.mean(sp))) / (sd if sd > 1e-12 else 1.0)).ravel())

    # Controls (standardized)
    for ctrl in extra_controls:
        sd = float(np.std(ctrl))
        cols.append(((ctrl - float(np.mean(ctrl))) / (sd if sd > 1e-12 else 1.0)).ravel())

    return np.column_stack(cols)


def _time_blocked_oos_rmse(
    kpi: np.ndarray,
    x_mat: np.ndarray,
    g: int,
    t: int,
    *,
    n_folds: int = 4,
    ridge_alpha: float = 1.0,
) -> list[float]:
    """Forward-chaining time-blocked OOS RMSE across `n_folds` future blocks."""
    y = kpi.ravel()
    min_train_t = max(8, t // 2)
    rem = t - min_train_t
    if rem < n_folds:
        n_folds = max(1, rem)
    fold_len = max(1, rem // n_folds)

    rmses: list[float] = []
    time_idx = np.tile(np.arange(t), g)

    for f in range(n_folds):
        split_t = min_train_t + f * fold_len
        end_t = min(t, split_t + fold_len) if f < n_folds - 1 else t
        if split_t >= end_t:
            continue
        tr_mask = time_idx < split_t
        te_mask = (time_idx >= split_t) & (time_idx < end_t)
        if tr_mask.sum() < 10 or te_mask.sum() < 2:
            continue

        x_tr, y_tr = x_mat[tr_mask], y[tr_mask]
        x_te, y_te = x_mat[te_mask], y[te_mask]
        p = x_tr.shape[1]
        # Do not penalize geo fixed effects (even indices 0, 2, ..., 2*g-2)
        pen = np.full(p, ridge_alpha, dtype=float)
        pen[0 : 2 * g : 2] = 1e-6
        gram = x_tr.T @ x_tr + np.diag(pen)
        rhs = x_tr.T @ y_tr
        coef = np.linalg.solve(gram, rhs)
        pred = x_te @ coef
        rmses.append(float(np.sqrt(np.mean((y_te - pred) ** 2))))

    return rmses


def screen_controls(
    data: MMMDataset,
    candidates: dict[str, np.ndarray] | None = None,
    *,
    mediator_corr_threshold: float = 0.65,
    collinear_corr_threshold: float = 0.90,
    min_oos_gain_pct: float = 0.005,
    n_folds: int = 4,
) -> ControlScreenResult:
    """Screen candidate control columns proactively without requiring an anomaly.

    If `candidates` is None, screens each existing column in `data.controls`
    (against a baseline without that column) to audit current controls.
    """
    g, t = data.kpi.shape
    existing_map: dict[str, np.ndarray] = {}
    if data.controls is not None and data.controls.shape[2] > 0:
        for i, name in enumerate(data.control_names):
            existing_map[name] = np.asarray(data.controls[:, :, i], dtype=float)

    if candidates is None:
        to_screen = dict(existing_map)
        audit_existing = True
    else:
        to_screen = {k: _broadcast_candidate(v, g, t) for k, v in candidates.items()}
        audit_existing = False

    accepted: list[str] = []
    rejected: list[str] = []
    items: list[ControlScreenItem] = []

    for name, arr in to_screen.items():
        if not np.all(np.isfinite(arr)) or float(np.std(arr)) <= 1e-12:
            rejected.append(name)
            items.append(
                ControlScreenItem(
                    name=name,
                    verdict="reject_degenerate",
                    oos_rmse_baseline=0.0,
                    oos_rmse_candidate=0.0,
                    oos_gain_pct=0.0,
                    folds_improved=0,
                    n_folds=n_folds,
                    max_spend_corr=0.0,
                    max_lagged_spend_corr=0.0,
                    most_correlated_channel=None,
                    reason="Column is constant or contains non-finite values.",
                )
            )
            continue

        # 1. Mediator / spend-collinearity guard
        max_c0 = 0.0
        max_lag1 = 0.0
        max_lead1 = 0.0
        top_ch: str | None = None
        for ci, ch in enumerate(data.channels):
            sp = data.spend[:, :, ci]
            c0 = abs(_safe_corr(sp, arr))
            c_lag1 = abs(_safe_corr(sp[:, :-1], arr[:, 1:])) if t > 2 else 0.0
            c_lead1 = abs(_safe_corr(sp[:, 1:], arr[:, :-1])) if t > 2 else 0.0
            if max(c0, c_lag1) > max(max_c0, max_lag1):
                top_ch = ch
            if c0 > max_c0:
                max_c0 = c0
            if c_lag1 > max_lag1:
                max_lag1 = c_lag1
            if c_lead1 > max_lead1:
                max_lead1 = c_lead1

        # Build baseline controls (excluding `name` if auditing existing controls)
        base_ctrls = [v for k, v in existing_map.items() if not (audit_existing and k == name)]
        x_base = _panel_design_matrix(g, t, data.spend, base_ctrls)
        x_cand = _panel_design_matrix(g, t, data.spend, [*base_ctrls, arr])

        base_rmses = _time_blocked_oos_rmse(data.kpi, x_base, g, t, n_folds=n_folds)
        cand_rmses = _time_blocked_oos_rmse(data.kpi, x_cand, g, t, n_folds=n_folds)
        mean_base = float(np.mean(base_rmses))
        mean_cand = float(np.mean(cand_rmses))
        gain_pct = (mean_base - mean_cand) / max(mean_base, 1e-12)
        folds_imp = sum(1 for b, c in zip(base_rmses, cand_rmses, strict=True) if c < b)
        actual_folds = len(base_rmses)

        # Gate decisions
        if max_lag1 >= mediator_corr_threshold and max_lag1 > max_lead1 + 0.05:
            verdict: ScreenVerdict = "reject_mediator_risk"
            reason = (
                f"Rejected as likely post-treatment mediator: lagged spend on '{top_ch}' "
                f"predicts '{name}' (lag-1 r={max_lag1:.2f} vs lead-1 r={max_lead1:.2f}). "
                "Adding a downstream mediator steals credit from paid media."
            )
            rejected.append(name)
        elif max_c0 >= collinear_corr_threshold:
            verdict = "reject_collinear_with_spend"
            reason = (
                f"Rejected: nearly collinear with '{top_ch}' spend (r={max_c0:.2f}). "
                "Cannot separate from media spend without a geo experiment."
            )
            rejected.append(name)
        elif gain_pct >= min_oos_gain_pct and folds_imp >= max(1, (actual_folds + 1) // 2):
            verdict = "accept"
            reason = (
                f"Accepted: reduced out-of-sample KPI RMSE by {gain_pct:.2%} across "
                f"{folds_imp}/{actual_folds} time folds with low spend leakage (max r={max_c0:.2f})."
            )
            accepted.append(name)
        else:
            verdict = "reject_no_gain"
            reason = (
                f"Rejected: out-of-sample RMSE change {gain_pct:+.2%} "
                f"({folds_imp}/{actual_folds} folds improved) did not clear the "
                f"+{min_oos_gain_pct:.2%} threshold."
            )
            rejected.append(name)

        items.append(
            ControlScreenItem(
                name=name,
                verdict=verdict,
                oos_rmse_baseline=round(mean_base, 3),
                oos_rmse_candidate=round(mean_cand, 3),
                oos_gain_pct=round(gain_pct, 5),
                folds_improved=folds_imp,
                n_folds=actual_folds,
                max_spend_corr=round(max_c0, 4),
                max_lagged_spend_corr=round(max_lag1, 4),
                most_correlated_channel=top_ch,
                reason=reason,
            )
        )

    return ControlScreenResult(accepted=accepted, rejected=rejected, items=items)

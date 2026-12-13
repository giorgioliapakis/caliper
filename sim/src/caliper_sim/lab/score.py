"""Scoring an arm's channel estimates against a world's truth, and pooling tests (D215).

An *arm* is one way of producing per-channel estimates: `{channel: {roi, roi_lo,
roi_hi, mroi, mroi_lo, mroi_hi}}` (intervals 90%, None when the arm has none).
Truth is `{channel: {roi, mroi}}` in revenue per unit of spend. Break-even is an
ROI (or mROI) of 1.

Metrics per world (each is None when it can't be computed):
- `roi_ape`: median over channels of |estimate - truth| / truth;
- `roi_close`: share of channels within `close` (25%) of the truth;
- `roi_coverage`, `mroi_coverage`: share of channels whose 90% interval holds the truth;
- `ready`, `ready_wrong`: channels whose ROI interval excludes break-even
  ("decision-ready", D191), and how many of those are on the wrong side of it
  (false confidence);
- `direction`: share of channels where the estimated mROI is on the right side of
  break-even (would the budget move up or down the right way);
- `move_correct`: moving budget from the channel with the lowest estimated mROI to
  the one with the highest really gains (true mROI of the destination is higher);
- `move_regret`: true mROI gap of the best possible move minus that of the chosen
  move (revenue per unit of spend moved; 0 when the move is the best one);
- `rank_spearman`: rank correlation of estimated and true ROI (3+ channels);
- `top_correct`: the highest estimated ROI is the highest true ROI.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

Arm = dict[str, dict[str, float | None]]
Truth = dict[str, dict[str, float]]

BREAK_EVEN = 1.0
METRICS = (
    "roi_ape",
    "roi_close",
    "roi_coverage",
    "mroi_coverage",
    "ready",
    "ready_wrong",
    "direction",
    "move_correct",
    "move_regret",
    "rank_spearman",
    "top_correct",
)


def _ok(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def _ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    # average ties
    for v in np.unique(a):
        idx = np.flatnonzero(a == v)
        if len(idx) > 1:
            r[idx] = r[idx].mean()
    return r


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = _ranks(np.asarray(x, float)), _ranks(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def score(arm: Arm, truth: Truth, close: float = 0.25) -> dict[str, float | None]:
    chans = [
        c
        for c in truth
        if c in arm and _ok(arm[c].get("roi")) and _ok(truth[c]["roi"]) and truth[c]["roi"] > 0
    ]
    out: dict[str, float | None] = dict.fromkeys(METRICS)
    out["n_channels"] = len(chans)
    if not chans:
        return out
    est = np.array([arm[c]["roi"] for c in chans], float)
    tru = np.array([truth[c]["roi"] for c in chans], float)
    ape = np.abs(est - tru) / tru
    out["roi_ape"] = float(np.median(ape))
    out["roi_close"] = float(np.mean(ape <= close))
    cov, ready, wrong = [], 0, 0
    for c in chans:
        lo, hi, t = arm[c].get("roi_lo"), arm[c].get("roi_hi"), truth[c]["roi"]
        if _ok(lo) and _ok(hi):
            cov.append(lo <= t <= hi)
            if lo > BREAK_EVEN or hi < BREAK_EVEN:
                ready += 1
                if (lo > BREAK_EVEN and t < BREAK_EVEN) or (hi < BREAK_EVEN and t > BREAK_EVEN):
                    wrong += 1
    if cov:
        out["roi_coverage"] = float(np.mean(cov))
        out["ready"] = float(ready)
        out["ready_wrong"] = float(wrong)
    mcov = []
    for c in chans:
        lo, hi, t = arm[c].get("mroi_lo"), arm[c].get("mroi_hi"), truth[c].get("mroi")
        if _ok(lo) and _ok(hi) and _ok(t):
            mcov.append(lo <= t <= hi)
    if mcov:
        out["mroi_coverage"] = float(np.mean(mcov))
    # decisions on mROI where the arm has it, else ROI
    m_est, m_tru = [], []
    for c in chans:
        e = arm[c].get("mroi")
        e = e if _ok(e) else arm[c]["roi"]
        t = truth[c].get("mroi")
        if _ok(t):
            m_est.append(e)
            m_tru.append(t)
    if m_est:
        me, mt = np.array(m_est), np.array(m_tru)
        out["direction"] = float(np.mean((me > BREAK_EVEN) == (mt > BREAK_EVEN)))
        if len(me) >= 2:
            to, frm = int(np.argmax(me)), int(np.argmin(me))
            if to != frm:
                out["move_correct"] = float(mt[to] > mt[frm])
                out["move_regret"] = float((mt.max() - mt.min()) - (mt[to] - mt[frm]))
    out["rank_spearman"] = spearman(list(est), list(tru))
    if len(chans) >= 2:
        out["top_correct"] = float(int(np.argmax(est)) == int(np.argmax(tru)))
    return out


# --- arms from draws --------------------------------------------------------------


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    xs, ws = x[order], w[order]
    cw = np.cumsum(ws) - 0.5 * ws
    cw /= ws.sum()
    return float(np.interp(q, cw, xs))


def arm_from_draws(
    channels: list[str], roi: np.ndarray, mroi: np.ndarray, w: np.ndarray | None = None
) -> Arm:
    """(S, C) draws (optionally weighted) -> mean and 90% interval per channel."""
    s = roi.shape[0]
    w = np.full(s, 1.0 / s) if w is None else w / w.sum()
    out: Arm = {}
    for j, c in enumerate(channels):
        r, m = roi[:, j], mroi[:, j]
        out[c] = {
            "roi": float(np.sum(w * r)),
            "roi_lo": wquantile(r, w, 0.05),
            "roi_hi": wquantile(r, w, 0.95),
            "roi_sd": float(math.sqrt(max(np.sum(w * (r - np.sum(w * r)) ** 2), 0.0))),
            "mroi": float(np.sum(w * m)),
            "mroi_lo": wquantile(m, w, 0.05),
            "mroi_hi": wquantile(m, w, 0.95),
        }
    return out


def pooled(
    channels: list[str],
    roi: np.ndarray,
    mroi: np.ndarray,
    tests: list[tuple[str, float, float]],
    min_ess: float,
) -> tuple[Arm, dict[str, Any]]:
    """The MMM posterior updated by test results, treating each test's iROAS as a
    Gaussian measurement of its channel's ROI with the readout's standard error
    (Bayes by importance reweighting of the joint draws, so untested channels move
    with their posterior correlation to tested ones). When fewer than `min_ess`
    effective draws remain (a test far from the posterior), the tested channels get
    a Gaussian combination instead and the others keep the MMM posterior."""
    tests = [(c, e, s) for c, e, s in tests if c in channels and _ok(e) and _ok(s) and s > 0]
    if not tests:
        return arm_from_draws(channels, roi, mroi), {"tests_used": 0, "method": "none"}
    logw = np.zeros(roi.shape[0])
    for c, e, s in tests:
        j = channels.index(c)
        logw += -0.5 * ((e - roi[:, j]) / s) ** 2
    w = np.exp(logw - logw.max())
    w /= w.sum()
    ess = float(1.0 / np.sum(w**2))
    if ess >= min_ess:
        return arm_from_draws(channels, roi, mroi, w), {
            "tests_used": len(tests),
            "method": "reweight",
            "ess": ess,
        }
    base = arm_from_draws(channels, roi, mroi)
    for c, e, s in tests:
        j = channels.index(c)
        m, v = float(roi[:, j].mean()), float(roi[:, j].std())
        if v <= 0:
            continue
        prec = 1 / v**2 + 1 / s**2
        mean = (m / v**2 + e / s**2) / prec
        sd = math.sqrt(1 / prec)
        f = mean / m if m != 0 else 1.0
        b = base[c]
        b.update(
            roi=mean,
            roi_lo=mean - 1.6448536269514722 * sd,
            roi_hi=mean + 1.6448536269514722 * sd,
            roi_sd=sd,
            mroi=b["mroi"] * f,
            mroi_lo=b["mroi_lo"] * f if f >= 0 else b["mroi_hi"] * f,
            mroi_hi=b["mroi_hi"] * f if f >= 0 else b["mroi_lo"] * f,
        )
    return base, {"tests_used": len(tests), "method": "gaussian", "ess": ess}


def override(base: Arm, tests: list[tuple[str, float, float | None, float | None]]) -> Arm:
    """Common practice: a significant test's iROAS replaces the model's ROI for its
    channel (with the test's interval); mROI is scaled by the same factor."""
    out = {c: dict(v) for c, v in base.items()}
    for c, e, lo, hi in tests:
        if c not in out or not _ok(e):
            continue
        b = out[c]
        f = e / b["roi"] if _ok(b.get("roi")) and b["roi"] != 0 else None
        b.update(roi=e, roi_lo=lo, roi_hi=hi)
        if f is not None and f >= 0 and _ok(b.get("mroi")):
            b.update(mroi=b["mroi"] * f, mroi_lo=b["mroi_lo"] * f, mroi_hi=b["mroi_hi"] * f)
    return out

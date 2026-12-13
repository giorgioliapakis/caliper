"""Rescoring stored records against corrected truth, without refitting (D225).

The first eval run scored the estimand's marginal ROI with the generator's mROI,
which is +1% of spend over the whole simulated span (the history plus the test
months), not over the history the model saw. `upgrade()` regenerates the world
(no fit), recomputes that mROI over the history window by finite difference, and
rescores every arm whose estimates the record lets us rebuild exactly:

- `screen` and `mmm`: stored in the record;
- `override`: the model's estimates with each significant test's readout put in;
- `pooled` / `pooled_sig` when pooling used the Gaussian combination (or had no test):
  rebuilt from the model's per-channel mean and standard deviation, as `score.pooled`
  does.

Pooling by reweighting the posterior draws can't be rebuilt (the draws aren't
stored; new records keep every arm's estimates, so this won't recur). For those
rows the ROI metrics are kept only where the ROI truth didn't move (it is computed
from the same history either way), and the metrics that use mROI are dropped. So
that the pooled arms' decision metrics aren't averaged over a biased subset of
worlds, upgraded records drop them for `pooled` and `pooled_sig` everywhere.
"""

from __future__ import annotations

import math
from typing import Any

from caliper_sim.lab import experiments, score
from caliper_sim.lab.grid import WorldTask
from caliper_sim.lab.loop import TRUTH_WINDOW, _history, _scores, _tested_errors, truth_for
from caliper_sim.lab.settings import Settings

#: Metrics that depend on mROI truth (the rest depend on ROI truth only).
MROI_METRICS = ("mroi_coverage", "direction", "move_correct", "move_regret")
#: A stored ROI metric is kept when every channel's ROI truth moved by less than this.
ROI_TOLERANCE = 1e-6
Z90 = 1.6448536269514722


def gaussian_pooled(base: score.Arm, tests: list[tuple[str, float, float]]) -> score.Arm:
    """`score.pooled`'s Gaussian combination, from the model's per-channel mean and sd."""
    out = {c: dict(v) for c, v in base.items()}
    for c, e, s in tests:
        if c not in out or not (score._ok(e) and score._ok(s) and s > 0):
            continue
        b = out[c]
        m, v = float(b["roi"]), float(b.get("roi_sd") or 0.0)
        if v <= 0:
            continue
        prec = 1 / v**2 + 1 / s**2
        mean = (m / v**2 + e / s**2) / prec
        sd = math.sqrt(1 / prec)
        f = mean / m if m != 0 else 1.0
        b.update(
            roi=mean,
            roi_lo=mean - Z90 * sd,
            roi_hi=mean + Z90 * sd,
            roi_sd=sd,
            mroi=b["mroi"] * f,
            mroi_lo=b["mroi_lo"] * f if f >= 0 else b["mroi_hi"] * f,
            mroi_hi=b["mroi_hi"] * f if f >= 0 else b["mroi_lo"] * f,
        )
    return out


def _roi_moved(old: dict, new: dict) -> bool:
    for c, t in new.items():
        o = (old.get(c) or {}).get("roi")
        if o is None or abs(o - t["roi"]) > ROI_TOLERANCE * max(abs(t["roi"]), 1e-12):
            return True
    return set(old) != set(new)


def upgrade(rec: dict[str, Any], s: Settings) -> dict[str, Any]:
    """The record rescored against the history-window truth (unchanged if it already is)."""
    if rec.get("truth_window") == TRUTH_WINDOW or "programmes" not in rec:
        return rec
    from caliper_sim.worlds import simulate

    task = WorldTask(**rec["task"])
    cfg = task.config()
    full = simulate(cfg.model_copy(update={"n_days": cfg.n_days + experiments.future_days(s)}))
    truth = truth_for(
        _history(full, cfg.n_days),
        full,
        cfg.n_days,
        (rec.get("world") or {}).get("revenue_per_kpi"),
    )
    moved = {k: _roi_moved(rec["truth"][k], truth[k]) for k in ("business", "estimand")}
    base = rec.get("arms") or {}
    mmm = base.get("mmm")
    n_dropped = 0
    programmes = {}
    for pid, p in rec["programmes"].items():
        p = {**p, "scores": dict(p["scores"])}
        for name, arm in base.items():
            p["scores"][name] = _scores(arm, truth, s)
        if mmm is not None and p.get("n_planned"):
            ran = [rec["tests"][tid] for tid in p["tests"] if rec["tests"][tid].get("ran")]
            ran = [(r["channel"], experiments.primary(r)[1]) for r in ran]
            ran = [(c, m) for c, m in ran if m is not None]
            oa = score.override(
                mmm,
                [(c, m["iroas"], m["ci_low"], m["ci_high"]) for c, m in ran if m["significant"]],
            )
            p["scores"]["override"] = _scores(oa, truth, s)
            tested = [c for c, _ in ran]
            te = dict(p.get("tested_error") or {})
            te["override"] = _tested_errors(mmm, oa, truth, tested)
            for name, used in (
                ("pooled", [(c, m["iroas"], m["se"]) for c, m in ran]),
                ("pooled_sig", [(c, m["iroas"], m["se"]) for c, m in ran if m["significant"]]),
            ):
                method = (p.get(f"{name}_info") or {}).get("method")
                old = p["scores"].get(name) or {}
                if method in ("gaussian", "none"):
                    arm = gaussian_pooled(mmm, used) if method == "gaussian" else mmm
                    new = _scores(arm, truth, s)
                    te[name] = _tested_errors(mmm, arm, truth, tested)
                else:  # reweighted draws: not rebuildable
                    new = {}
                    for k, m in old.items():
                        new[k] = (
                            {**dict.fromkeys(m), "n_channels": m.get("n_channels")}
                            if moved[k]
                            else dict(m)
                        )
                    te[name] = None
                    n_dropped += 1
                for k, m in new.items():
                    new[k] = {**m, **dict.fromkeys(MROI_METRICS)}
                p["scores"][name] = new
            p["tested_error"] = te
        programmes[pid] = p
    out = {**rec, "truth": truth, "programmes": programmes, "truth_window": TRUTH_WINDOW}
    out["rescored"] = {
        "from": "stored estimates; truth regenerated over the history (D225)",
        "roi_truth_moved": moved,
        "pooled_rows_not_rebuildable": n_dropped,
        "pooled_mroi_metrics": "dropped",
    }
    return out

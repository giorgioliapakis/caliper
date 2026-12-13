"""When a claim is decision-ready: the one definition the API, MCP, CLI, app and skills
use (D191).

A claim (e.g. "Meta's return on ad spend is 1.9, 90% interval 1.2 to 2.7") is
**decision-ready** when both hold:

1. **The fit converged** (`diagnostics.converged`: R-hat below 1.01, bulk and tail ESS
   at least 400, no divergences, every parameter checkable). An unconverged fit's
   interval isn't a real interval yet.
2. **The interval is narrow enough to act on:** the whole 90% interval sits on one side
   of the line the decision turns on, so the decision doesn't hinge on where in the
   interval the truth is. For ROI and marginal ROI that line is break-even, 1.0 (a
   dollar in returns more, or less, than a dollar); for a contribution or a change in
   the KPI it is zero. This is the rule the app's interval bars and impact summary
   already drew (green only when the interval clears the reference line).

**Which interval (D309).** For ROI and marginal ROI the rule is applied to the
*calibrated* 90% interval (interval calibration, D300-D308), the one that held the truth
about 90% of the time on simulated brands; the model's own posterior interval is still
shown, labelled as such, and `raw_decision_ready` says whether it alone would clear the
line. Without a calibrated interval (no table, an interval that isn't 90%) an ROI claim
isn't decision-ready. Contributions and KPI changes aren't calibrated, so they keep
the rule on their own interval. The owner decided this on 2026-10-23, conditional on
cover-2 passing its fresh eval (D308).

The **trust grade** is a separate field (`Answer.trust_grade`): how far the claim held
up against tests and checks (spec ensembles, synthetic worlds, rolling refits,
experiments). The trust report sets it (`caliper trust run`, D500-D510); until one has
run on a fit its grades are None, "not graded yet". Decision-ready never depends on it
(D58).
"""

from __future__ import annotations

#: The line each metric's decision turns on.
REFERENCE = {"roi": 1.0, "mroi": 1.0, "contribution": 0.0, "kpi_delta": 0.0}
#: The interval the rule is defined on. A narrower one (say 80%) clears the line more
#: easily, so it can't make a claim decision-ready; a wider one that clears it, can.
MIN_CI_LEVEL = 0.9
TOL = 1e-9


def _level_text(ci_level: float | None) -> str:
    level = MIN_CI_LEVEL if ci_level is None else ci_level
    return f"{level * 100:g}% interval"


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:,.0f}"


def decision_ready(
    metric: str,
    ci_low: float | None,
    ci_high: float | None,
    converged: bool | None,
    ci_level: float | None = MIN_CI_LEVEL,
) -> bool:
    """True when the fit converged and an interval of at least 90% clears the metric's
    reference line. `ci_level` None means unknown, and is read as 90% (older rows)."""
    ref = REFERENCE.get(metric)
    if not converged or ref is None or ci_low is None or ci_high is None:
        return False
    if ci_level is not None and ci_level < MIN_CI_LEVEL - TOL:
        return False
    return ci_low > ref or ci_high < ref


def reason(
    metric: str,
    ci_low: float | None,
    ci_high: float | None,
    converged: bool | None,
    ci_level: float | None = MIN_CI_LEVEL,
) -> str:
    """Why a claim is or isn't decision-ready, in one plain sentence, naming the interval's
    real level."""
    ref = REFERENCE.get(metric)
    ci_text = _level_text(ci_level)
    if ref is None:
        return f"{metric} isn't a claim Caliper flags as decision-ready."
    if ci_low is None or ci_high is None:
        return "Not decision-ready: there's no interval to act on."
    if not converged:
        return "Not decision-ready: the fit didn't converge, so its interval isn't reliable yet."
    line = "break-even (1.0)" if ref == 1.0 else "zero"
    span = f"{_fmt(ci_low)} to {_fmt(ci_high)}"
    if ci_level is not None and ci_level < MIN_CI_LEVEL - TOL:
        return (
            f"Not decision-ready: this is a {ci_text} ({span}); the rule needs a 90% "
            "interval, which is wider."
        )
    if ci_low > ref:
        return (
            f"Decision-ready: the fit converged and the whole {ci_text} ({span}) is above {line}."
        )
    if ci_high < ref:
        return (
            f"Decision-ready: the fit converged and the whole {ci_text} ({span}) is below {line}."
        )
    return (
        f"Not decision-ready: the {ci_text} ({span}) spans {line}, so the data can't yet say "
        "which side the truth is on."
    )


#: Metrics whose decision-ready flag uses the calibrated interval (D309).
CALIBRATED = ("roi", "mroi")
#: The interval decision-ready is read from for CALIBRATED metrics: "calibrated" (D309)
#: or "raw" (D191 as first written).
DECISION_INTERVAL = "calibrated"
NO_CALIBRATED = (
    "Not decision-ready: there's no calibrated interval for this estimate (no calibration "
    "table, or the model's interval isn't a 90% one), and the model's own interval alone "
    "has held the truth far less than 90% of the time (D309)."
)


def ruling(
    metric: str,
    ci_low: float | None,
    ci_high: float | None,
    converged: bool | None,
    ci_level: float | None,
    calibrated: dict | None,
) -> dict:
    """Decision-ready for one estimate, from the interval D309 says to use: `ready`,
    `reason`, `interval` ("calibrated" or "raw") and `raw_ready` (whether the model's own
    interval alone clears the line)."""
    raw = decision_ready(metric, ci_low, ci_high, converged, ci_level)
    if metric in CALIBRATED and DECISION_INTERVAL == "calibrated":
        if calibrated is None:
            # the model's own interval already says why when it doesn't clear the line
            why = NO_CALIBRATED if raw else reason(metric, ci_low, ci_high, converged, ci_level)
            return {"ready": False, "reason": why, "interval": "calibrated", "raw_ready": raw}
        return {
            "ready": bool(calibrated["decision_ready"]),
            "reason": calibrated["decision_ready_reason"],
            "interval": "calibrated",
            "raw_ready": raw,
        }
    return {
        "ready": raw,
        "reason": reason(metric, ci_low, ci_high, converged, ci_level),
        "interval": "raw",
        "raw_ready": raw,
    }


__all__ = [
    "CALIBRATED",
    "DECISION_INTERVAL",
    "MIN_CI_LEVEL",
    "REFERENCE",
    "decision_ready",
    "reason",
    "ruling",
]

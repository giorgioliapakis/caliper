"""A-D grades from the trust report's checks (D503-D504).

Deterministic, and every number in it was fixed on dev worlds before the eval set was run:

- Each metric is a risk: higher means the claim is more likely to be off. A metric is
  *graded* only if, on dev worlds, it tracked the truth: the 95% bootstrap interval (over
  worlds) of its Spearman correlation with the claim's |log error| is above zero.
- Each graded metric has two thresholds, the 50th and 85th percentiles of its risk over
  dev claims: above the first is a caution (1 point), above the second a fail (2
  points). A metric that couldn't be computed is a caution (1 point) or neutral (0),
  the table's `missing` policy, chosen on dev.
- The grade is from the claim's points: at most the dev claims' 25th percentile of points
  is A, at most the median B, at most the 75th percentile C, else D.
- A geo test on the channel that disagrees with the model (|z| > 1.96) makes it D.

The table (`grading.json`) records the thresholds, the cut-offs, the metrics kept and the
dev evidence; `bench/trust/trust.py select` writes it from the dev records.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

GRADING_PATH = Path(__file__).with_name("grading.json")
#: A test that disagrees beyond this |z| caps the claim at D (fixed, not tuned: D503).
TEST_DISAGREES_Z = 1.96
GRADES = ("A", "B", "C", "D")
#: Metrics measured as |log| moves, shown as factors.
LOG_UNITS = ("ensemble_spread", "cell_error", "roi_drift", "region_shift", "week_shift")


def _x(v: float) -> str:
    """A log-scale move as a factor: 0.69 -> "2.0x"."""
    return f"{math.exp(v):.1f}x"


@dataclass(frozen=True)
class Metric:
    name: str
    component: str
    #: +1: a higher value is riskier; -1: a lower value is
    sign: int
    #: what it found, as a phrase that completes "Graded C: ..." (a concern) and one that
    #: describes it when fine
    concern: str
    fine: str
    unavailable: str

    def risk(self, value: float | None) -> float | None:
        if value is None or not math.isfinite(value):
            return None
        return self.sign * float(value)

    def say(self, value: float | None, status: str) -> str:
        if status == "unavailable" or value is None:
            return self.unavailable
        x = _x(value) if self.name in LOG_UNITS else ""
        return (self.concern if status in ("caution", "fail") else self.fine).format(v=value, x=x)


#: Every metric the report measures (D502). The grading keeps the ones that tracked the
#: truth on dev worlds (D503).
METRICS: tuple[Metric, ...] = (
    Metric(
        "ensemble_spread",
        "robustness",
        1,
        "its estimate moves by up to {x} across other reasonable model specs",
        "it moves by at most {x} across other reasonable model specs",
        "it couldn't be refitted under other specs",
    ),
    Metric(
        "ensemble_sides",
        "robustness",
        1,
        "another reasonable spec puts it on the other side of break-even",
        "every reasonable spec puts it on the same side of break-even",
        "it couldn't be refitted under other specs",
    ),
    Metric(
        "cell_error",
        "recoverability",
        1,
        "on simulated brands like this one, ROI estimates were off by {x} at the median",
        "on simulated brands like this one, ROI estimates were off by {x} at the median",
        "there is no simulated evidence for brands like this one",
    ),
    Metric(
        "demand_following",
        "recoverability",
        1,
        "its spend moves with demand (r = {v:.2f}), which the model can mistake for its effect",
        "its spend doesn't simply follow demand (r = {v:.2f})",
        "whether its spend follows demand couldn't be checked",
    ),
    Metric(
        "detectability",
        "recoverability",
        -1,
        "its likely effect is small next to the KPI's week-to-week noise ({v:.2f})",
        "its likely effect stands out from the KPI's noise ({v:.2f})",
        "its effect size against the KPI's noise couldn't be checked",
    ),
    Metric(
        "variation",
        "recoverability",
        -1,
        "its weekly spend varies little ({v:.0%}), so the data say little about it",
        "its weekly spend varies enough to learn from ({v:.0%})",
        "how much its spend varies couldn't be checked",
    ),
    Metric(
        "vif",
        "influence",
        1,
        "its spend is tangled with other channels' (VIF {v:.1f})",
        "its spend is separable from other channels' (VIF {v:.1f})",
        "how tangled it is with other channels couldn't be checked",
    ),
    Metric(
        "lockstep",
        "influence",
        1,
        "its spend moves almost in step with another channel's (r = {v:.2f})",
        "its spend doesn't move in step with another channel's (r = {v:.2f})",
        "whether it moves in step with another channel couldn't be checked",
    ),
    Metric(
        "forecast_ratio",
        "backtest",
        1,
        "the model forecast held-out weeks {v:.1f} times as badly as a simple seasonal baseline",
        "the model forecast held-out weeks {v:.1f} times as badly as a simple seasonal baseline",
        "there wasn't enough history to backtest the model",
    ),
    Metric(
        "roi_drift",
        "backtest",
        1,
        "refitting without the latest weeks moves it by {x}",
        "refitting without the latest weeks moves it by at most {x}",
        "there wasn't enough history to refit without the latest weeks",
    ),
    Metric(
        "region_shift",
        "influence",
        1,
        "leaving out the largest region moves it by {x}",
        "leaving out the largest region moves it by {x}",
        "there are too few regions to leave one out",
    ),
    Metric(
        "week_shift",
        "influence",
        1,
        "a single week moves it by {x}",
        "no single week moves it by more than {x}",
        "single weeks' influence couldn't be checked",
    ),
    Metric(
        "influential_weeks",
        "influence",
        1,
        "{v:.0%} of weeks are too influential for the quick leave-one-out check",
        "{v:.0%} of weeks are too influential for the quick leave-one-out check",
        "single weeks' influence couldn't be checked",
    ),
)
BY_NAME = {m.name: m for m in METRICS}


@cache
def load(path: Path = GRADING_PATH) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def status_of(risk: float | None, th: dict, missing: str = "caution") -> tuple[str, int]:
    """A graded metric's status and points. An uncomputable one is a caution (1 point)
    or, under the table's "neutral" missing policy (D503), costs nothing."""
    if risk is None:
        return "unavailable", (0 if missing == "neutral" else 1)
    if risk > th["fail"]:
        return "fail", 2
    if risk > th["caution"]:
        return "caution", 1
    return "pass", 0


def points_to_grade(points: int, cutoffs: dict) -> str:
    for g in ("A", "B", "C"):
        if points <= cutoffs[g]:
            return g
    return "D"


def grade(
    values: dict[str, float | None], table: dict | None, test_z: float | None = None
) -> dict[str, Any]:
    """The claim's checks, points, grade and one-sentence reason. `values` are the raw
    metric values (`METRICS`); with no table every check is shown and nothing graded."""
    kept = (table or {}).get("thresholds", {})
    checks = []
    for m in METRICS:
        v = values.get(m.name)
        th = kept.get(m.name)
        if th is not None:
            st, pts = status_of(m.risk(v), th, (table or {}).get("missing", "caution"))
        else:
            st, pts = ("unavailable", 0) if m.risk(v) is None else ("pass", 0)
        checks.append(
            {
                "name": m.name,
                "component": m.component,
                "value": None if v is None or not math.isfinite(v) else float(v),
                "status": st,
                "points": pts if th is not None else 0,
                "graded": th is not None,
                "text": m.say(v, st if th is not None else "pass"),
            }
        )
    disagree = test_z is not None and test_z > TEST_DISAGREES_Z
    if test_z is not None:
        checks.append(
            {
                "name": "test_agreement",
                "component": "agreement",
                "value": float(test_z),
                "status": "fail" if disagree else "pass",
                "points": 0,
                "graded": True,
                "text": (
                    f"a geo test on this channel disagrees with the model (z = {test_z:.1f})"
                    if disagree
                    else f"a geo test on this channel agrees with the model (z = {test_z:.1f})"
                ),
            }
        )
    if table is None:
        return {
            "grade": None,
            "points": None,
            "grade_reason": "Not graded: no grading table is installed.",
            "checks": checks,
        }
    pts = sum(c["points"] for c in checks if c["graded"])
    g = points_to_grade(pts, table["cutoffs"])
    worst = sorted(
        (c for c in checks if c["graded"] and c["points"] > 0),
        key=lambda c: (-c["points"], [m.name for m in METRICS].index(c["name"])),
    )
    if disagree:
        g = "D"
        reason = f"Graded D: {next(c['text'] for c in checks if c['name'] == 'test_agreement')}."
    elif not worst:
        reason = f"Graded {g}: every graded check held up."
    else:
        top = [c["text"] for c in worst[:2]]
        reason = f"Graded {g}: " + (" and ".join(top) if len(top) == 2 else top[0]) + "."
    return {"grade": g, "points": pts, "grade_reason": reason, "checks": checks}


__all__ = ["BY_NAME", "GRADES", "GRADING_PATH", "METRICS", "TEST_DISAGREES_Z", "grade", "load"]

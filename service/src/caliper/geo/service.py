"""Design and readout entry points, and method agreement."""

from __future__ import annotations

import itertools
import math

import pandas as pd

from caliper.contracts.geo import (
    GeoAgreement,
    GeoDesignRequest,
    GeoDesignSet,
    GeoMethod,
    GeoMethodReadout,
    GeoReadout,
    GeoReadoutRequest,
)
from caliper.geo.engines import GeoEngine, get_engine


def design(
    frame: pd.DataFrame, request: GeoDesignRequest, engine: GeoEngine | str = "caliper"
) -> GeoDesignSet:
    """Search for the designs with the smallest minimum detectable effect."""
    return get_engine(engine).design(frame, request)


def readout(
    frame: pd.DataFrame, request: GeoReadoutRequest, engine: GeoEngine | str = "caliper"
) -> GeoReadout:
    """Read a finished test out with every requested method."""
    return get_engine(engine).readout(frame, request)


def _lift(m: GeoMethodReadout):
    for e in m.effects:
        if e.metric == "lift":
            return e
    return None


def _conclusion(lo: float | None, hi: float | None) -> str:
    if lo is not None and lo > 0:
        return "positive"
    if hi is not None and hi < 0:
        return "negative"
    return "inconclusive"


def _bounds(e) -> tuple[float, float]:
    return (
        -math.inf if e.ci_low is None else e.ci_low,
        math.inf if e.ci_high is None else e.ci_high,
    )


def _has_interval(e, one_sided: bool) -> bool:
    """Was an interval computed? A missing lower bound means it wasn't (the
    engines turn a NaN bound into None); a missing upper bound is only
    legitimate for a one-sided test, where it is unbounded."""
    return e.ci_low is not None and (one_sided or e.ci_high is not None)


def agreement(methods: list[GeoMethodReadout], one_sided: bool = False) -> GeoAgreement | None:
    """Do the methods tell the same story about the lift?

    They agree when every two methods' intervals overlap and no two reach
    opposite conclusions (one interval entirely above zero, another entirely
    below). They are also "close" when each estimate lies inside every other
    method's interval. A method that could only use some of the treatment
    geos is left out: its lift covers a different set of geos. So is a method
    whose interval could not be computed: with no interval it would overlap
    everything and look like agreement.
    """
    lifts = [(m.method, _lift(m)) for m in methods if m.covers_all_treatment_geos]
    lifts = [
        (name, e)
        for name, e in lifts
        if e is not None and math.isfinite(e.estimate) and _has_interval(e, one_sided)
    ]
    if len(lifts) < 2:
        return None
    overlap = all(
        max(_bounds(a)[0], _bounds(b)[0]) <= min(_bounds(a)[1], _bounds(b)[1])
        for (_, a), (_, b) in itertools.combinations(lifts, 2)
    )
    close = all(
        _bounds(b)[0] <= a.estimate <= _bounds(b)[1]
        for (_, a), (_, b) in itertools.permutations(lifts, 2)
    )
    conclusions = {name: _conclusion(e.ci_low, e.ci_high) for name, e in lifts}
    opposite = {"positive", "negative"} <= set(conclusions.values())
    ref = dict(lifts).get(GeoMethod.TBR, lifts[0][1])
    half = None
    if ref.ci_low is not None and ref.ci_high is not None:
        half = (ref.ci_high - ref.ci_low) / 2
    elif ref.ci_low is not None:
        half = ref.estimate - ref.ci_low
    elif ref.ci_high is not None:
        half = ref.ci_high - ref.estimate
    gap = max(abs(a.estimate - b.estimate) for (_, a), (_, b) in itertools.combinations(lifts, 2))
    rel = gap / half if half and half > 0 else math.inf if gap > 0 else 0.0
    agree = overlap and not opposite
    names = ", ".join(n.value for n, _ in lifts)
    parts = [f"{n.value}: {e.estimate:,.4g} ({conclusions[n]})" for n, e in lifts]
    if opposite:
        summary = (
            "The methods disagree on the direction of the effect: "
            + "; ".join(parts)
            + ". Treat the result as unreliable and check the pre-test fit."
        )
    elif agree and close:
        summary = (
            f"The methods agree ({names}): each estimate is inside the others' intervals. "
            + "; ".join(parts)
            + "."
        )
    elif agree:
        summary = (
            f"The methods are consistent ({names}): their intervals overlap, though some "
            "estimates fall outside another method's interval. "
            + "; ".join(parts)
            + ". Report the range."
        )
    else:
        summary = (
            "The methods give different sizes of effect (their intervals don't overlap): "
            + "; ".join(parts)
            + ". Prefer the method whose assumptions fit best, and report the range."
        )
    return GeoAgreement(
        methods=[n for n, _ in lifts],
        agree=agree,
        close=close,
        max_relative_difference=float(rel),
        summary=summary,
    )

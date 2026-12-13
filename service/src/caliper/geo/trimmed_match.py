# Trimmed match readout after google/trimmed_match (commit 0be8552,
# post_analysis/trimmed_match_post_analysis.py), Copyright 2020 Google LLC,
# Apache-2.0. Modified by Caliper: post-hoc pairing and differences in
# differences for unpaired TBR designs (DECISIONS D97).
# Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
"""Trimmed match as a second readout of a TBR design (port of google/trimmed_match).

Trimmed match is built for *paired* designs: geos are matched in pairs and
one of each pair is treated. A TBR design isn't paired, so Caliper pairs each
treatment geo with the control geo closest in pre-test volume (largest
treatment geos first), then uses each pair's test-period difference minus
its pre-test difference scaled to the test length (a difference in
differences). That removes the size gap between the two geos of a pair,
which randomisation within pairs would otherwise average out. Both steps are
Caliper's adaptation (DECISIONS D97); the estimator itself is trimmed_match's.

The estimator returns the iROAS (extra response per extra unit of spend).
Lift = iROAS x the pairs' total spend change, so trimmed match needs the
cell's spend.
"""

from __future__ import annotations

import math

import numpy as np

from caliper.contracts.geo import (
    GeoEffect,
    GeoExperimentType,
    GeoMethod,
    GeoMethodReadout,
    GeoTestType,
)
from caliper.geo.data import GeoPanel


def _engine():
    import _caliper_engine  # built with `make engine`

    return _caliper_engine


def pair_by_volume(treated_volume: np.ndarray, control_volume: np.ndarray) -> list[tuple[int, int]]:
    """Greedy one-to-one pairs (treated index, control index): treatment geos
    in descending volume take the unpaired control geo nearest in volume
    (ties to the lower index). With more treatment than control geos, the
    smallest treatment geos stay unpaired."""
    free = list(range(len(control_volume)))
    pairs = []
    for t in sorted(range(len(treated_volume)), key=lambda i: (-treated_volume[i], i)):
        if not free:
            break
        c = min(free, key=lambda j: (abs(control_volume[j] - treated_volume[t]), j))
        free.remove(c)
        pairs.append((t, c))
    return pairs


def _none(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


#: Engine messages and what they mean for a geo test, in plain English.
_PLAIN = {
    "delta_spends are all too close to 0": "the paired geos' spend barely changed between "
    "the test and the pre-test, so return on spend can't be estimated.",
    "Incremental cost for the untrimmed geo pairs is 0": "after dropping the most extreme "
    "pairs, the remaining pairs' spend change sums to zero, so return on spend can't be "
    "estimated.",
    "Less than 2 values are left after trimming": "too few geo pairs are left after "
    "dropping the most extreme ones.",
    "must be finite": "some geo pairs have missing or infinite differences.",
}


def _plain(message: str) -> str:
    for key, text in _PLAIN.items():
        if key in message:
            return text
    return f"the estimator refused the data ({message})."


def trimmed_match_method(
    pre: GeoPanel,
    test: GeoPanel,
    mask: np.ndarray,
    cell: int,
    experiment_type: GeoExperimentType,
    alpha: float,
    test_type: GeoTestType,
    spend_column: str | None,
) -> GeoMethodReadout:
    def unavailable(why: str) -> GeoMethodReadout:
        return GeoMethodReadout(
            method=GeoMethod.TRIMMED_MATCH, effects=[], notes=[f"Not computed: {why}"]
        )

    if spend_column is None:
        return unavailable(
            "trimmed match estimates return on spend, so the cell needs channel_ids (its spend)."
        )
    t_idx = np.flatnonzero(mask == cell)
    c_idx = np.flatnonzero(mask == 0)
    pre_t, pre_c = pre.kpi[:, t_idx].sum(axis=0), pre.kpi[:, c_idx].sum(axis=0)
    pairs = pair_by_volume(pre_t, pre_c)
    if len(pairs) < 3:
        return unavailable(f"only {len(pairs)} geo pairs; trimmed match needs at least 3.")
    k = test.kpi.shape[0] / pre.kpi.shape[0]
    ti = np.array([t_idx[a] for a, _ in pairs])
    ci = np.array([c_idx[b] for _, b in pairs])

    def did(panel_pre: np.ndarray, panel_test: np.ndarray) -> np.ndarray:
        d_test = panel_test[:, ti].sum(axis=0) - panel_test[:, ci].sum(axis=0)
        d_pre = panel_pre[:, ti].sum(axis=0) - panel_pre[:, ci].sum(axis=0)
        return d_test - k * d_pre

    dr = did(pre.kpi, test.kpi)
    dc = did(pre.spend[spend_column], test.spend[spend_column])
    two_sided = test_type is GeoTestType.TWO_SIDED
    # A one-sided test at alpha keeps the lower bound of a two-sided interval
    # at 1 - 2 alpha.
    confidence = 1 - alpha if two_sided else 1 - 2 * alpha
    try:
        r = _engine().geo_trimmed_match(list(dr), list(dc), 0.25, confidence, -1.0)
    except ValueError as e:
        return unavailable(_plain(str(e)))
    iroas, ilo, ihi = r["estimate"], r["conf_interval_low"], r["conf_interval_up"]
    inc_cost = float(dc.sum())
    est, lo, hi = _engine().geo_trimmed_match_incremental_response(iroas, ilo, ihi, inc_cost)
    sign = -1.0 if experiment_type is GeoExperimentType.GO_DARK else 1.0
    if sign < 0:  # go-dark lifts are the ads' effect, as in meridian-geox
        est, lo, hi = -est, -hi, -lo
    notes = [
        f"Trimmed match on {len(pairs)} geo pairs (treatment geo paired with the control geo "
        "nearest in pre-test volume; pre-test differences removed). "
        f"iROAS {iroas:.4g}, trim rate {r['trim_rate']:.3f} ({len(r['trimmed_pairs'])} pairs "
        "trimmed).",
    ]
    if len(pairs) < 6:
        notes.append(
            f"With {len(pairs)} pairs no pair can be trimmed, so the estimate is the ratio of "
            "total response change to total spend change."
        )
    if not (math.isfinite(ilo) and math.isfinite(ihi)):
        notes.append("The interval could not be computed for these pairs.")
    if not two_sided:
        hi, ihi = math.inf, math.inf
    effects = [
        GeoEffect(
            metric="lift",
            estimate=est,
            ci_low=_none(lo),
            ci_high=_none(hi),
            ci_level=1 - alpha,
        )
    ]
    # Percent lift of the paired treatment geos: lift / counterfactual, where
    # counterfactual = observed - lift (observed + lift for go-dark, whose lift
    # is negated). Only defined while the counterfactual stays positive.
    observed = float(test.kpi[:, ti].sum())

    def pct(x: float) -> float | None:
        if not math.isfinite(x):
            return None
        cf = observed - sign * x
        return x / cf if cf > 0 else None

    if observed > 0 and pct(est) is not None:
        effects.append(
            GeoEffect(
                metric="percent_lift",
                estimate=pct(est),
                ci_low=pct(lo),
                ci_high=pct(hi),
                ci_level=1 - alpha,
            )
        )
    effects.append(
        GeoEffect(
            metric="iroas",
            estimate=iroas,
            ci_low=_none(ilo),
            ci_high=_none(ihi),
            ci_level=1 - alpha,
        )
    )
    partial = len(pairs) < len(t_idx)
    if partial:
        notes.append(
            f"Only {len(pairs)} of {len(t_idx)} treatment geos could be paired (fewer control "
            "geos); the lift covers the paired ones, so it isn't compared with the other "
            "methods."
        )
    return GeoMethodReadout(
        method=GeoMethod.TRIMMED_MATCH,
        effects=effects,
        notes=notes,
        covers_all_treatment_geos=not partial,
    )

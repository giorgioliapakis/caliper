"""Statistical oracle: Caliper's search against Robyn 3.12.1's (D155).

Caliper's TwoPointsDE follows nevergrad's logic but not its random draws, so a
search is compared by distribution, not draw for draw, on Robyn's demo
(`python -m oracles.screen.search_reference` recorded Robyn's searches on
Modal). Each search is one replicate: trial t of seed s runs on seed s + t,
so seeds 10 apart (Robyn's and Caliper's) have disjoint trial streams and are
independent. Per search, statistics of the models in the kept Pareto fronts
(`oracles.screen.search_stats`); per statistic, an equivalence test (two
one-sided tests at 5%): the 90% Welch interval of the difference of means
must lie inside +-margin x |Robyn's mean|, margins from
`oracles/tolerances.toml`. Robyn's front ranks of its own kept models are
also reproduced exactly: only the search differs.

Known deviations (D155, PROGRESS) are `xfail(strict=True)`: they fail the
equivalence bound today, and an XPASS means a fix landed and the mark should
go.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from scipy import stats as sps

import _caliper_engine as engine
from oracles.harness import FIXTURES, load_reference, tolerance
from oracles.screen.reference import dec
from oracles.screen.search_reference import CAL_SEEDS, SEEDS
from oracles.screen.search_stats import (
    CAL_OBJECTIVES,
    COUNTS,
    OBJECTIVES,
    PAID,
    caliper_search,
    robyn_search,
    stats,
)

ROBYN = {
    False: [f"demo_uncalibrated_seed{s}" for s in SEEDS],
    True: [f"demo_calibrated_seed{s}" for s in CAL_SEEDS],
}
#: Disjoint from each other (10 apart) and from Robyn's seeds.
CALIPER_SEEDS = tuple(1000 + 10 * i for i in range(24))
LEVEL = 0.90  # two one-sided tests at 5%
MARGIN = {
    **{k: "screen_search_counts" for k in COUNTS},
    **{k: "screen_search_objectives" for k in OBJECTIVES + CAL_OBJECTIVES},
    **{f"roi_{c}": "screen_search_roi" for c in PAID},
}
_LOWER = (
    "known deviation (D155): Caliper's kept models score {what} lower than Robyn's "
    "({diff}, 90% interval {ci}), outside the margin"
)
_WIDE = (
    "not established (D155): the 90% interval {ci} of the difference ({diff}) reaches "
    "past the margin; Robyn's seed-to-seed spread is too wide at {n} searches"
)
#: Known deviations and unestablished equivalences: (calibrated, statistic) ->
#: reason. Numbers from 14 / 10 Robyn searches and 24 Caliper searches.
KNOWN: dict[tuple[bool, str], str] = {
    (True, "mape_q10"): _LOWER.format(what="MAPE.LIFT", diff="-4.7%", ci="[-6.4%, -3.0%]"),
    (True, "mape_median"): _LOWER.format(what="MAPE.LIFT", diff="-3.9%", ci="[-5.3%, -2.4%]"),
    (True, "mape_q90"): _LOWER.format(what="MAPE.LIFT", diff="-4.2%", ci="[-5.7%, -2.6%]"),
    (False, "rssd_q10"): _WIDE.format(ci="[-4.0%, +5.5%]", diff="+0.7%", n=14),
    (False, "rssd_median"): _WIDE.format(ci="[-7.2%, +0.9%]", diff="-3.1%", n=14),
    (False, "rssd_q90"): _WIDE.format(ci="[-14.1%, +2.5%]", diff="-5.8%", n=14),
    (False, "front1_rssd_median"): _WIDE.format(ci="[-10.1%, +0.5%]", diff="-4.8%", n=14),
    (False, "roi_tv_S"): _WIDE.format(ci="[-10.7%, +0.3%]", diff="-5.2%", n=14),
    (False, "roi_facebook_S"): _WIDE.format(ci="[-14.8%, +2.1%]", diff="-6.4%", n=14),
    (False, "roi_search_S"): _WIDE.format(ci="[-11.1%, +9.2%]", diff="-1.0%", n=14),
    (True, "front1_n"): _WIDE.format(ci="[-33.1%, +10.2%]", diff="-11.5%", n=10),
    (True, "front1_rssd_median"): _WIDE.format(ci="[-2.7%, +7.8%]", diff="+2.5%", n=10),
}


def test_fixtures_present() -> None:
    have = {p.stem for p in (FIXTURES / "screen_search").glob("*.json")}
    assert {c for cases in ROBYN.values() for c in cases} <= have
    for cases in ROBYN.values():
        for case in cases:
            fx = load_reference("screen_search", case)
            assert fx["reference"]["versions"]["Robyn"] == "3.12.1"
            assert fx["inputs"]["iterations"] == 2000
            assert fx["inputs"]["trials"] == 5


def test_replicate_seeds_are_disjoint() -> None:
    """Trial t of seed s uses seed s + t: no two searches share a stream."""
    for seeds in (SEEDS, CAL_SEEDS, CALIPER_SEEDS):
        streams = [s + t for s in seeds for t in range(1, 6)]
        assert len(streams) == len(set(streams))


@pytest.mark.parametrize("case", [c for cases in ROBYN.values() for c in cases])
def test_front_ranks_match_robyn(case: str) -> None:
    """Robyn's `pareto_front` ranks of its kept models, recomputed exactly
    (peeling the kept set gives the same first fronts as peeling all
    candidates: a model is only dominated by models on earlier fronts)."""
    m = load_reference("screen_search", case)["outputs"]["models"]
    ours = engine.screen_pareto_fronts(dec(m["nrmse"]), dec(m["decomp_rssd"]), 10**9)
    ours = np.array([np.nan if f is None else f for f in ours], dtype=float)
    np.testing.assert_array_equal(ours, dec(m["front"]))


@cache
def _stats(calibrated: bool) -> tuple[list[dict], list[dict]]:
    robyn = [stats(robyn_search(c), calibrated) for c in ROBYN[calibrated]]
    ours = [stats(caliper_search(calibrated, s), calibrated) for s in CALIPER_SEEDS]
    return robyn, ours


def equivalence(r: np.ndarray, c: np.ndarray) -> tuple[float, float, float]:
    """(difference of means, low, high) of the Welch interval at LEVEL."""
    d = c.mean() - r.mean()
    vr, vc = r.var(ddof=1) / len(r), c.var(ddof=1) / len(c)
    se = np.sqrt(vr + vc)
    if se == 0.0:
        return d, d, d
    df = (vr + vc) ** 2 / (vr**2 / (len(r) - 1) + vc**2 / (len(c) - 1))
    h = sps.t.ppf(0.5 + LEVEL / 2, df) * se
    return d, d - h, d + h


def _cases() -> list:
    out = []
    for cal in (False, True):
        keys = (
            COUNTS + OBJECTIVES + (CAL_OBJECTIVES if cal else ()) + tuple(f"roi_{c}" for c in PAID)
        )
        for k in keys:
            marks = []
            if (cal, k) in KNOWN:
                marks = [pytest.mark.xfail(strict=True, reason=KNOWN[(cal, k)])]
            mode = "calibrated" if cal else "uncalibrated"
            out.append(pytest.param(cal, k, marks=marks, id=f"{mode}-{k}"))
    return out


@pytest.mark.parametrize(("calibrated", "stat"), _cases())
def test_search_statistic_is_equivalent_to_robyn(calibrated: bool, stat: str) -> None:
    robyn, ours = _stats(calibrated)
    r = np.array([x[stat] for x in robyn])
    c = np.array([x[stat] for x in ours])
    margin = tolerance(MARGIN[stat]).rtol * abs(r.mean())
    d, lo, hi = equivalence(r, c)
    assert -margin <= lo and hi <= margin, (
        f"{stat}: Robyn {r.mean():.6g} (n={len(r)}), Caliper {c.mean():.6g} (n={len(c)}), "
        f"difference {d:.4g}, {LEVEL:.0%} interval [{lo:.4g}, {hi:.4g}], margin {margin:.4g}"
    )

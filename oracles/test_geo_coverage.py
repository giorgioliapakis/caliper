"""Truth check: geo readouts on simulated worlds with a known effect.

The full study (`python -m oracles.geo.coverage --seeds 200`, numbers in
PROGRESS) measured 90% TBR intervals covering the truth only 61-73% of the
time (DECISIONS D98); meridian-geox itself does the same on the A/A worlds.
This test reruns the go-dark scenario on the study's 200 seeds (about 15 s)
and guards what should hold: the TBR estimate is unbiased, and each
method's coverage stays within 2 binomial standard deviations of the study
(about +/- 0.07 for TBR, +/- 0.05 for classic TBR), so a change that
narrows the intervals, or one that fixes the undercoverage, shows up here
and has to update the study and D98.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import _caliper_engine  # noqa: F401  (fail, don't skip, when the engine isn't built)
from oracles.geo.coverage import run_trial, summarise

SEEDS = range(200)


@pytest.fixture(scope="module")
def go_dark():
    trials = []
    for seed in SEEDS:
        trials += run_trial("go_dark", seed)
    return trials


def test_tbr_is_unbiased(go_dark):
    err = np.array([t.estimate - t.truth for t in go_dark if t.method == "tbr"])
    se = err.std(ddof=1) / math.sqrt(len(err))
    assert abs(err.mean()) < 3 * se, (err.mean(), se)


def test_coverage_matches_the_full_study(go_dark):
    rows = {r["method"]: r for r in summarise(go_dark)}
    # Full study (200 seeds): TBR 0.61, classic TBR 0.83, trimmed match 0.735.
    for method, full in (("tbr", 0.61), ("classic_tbr", 0.83), ("trimmed_match", 0.735)):
        n = rows[method]["n"]
        sd = math.sqrt(full * (1 - full) / n)
        assert abs(rows[method]["coverage"] - full) <= 2 * sd, (method, rows[method]["coverage"])
    # The measured undercoverage stays visible: TBR is well below its 90%.
    assert rows["tbr"]["coverage"] < 0.8

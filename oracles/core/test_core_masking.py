"""Unobserved KPI cells on a world with a known KPI dropout (D127).

A synthetic world with known ROIs loses 72 of 832 KPI cells (three outages in
single geos and a three-week outage everywhere). Fitting it with
`kpi_observed` must recover the truth as well as the fully observed world
does, and must stay close to the full-data fit; filling the same cells with
zeros (what PyMC-Marketing does with NaN, and what Meridian's scaling sees)
must not. Masked cells hold NaN, so any leak would make the fit fail outright.

The masked and full posteriors condition on different data, so they can't
agree within Monte Carlo error (MCSE here is ~0.005 against a posterior sd of
~0.15). The criteria are stated in posterior sds instead:
- truth inside 3 posterior sds for every channel, masked and full;
- masked mean within 1 full-data posterior sd of the full mean (observed:
  at most 0.57);
- the zero-filled fit breaks that bound (observed: 5 to 27 sds).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from oracles.core.datasets import synthetic

engine = pytest.importorskip("_caliper_engine")


def _world():
    d = synthetic("mask_world", geos=8, times=104, channels=3, controls=1, seed=301)
    true = np.array([float(x) for x in d.note.split("true roi=")[1].strip("[]").split(",")])
    known = np.ones(d.kpi.shape, dtype=bool)
    known[1, 30:46] = False
    known[4, 70:90] = False
    known[6, 0:12] = False
    known[:, 52:55] = False
    return d, true, known


def _roi(arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    spec = {"model": {}, "sampler": {"chains": 4, "warmup": 1000, "draws": 1000, "seed": 1}}
    r = engine.fit_mmm(json.dumps(spec), **arrays)["roi"]
    return r.mean((0, 1)), r.std((0, 1))


def test_masked_dropout_recovers_truth_like_full_data_and_zero_fill_does_not() -> None:
    d, true, known = _world()
    assert (~known).sum() == 72
    full_mean, full_sd = _roi(d.arrays())

    kpi = d.kpi.copy()
    kpi[~known] = np.nan
    m_mean, m_sd = _roi({**d.arrays(), "kpi": kpi, "kpi_observed": known.astype(float)})

    zeros = d.kpi.copy()
    zeros[~known] = 0.0
    z_mean, _ = _roi({**d.arrays(), "kpi": zeros})

    shift = np.abs(m_mean - full_mean) / full_sd
    zero_shift = np.abs(z_mean - full_mean) / full_sd
    print(
        f"true {np.round(true, 3)}\nfull {np.round(full_mean, 3)} sd {np.round(full_sd, 3)}\n"
        f"masked {np.round(m_mean, 3)} sd {np.round(m_sd, 3)} shift/sd {np.round(shift, 2)}\n"
        f"zero-filled {np.round(z_mean, 3)} shift/sd {np.round(zero_shift, 2)}"
    )
    assert np.all(np.abs(full_mean - true) <= 3 * full_sd)
    assert np.all(np.abs(m_mean - true) <= 3 * m_sd)
    assert np.all(shift <= 1.0)
    assert np.any(zero_shift > 1.0)

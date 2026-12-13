"""D650's data rules on hand-made series: what they flag and what they leave alone."""

from __future__ import annotations

import numpy as np

from caliper.data.rules import (
    control_outliers,
    kpi_level,
    late_start,
    level_shifts,
    regional_trends,
    spend_gaps,
    spend_scale_jumps,
)

T = 200


def test_spend_gaps_flag_a_hole_in_an_always_on_channel_only() -> None:
    on = np.full(T, 100.0)
    on[90:97] = 0
    assert spend_gaps(on) == [(90, 7)]
    short = np.full(T, 100.0)
    short[90:94] = 0  # 4 days: under the bar
    assert spend_gaps(short) == []
    flighted = np.where((np.arange(T) // 14) % 2 == 0, 100.0, 0.0)
    assert spend_gaps(flighted) == []
    tail = np.full(T, 100.0)
    tail[-20:] = 0  # an ending is spend_end's business, not a gap
    assert spend_gaps(tail) == []


def test_control_outliers_skip_flags_and_find_unit_slips() -> None:
    rng = np.random.default_rng(0)
    v = 1.0 + 0.02 * rng.standard_normal(500)
    assert not control_outliers(v).any()
    v[[10, 300]] *= 100
    assert np.flatnonzero(control_outliers(v)).tolist() == [10, 300]
    flag = (np.arange(500) % 30 == 0).astype(float)
    assert not control_outliers(flag).any()


def _kpi(level: np.ndarray, geos: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.uniform(500, 5000, geos)[:, None]
    return base * level[None, :] * np.exp(0.05 * rng.standard_normal((geos, len(level))))


def test_level_shift_finds_a_step_not_a_ramp() -> None:
    step = np.where(np.arange(T) >= 120, 0.7, 1.0)
    (s,) = level_shifts(kpi_level(_kpi(step)), np.full(T, 1000.0))
    assert abs(s.day - 120) <= 2 and 0.65 < s.kpi_ratio < 0.75
    ramp = np.exp(np.linspace(0, np.log(0.5), T))  # halves over the range, smoothly
    assert level_shifts(kpi_level(_kpi(ramp)), np.full(T, 1000.0)) == []


def test_level_shift_explained_by_spend_is_left_alone() -> None:
    step = np.where(np.arange(T) >= 120, 1.4, 1.0)
    spend = np.where(np.arange(T) >= 120, 2000.0, 1000.0)  # spend doubled that day
    assert level_shifts(kpi_level(_kpi(step)), spend) == []


def test_spend_scale_jumps_find_unit_slips_both_ways_and_steps() -> None:
    rng = np.random.default_rng(1)
    x = 1000 * np.exp(0.3 * rng.standard_normal(400))
    assert spend_scale_jumps(x) == []
    cents = x.copy()
    cents[150:164] *= 100
    (j,) = spend_scale_jumps(cents)
    assert (j.kind, j.first, j.last, j.days) == ("spike", 150, 163, 14) and j.times_usual > 50
    dollars = x.copy()
    dollars[150:164] /= 100
    (j,) = spend_scale_jumps(dollars)
    assert j.kind == "spike" and j.first == 150 and j.times_usual < 0.02
    never_ends = x.copy()
    never_ends[150:] *= 100  # a slip that runs to the end: a step
    (j,) = spend_scale_jumps(never_ends)
    assert (j.kind, j.first) == ("step", 150) and j.times_usual > 50


def test_spend_scale_jumps_leave_flights_and_doubling_alone() -> None:
    t = np.arange(400)
    flighted = np.where((t // 14) % 3 == 0, 5000.0, 0.0)
    assert spend_scale_jumps(flighted) == []
    doubled = np.where(t >= 200, 2000.0, 1000.0)  # a real budget change, well under 20x
    assert spend_scale_jumps(doubled) == []
    trickle = flighted.copy()
    trickle[(t // 14) % 3 == 1] = 0  # zero-spend days are never judged
    assert spend_scale_jumps(trickle) == []


def test_late_start_needs_four_weeks_of_silence() -> None:
    x = np.full(T, 100.0)
    assert late_start(x) is None
    x[:29] = 0
    assert late_start(x) == 29
    x[:] = 100.0
    x[:28] = 0
    assert late_start(x) is None
    assert late_start(np.zeros(T)) is None


def test_spend_scale_jumps_cases_from_review() -> None:
    # D652 review: a step dated at the change, edge runs whole, one or two low days left alone
    rng = np.random.default_rng(0)
    x = 1000 * np.exp(0.2 * rng.standard_normal(400))
    long = x.copy()
    long[150:195] *= 100  # 45 days: one spike, not a spike and a step
    assert [(j.kind, j.first, j.last) for j in spend_scale_jumps(long)] == [("spike", 150, 194)]
    scaled = x.copy()
    scaled[150:] *= 100
    assert [(j.kind, j.first) for j in spend_scale_jumps(scaled)] == [("step", 150)]
    start = x.copy()
    start[:30] *= 100  # at the start: a step back down where it ends, marked at the edge
    (j,) = spend_scale_jumps(start)
    assert (j.kind, j.first, j.at_edge) == ("step", 30, True) and j.times_usual < 0.02
    big = x.copy()
    big[100:190] *= 1000  # D652 second review: once one range-wide spike on the wrong side
    assert [(j.kind, j.first, j.times_usual > 1) for j in spend_scale_jumps(big)] == [
        ("step", 100, True),
        ("step", 190, False),
    ]
    pair = x.copy()
    pair[100:110] *= 100
    pair[110:120] /= 100  # opposite runs side by side: both, not merged
    assert [(j.first, j.times_usual > 1) for j in spend_scale_jumps(pair)] == [
        (100, True),
        (110, False),
    ]
    partial = x.copy()
    partial[[60, 150, 300]] /= 40  # lone partial days
    assert spend_scale_jumps(partial) == []
    two = x.copy()
    two[150:152] /= 40  # two partial days in a row: still left alone
    assert spend_scale_jumps(two) == []
    three = x.copy()
    three[150:153] /= 100
    (j,) = spend_scale_jumps(three)
    assert (j.first, j.last) == (150, 152) and j.times_usual < 0.02


def test_a_step_in_a_flighted_channel_is_listed_once() -> None:
    # D652 third review: groups split by off days picked the same step twice
    rng = np.random.default_rng(0)
    x = 1000 * np.exp(0.3 * rng.standard_normal(400))
    x[(np.arange(400) % 42) >= 14] = 0
    x[150:240] *= 100
    firsts = [j.first for j in spend_scale_jumps(x)]
    assert len(firsts) == len(set(firsts)) > 0


def _regions(rates: list[float], days: int = 730, seed: int = 0) -> np.ndarray:
    """Geo x day KPI: a shared season and noise, each geo growing at its own rate a year."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    season = 1 + 0.3 * np.sin(2 * np.pi * t / 365.25)
    base = np.array([1000.0 * (1 + i) for i in range(len(rates))])[:, None]
    growth = np.exp(np.log1p(np.array(rates))[:, None] * t / 365.25)
    return base * season * growth * rng.lognormal(0, 0.1, (len(rates), days))


def test_regional_trends_flag_a_geo_pulling_away_and_not_a_shared_trend() -> None:
    flat = np.ones((6, 730)) * 100.0
    (r,) = regional_trends(_regions([0, 0, 0, 0, 0, 0.3]), flat)
    assert r.geo == 5 and 0.1 < r.per_year < 0.26 and r.t > 4  # its share of a growing total
    # every geo growing together is the shared trend the model already has
    assert regional_trends(_regions([0.3] * 6), flat) == []
    assert regional_trends(_regions([0.0] * 6, seed=3), flat) == []


def test_regional_trends_left_alone_when_spend_followed_or_too_little_data() -> None:
    kpi = _regions([0, 0, 0, 0, 0, 0.3])
    spend = np.ones((6, 730)) * 100.0
    spend[5] *= np.exp(np.log(1.4) * np.arange(730) / 365.25)  # spend moved there more
    assert regional_trends(kpi, spend) == []
    flat = np.ones((6, 300)) * 100.0
    assert regional_trends(kpi[:, :300], flat) == []  # under a year of weeks
    assert regional_trends(kpi[:2], np.ones((2, 730))) == []  # two geos
    # a small geo pulling away is left alone (under TREND_SHARE of the KPI)
    small = _regions([0, 0, 0, 0, 0, 0.3])
    small[5] *= 0.01
    assert regional_trends(small, np.ones((6, 730))) == []
    # unobserved days are skipped, not read as zero
    gappy = kpi.copy()
    gappy[:, 100:110] = np.nan
    assert [r.geo for r in regional_trends(gappy, np.ones((6, 730)))] == [5]


def test_regional_trends_cases_from_review() -> None:
    # one dark week doesn't switch off "spend followed" (D708 review)
    kpi = _regions([0, 0, 0, 0, 0, 0.3])
    spend = np.ones((6, 730)) * 100.0
    spend[5] *= np.exp(np.log(1.4) * np.arange(730) / 365.25)
    spend[:, 350:357] = 0
    assert regional_trends(kpi, spend) == []
    # a big geo whose KPI starts late doesn't make every other geo trend
    late = _regions([0.0] * 10, seed=4)
    late[9] *= 5
    late[9, :200] = np.nan
    assert regional_trends(late, np.ones((10, 730))) == []
    # a block with a negative KPI total switches the check off (no nan finding; a known
    # limit, D710)
    neg = _regions([0, 0, 0, 0, 0, 0.3])
    neg[:, 100:107] = -1e6
    assert regional_trends(neg, np.ones((6, 730))) == []
    # one geo with a negative block alone is skipped, the trend still found
    one = _regions([0, 0, 0, 0, 0, 0.3])
    one[0, 100:107] = -50.0
    assert [r.geo for r in regional_trends(one, np.ones((6, 730)))] == [5]

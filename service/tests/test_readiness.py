from datetime import date, timedelta

import numpy as np

from caliper.engines import MMMDataset
from caliper.readiness import assess


def _data(days=730, correlated=False, flat=False, seed=0):
    rng = np.random.default_rng(seed)
    G, C = 8, 3
    t = np.arange(days)
    season = 1 + 0.2 * np.sin(2 * np.pi * t / 365)
    # Weekly flights: spend level changes week to week, as real budgets do.
    weekly_level = rng.lognormal(0, 0.5, size=(days // 7 + 1, C)).repeat(7, axis=0)[:days]
    base = weekly_level * [1000, 600, 300]
    geo_noise = rng.lognormal(0, 0.3, size=(G, days, C))
    if correlated:
        base[:, 1] = base[:, 0] * 0.6 * rng.lognormal(0, 0.02, size=days)
        geo_noise[:, :, 1] = geo_noise[:, :, 0]  # same plan, same regional split
    if flat:
        base[:, 2] = 300.0
    pop = rng.integers(1_000_000, 5_000_000, size=G).astype(float)
    share = pop / pop.sum()
    spend = share[:, None, None] * base[None, :, :] * geo_noise
    kpi = (
        share[:, None] * 20000 * season[None, :] * rng.lognormal(0, 0.05, size=(G, days))
        + spend.sum(axis=2) * 1.5
    )
    dates = [date(2024, 1, 1) + timedelta(days=int(i)) for i in t]
    return MMMDataset(
        dates=dates,
        geos=[f"g{i}" for i in range(G)],
        channels=["meta", "tiktok", "search"],
        kpi=kpi,
        spend=spend,
        population=pop,
    )


def test_varied_independent_channels_are_green():
    r = assess(_data())
    assert {c.channel: c.status for c in r.channels}["meta"] == "green"
    assert r.groups == []


def test_collinear_pair_is_red_and_grouped_with_joint_answer():
    r = assess(_data(correlated=True))
    by = {c.channel: c for c in r.channels}
    assert by["meta"].status == "red" and by["tiktok"].status == "red"
    assert "Decorrelate by design" in by["meta"].action
    assert len(r.groups) == 1 and r.groups[0].channels == ["meta", "tiktok"]
    assert r.groups[0].joint_answerable


def test_short_history_and_flat_spend_flagged():
    r = assess(_data(days=150, flat=True))
    by = {c.channel: {k.name: k.status for k in c.checks} for c in r.channels}
    assert by["meta"]["history"] == "red"
    assert by["search"]["variation"] in ("amber", "red")
    assert r.status == "red" and "can't be answered" in r.summary


def test_measurement_plan_routes_channels():
    from caliper.contracts.intake import Intake
    from caliper.plan import build_plan, render_markdown

    intake = Intake.model_validate(
        {
            "brand": "Demo",
            "business_model": "DTC",
            "regions": "US states",
            "kpis": [{"name": "revenue", "is_revenue": True, "source": "shopify"}],
            "channels": [
                {"name": "meta"},
                {"name": "tiktok", "can_hold_out_regions": False},
                {"name": "search"},
            ],
            "data_sources": [{"name": "TV agency sheets", "status": "elsewhere"}],
            "open_questions": ["Is TikTok worth it?"],
        }
    )
    plan = build_plan(intake, assess(_data(correlated=True)))
    test_first = {i["channel"]: i for i in plan["test_first"]}
    assert (
        "tiktok" in test_first and "can't be paused or held out" in test_first["tiktok"]["action"]
    )
    md = render_markdown(plan)
    assert "Channels the data can't separate" in md and "TV agency sheets" in md


def test_missing_kpi_is_never_green():
    # Review finding: all-zero KPI produced green everywhere.
    d = _data()
    d.kpi[:] = 0.0
    d.kpi_observed = np.zeros_like(d.kpi, dtype=bool)
    r = assess(d)
    assert r.status == "red" and all(c.status == "red" for c in r.channels)
    assert "KPI data isn't usable" in r.summary


def test_unknown_geo_spend_is_flagged():
    d = _data()
    d.geo_coverage = {"meta": 0.5, "tiktok": 1.0, "search": 0.9}
    by = {c.channel: {k.name: k.status for k in c.checks} for c in assess(d).channels}
    assert by["meta"]["geo_coverage"] == "red" and by["search"]["geo_coverage"] == "amber"


def test_regional_variation_separates_channels_with_identical_national_totals():
    # Review finding: complementary regional splits with equal national totals were called inseparable.
    rng = np.random.default_rng(5)
    G, days = 8, 728
    w = rng.lognormal(0, 0.5, size=days // 7).repeat(7)
    u = rng.uniform(0.1, 0.9, size=(G // 2, days // 7)).repeat(7, axis=1)
    split = np.empty((G, days))
    split[0::2], split[1::2] = u, 1 - u  # paired regions: national totals of a and b are identical
    a = split * w[None, :] * 100
    b = (1 - split) * w[None, :] * 100
    spend = np.stack([a, b], axis=2)
    np.testing.assert_allclose(a.sum(axis=0), b.sum(axis=0))
    pop = np.full(G, 1e6)
    kpi = 1000 + spend.sum(axis=2) * rng.lognormal(0, 0.05, size=(G, days))
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(days)]
    r = assess(
        MMMDataset(
            dates=dates,
            geos=[f"g{i}" for i in range(G)],
            channels=["a", "b"],
            kpi=kpi,
            spend=spend,
            population=pop,
        )
    )
    by = {c.channel: {k.name: k.status for k in c.checks} for c in r.channels}
    assert by["a"]["collinearity"] == "green" and by["b"]["collinearity"] == "green"


def test_group_not_jointly_answerable_when_history_is_red():
    r = assess(_data(days=150, correlated=True))
    assert r.groups and not r.groups[0].joint_answerable
    assert "Fix the blocking data problems first" in r.groups[0].action

"""Every edge case loads, and its simulator-side behaviour really occurs."""

from __future__ import annotations

import pytest

from caliper_sim.cases import EXPECTATION_KINDS, build_case_env, load_catalogue
from caliper_sim.cases.checks import CHECKS, run_check
from caliper_sim.testing import sim_client

CATALOGUE = load_catalogue()
REQUIRED = {
    "collinear_channels",
    "demand_following_spend",
    "structural_break",
    "holdout_leak_week2",
    "underpowered_test",
    "token_expiry_mid_sync",
    "restated_week",
    "new_campaign_mid_test",
    "lift_vs_mmm",
    "zero_kpi_region_week",
    "rate_limit_storm",
    "currency_mismatch",
    "timezone_day_boundary",
    "dma_comscore_switch",
    "pmax_ignores_exclusions",
    "partial_outage",
    "late_data",
    "revoked_permission",
    "sparse_region",
    "unknown_geo_spend",
}


def test_catalogue_has_the_first_twenty() -> None:
    assert {c.id for c in CATALOGUE.cases} >= REQUIRED
    assert len(CATALOGUE.cases) >= 20
    assert {c.category for c in CATALOGUE.cases} == {"data", "platform", "statistics", "agent"}


def test_every_case_is_machine_checkable() -> None:
    for case in CATALOGUE.cases:
        for s in case.simulator:
            assert s.check in CHECKS, f"{case.id}: unknown simulator check {s.check}"
        for e in case.expected:
            assert e.kind in EXPECTATION_KINDS
            assert e.milestone in {"M2", "M3", "M4", "M5"}


@pytest.mark.parametrize("case", CATALOGUE.cases, ids=lambda c: c.id)
def test_case_behaviour_occurs(case, backend_factory) -> None:
    sc = sim_client(build_case_env(case, backend_factory))
    for s in case.simulator:
        run_check(sc, s.check, s.params)


def test_get_unknown_case() -> None:
    with pytest.raises(KeyError):
        CATALOGUE.get("nope")


@pytest.mark.parametrize("case_id", ["restated_week", "late_data"])
@pytest.mark.parametrize("broken", ["empty", "affected_window_missing", "a_geo_missing"])
def test_report_checks_fail_on_missing_rows(monkeypatch, backend_factory, case_id, broken) -> None:
    """Review M1 #9: the restatement and late-data checks need the expected rows,
    including the affected days; empty or partial reports must fail them."""
    from datetime import timedelta

    from caliper_sim.cases import checks

    case = CATALOGUE.get(case_id)
    sc = sim_client(build_case_env(case, backend_factory))
    real_pull = checks.pull
    if case_id == "restated_week":
        p = case.simulator[0].params
        lo = checks.d(p["start"])
        affected = {lo + timedelta(days=i) for i in range(p["days"])}
    else:
        today = sc.env.clock.today
        affected = {
            today - timedelta(days=i) for i in range(1, case.simulator[0].params["days"] + 1)
        }

    def pull(sc_, platform, since, until, **kw):
        rows = real_pull(sc_, platform, since, until, **kw)
        if broken == "empty":
            return []
        if broken == "affected_window_missing":
            return [r for r in rows if r.date not in affected]
        return [r for r in rows if r.geo != "Oregon"]

    monkeypatch.setattr(checks, "pull", pull)
    with pytest.raises(AssertionError):
        for s in case.simulator:
            run_check(sc, s.check, s.params)

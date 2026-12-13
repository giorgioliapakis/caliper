"""Review M2 #4 (unobserved KPI), #11 (non-finite diagnostics), #13 (time grain), #14 (PyMC exposure)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
from adapter_fixtures import (
    cli,
    daily_dataset,
    freeze_dataset,
    install_fake,
    make_dataset,
    make_spec,
    make_tokens,
)

from caliper.contracts import ModelSpec
from caliper_adapters import checks
from caliper_adapters.errors import KpiUnobservedError, TimeGrainError, UnsupportedSpecError
from caliper_adapters.meridian import MeridianEngine
from caliper_adapters.meridian import convert as mconv
from caliper_adapters.pymc import PymcMarketingEngine
from caliper_adapters.pymc import convert as pconv
from caliper_adapters.summarize import diagnose_draws
from caliper_adapters.wire import dataset_from_npz, dataset_hash, dataset_to_npz

PLANS = {"meridian": mconv.plan, "pymc-marketing": pconv.plan}


def _spec_for(engine: str, **kw) -> ModelSpec:
    return make_spec(exposure=engine == "meridian", **kw)


def _with_gap(data, cells=((0, 3), (2, 5))):
    data.kpi_observed = np.ones(data.kpi.shape, dtype=bool)
    for g, t in cells:
        data.kpi_observed[g, t] = False
        data.kpi[g, t] = 0.0  # what an upstream zero-fill looks like
    return data


# --- #4: unobserved KPI cells -----------------------------------------------


def test_observation_mask_and_coverage_survive_the_wire():
    d = _with_gap(make_dataset())
    d.geo_coverage = {"ch0": 0.97, "ch1": 1.0}
    back = dataset_from_npz(dataset_to_npz(d))
    np.testing.assert_array_equal(back.kpi_observed, d.kpi_observed)
    assert back.kpi_observed.dtype == bool and back.geo_coverage == d.geo_coverage


def test_observation_status_is_part_of_the_hash():
    observed = make_dataset()
    observed.kpi_observed = np.ones(observed.kpi.shape, dtype=bool)
    gap = make_dataset()
    gap.kpi_observed = observed.kpi_observed.copy()
    gap.kpi_observed[0, 3] = False  # same numbers, one cell now unobserved
    assert dataset_hash(gap) != dataset_hash(observed)
    covered = make_dataset(geo_coverage={"ch0": 0.5})
    assert dataset_hash(covered) != dataset_hash(make_dataset())
    # datasets without the metadata hash as before (old cache entries and fixtures stay valid)
    assert dataset_hash(make_dataset()) == dataset_hash(make_dataset(kpi_observed=None))


@pytest.mark.parametrize("engine", sorted(PLANS))
def test_unobserved_kpi_is_refused_naming_the_cells(engine):
    data = _with_gap(make_dataset())
    with pytest.raises(KpiUnobservedError) as exc:
        PLANS[engine](_spec_for(engine), data)
    assert exc.value.code == "E_KPI_UNOBSERVED"
    assert "2 of 36" in str(exc.value)
    assert "geo0 2024-01-22" in exc.value.hint and "geo2 2024-02-05" in exc.value.hint


def test_non_finite_kpi_is_refused_even_without_a_mask():
    data = make_dataset()
    data.kpi[1, 1] = np.nan
    with pytest.raises(KpiUnobservedError, match="geo1 2024-01-08"):
        mconv.plan(make_spec(), data)


@pytest.mark.parametrize(
    ("engine", "cls"), [("meridian", MeridianEngine), ("pymc-marketing", PymcMarketingEngine)]
)
def test_unobserved_kpi_never_reaches_modal(monkeypatch, agent_grant, engine, cls):
    fake = install_fake(monkeypatch)
    with pytest.raises(KpiUnobservedError):
        cls().fit(_spec_for(engine), _with_gap(make_dataset()))
    assert fake.calls == 0


@pytest.mark.db
def test_cli_fit_rejects_unobserved_kpi_before_modal(monkeypatch, compute_on, db_engine, tmp_path):
    fake = install_fake(monkeypatch)
    t = make_tokens()
    sid = freeze_dataset(_with_gap(make_dataset()), t["ws"])
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(make_spec().model_dump_json())
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", str(spec_path), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 1 and env["errors"][0]["code"] == "E_KPI_UNOBSERVED", env
    assert "geo0 2024-01-22" in env["errors"][0]["hint"]
    assert fake.calls == 0


# --- #13: calendars and time grain ------------------------------------------


@pytest.mark.parametrize("engine", sorted(PLANS))
def test_daily_calendar_under_a_weekly_spec_is_refused_by_the_plan(engine):
    with pytest.raises(TimeGrainError, match="weekly|daily"):
        PLANS[engine](_spec_for(engine, controls=[]), daily_dataset())


def test_pymc_daily_spec_needs_daily_data():
    pconv.plan(make_spec(exposure=False, controls=[], time_grain="day"), daily_dataset())
    with pytest.raises(TimeGrainError, match="weekly"):
        pconv.plan(make_spec(exposure=False, time_grain="day"), make_dataset())


def test_gaps_in_the_calendar_are_refused():
    d = make_dataset()  # 12 weeks; week 6 is missing, so week 5 is followed by week 7
    d.dates = [date(2024, 1, 1) + timedelta(weeks=i + (i >= 5)) for i in range(12)]
    with pytest.raises(TimeGrainError, match="contiguous"):
        mconv.plan(make_spec(), d)
    irregular = make_dataset()
    irregular.dates = [date(2024, 1, 1) + timedelta(days=3 * i) for i in range(12)]
    with pytest.raises(TimeGrainError, match="3 days"):
        checks.cadence(irregular.dates)


def test_conform_sums_days_into_complete_weeks():
    d = daily_dataset(n_days=23, exposure=None)  # 3 complete weeks, 2 days dropped
    d.kpi_observed[1, 9] = False  # one missing day makes week 2 unobserved for geo1
    d.controls = np.arange(3 * 23, dtype=float).reshape(3, 23, 1)
    d.control_names = ["price"]
    w, record = checks.conform(make_spec(exposure=False, controls=[]), d)
    assert w.dates == [d.dates[0], d.dates[7], d.dates[14]]
    np.testing.assert_allclose(w.kpi[:, 1], d.kpi[:, 7:14].sum(axis=1))
    np.testing.assert_allclose(w.spend[:, 2, :], d.spend[:, 14:21, :].sum(axis=1))
    np.testing.assert_allclose(w.controls[:, 0, 0], d.controls[:, 0:7, 0].mean(axis=1))
    assert w.kpi_observed.tolist() == [[True] * 3, [True, False, True], [True] * 3]
    assert record["weeks"] == 3 and record["days_dropped"] == 2
    assert record["week_start"] == d.dates[0].isoformat()
    assert checks.cadence(w.dates) == "week"


def test_weekly_data_under_a_daily_spec_is_refused():
    with pytest.raises(TimeGrainError, match="can't be split"):
        checks.conform(make_spec(time_grain="day"), make_dataset())


@pytest.mark.db
def test_cli_fit_aggregates_daily_snapshots_and_records_it(
    monkeypatch, compute_on, db_engine, tmp_path
):
    from sqlalchemy.orm import Session

    from caliper.db.models import Run

    fake = install_fake(monkeypatch)
    t = make_tokens()
    sid = freeze_dataset(daily_dataset(n_days=60), t["ws"])
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(make_spec(controls=[]).model_dump_json())
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", str(spec_path), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 0, env
    agg = env["data"]["aggregation"]
    assert agg["from"] == "day" and agg["to"] == "week" and agg["weeks"] == 8
    assert agg["days_dropped"] == 4 and env["data"]["data_snapshot_id"] == sid
    with Session(db_engine) as s:
        row = s.get(Run, env["data"]["run_id"])
        assert row.manifest["params"]["aggregation"] == agg and row.data_snapshot_id == sid
    assert fake.calls == 1
    code, env = cli("replay", env["data"]["run_id"])
    assert code == 0 and env["data"]["match"] is True, env


# --- #14: PyMC-Marketing and exposure ---------------------------------------


def test_pymc_rejects_exposure_based_specs(dataset):
    with pytest.raises(UnsupportedSpecError, match="fits on spend only"):
        pconv.plan(make_spec(), dataset)  # asks for impressions
    with pytest.raises(UnsupportedSpecError, match="fits on spend only"):
        pconv.plan(make_spec(), make_dataset(exposure=None))  # ...even when there are none
    assert pconv.plan(make_spec(exposure=False), dataset).channels == ["ch0", "ch1"]


# --- #11: convergence over every non-fixed parameter -------------------------


def _healthy(rng, shape=(4, 500)):
    return rng.normal(size=shape)


def test_a_nan_parameter_fails_convergence_with_a_reason():
    rng = np.random.default_rng(0)
    bad = _healthy(rng)
    bad[1, 7] = np.nan
    d = diagnose_draws({"healthy": _healthy(rng), "broken": bad}, excluded=(), divergences=0)
    assert d.converged is False and d.rhat_max is None
    assert any("broken: 1 of 2000 draws are not finite" in p for p in d.problems)


def test_healthy_draws_converge():
    rng = np.random.default_rng(1)
    d = diagnose_draws(
        {"a": _healthy(rng), "b": _healthy(rng, (4, 500, 3))}, excluded=(), divergences=0
    )
    assert d.converged is True and d.problems == [] and d.rhat_max < 1.01


def test_only_named_parameters_are_excluded():
    rng = np.random.default_rng(2)
    stuck = np.zeros((4, 500))
    nan = np.full((4, 500), np.nan)
    ok = {"a": _healthy(rng)}
    # a known deterministic/fixed parameter may be anything
    assert diagnose_draws({**ok, "tau_g": nan}, excluded=("tau_g",), divergences=0).converged
    # anything else that never moves fails (D22 skips constants; here they must be named)
    d = diagnose_draws({**ok, "eta_m": stuck}, excluded=("tau_g",), divergences=0)
    assert not d.converged and any("eta_m" in p and "never move" in p for p in d.problems)
    d = diagnose_draws(
        {**ok, "roi": nan}, excluded=("roi",), divergences=0, estimate_params=("roi",)
    )
    assert not d.converged and any(p.startswith("roi:") for p in d.problems)


def test_engine_overrides_remote_diagnostics_with_local_ones(monkeypatch, agent_grant):
    fake = install_fake(monkeypatch)
    bad = np.random.default_rng(3).normal(size=(2, 50))
    bad[0, 0] = np.inf
    fake.extra_draws = {"eta_m": bad}
    out = MeridianEngine().fit(make_spec(), make_dataset())
    # the fake claims converged=True; the local check sees the bad parameter
    assert out.diagnostics.converged is False
    assert any(p.startswith("eta_m:") for p in out.diagnostics.problems)

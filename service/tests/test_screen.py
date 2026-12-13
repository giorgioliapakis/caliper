"""Screening (`caliper.screen`, D150): data preparation, experiments as lift
studies, the screen itself, ModelSpecs, and `caliper screen` end to end."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest

from caliper.contracts.data import KpiDefinition
from caliper.contracts.screen import ScreenChannelHyper, ScreenResult, ScreenSpace
from caliper.engines import MMMDataset
from caliper.screen import ScreenError, decompose, screen, studies, to_model_specs, weekly

pytest.importorskip("_caliper_engine")


def _dataset(n_days: int = 7 * 104, seed: int = 0, observed: bool = True) -> MMMDataset:
    """Two geos, two channels, one control; a known linear-ish response."""
    rng = np.random.default_rng(seed)
    G, T, C = 2, n_days, 2
    t = np.arange(T)
    spend = np.zeros((G, T, C))
    spend[:, :, 0] = 1000 * (1 + np.sin(t / 9.0))[None, :] * np.array([[1.0], [0.5]])
    spend[:, :, 1] = 400 * (1 + np.cos(t / 23.0))[None, :] * np.array([[0.6], [1.0]])
    spend *= rng.uniform(0.7, 1.3, spend.shape)
    ctrl = (10 + np.sin(t / 50.0))[None, :, None].repeat(G, axis=0)
    base = 20000 + 2000 * np.sin(2 * np.pi * t / 365.25)
    kpi = base[None, :] / G + 1.5 * spend[:, :, 0] + 0.8 * spend[:, :, 1] + 300 * ctrl[:, :, 0]
    kpi += rng.normal(0, 200, kpi.shape)
    obs = np.ones((G, T), bool)
    if not observed:
        obs[1, 30:33] = False  # three unobserved days in one week
        obs[0, 70:77] = False  # a whole unobserved week (days 70..76 = week 10)
    return MMMDataset(
        dates=[date(2023, 1, 2) + timedelta(days=i) for i in range(T)],
        geos=["US-CA", "US-NY"],
        channels=["meta", "search"],
        kpi=kpi,
        spend=spend,
        population=np.array([2.0, 1.0]),
        controls=ctrl,
        control_names=["price"],
        kpi_observed=obs,
        geo_coverage={"meta": 1.0, "search": 0.8},
    )


REVENUE = {"name": "revenue", "is_revenue": True}


def test_weekly_sums_geos_and_days_and_handles_gaps() -> None:
    ds = _dataset(n_days=7 * 20 + 3, observed=False)
    w = weekly(ds)
    assert w.n == 20 and w.dates[1] - w.dates[0] == timedelta(days=7)
    assert any("dropped the last 3" in m for m in w.warnings)
    # meta fully placed; search coverage 0.8 is undone
    np.testing.assert_allclose(w.spend[0, 0], ds.spend[:, :7, 0].sum())
    np.testing.assert_allclose(w.spend[0, 1], ds.spend[:, :7, 1].sum() / 0.8)
    # week 4 (days 28..34): geo 1 has 3 unobserved days, scaled up from the other 4
    g1 = ds.kpi[1, 28:35][ds.kpi_observed[1, 28:35]].sum() * 7 / 4
    np.testing.assert_allclose(w.kpi[4], ds.kpi[0, 28:35].sum() + g1)
    # week 10 of geo 0 is filled from weeks 9 and 11
    g0 = (ds.kpi[0, 63:70].sum() + ds.kpi[0, 77:84].sum()) / 2
    np.testing.assert_allclose(w.kpi[10], g0 + ds.kpi[1, 70:77].sum())
    assert any("scaled up" in m for m in w.warnings) and any("filled" in m for m in w.warnings)
    # controls: population-weighted, then the week's mean
    np.testing.assert_allclose(w.controls[0, 0], ds.controls[0, :7, 0].mean())


def test_decompose_recovers_trend_and_season() -> None:
    dates = [date(2022, 1, 3) + timedelta(days=7 * i) for i in range(156)]
    t = np.arange(156) * 7.0
    y = 100 + 0.05 * t + 10 * np.sin(2 * np.pi * t / 365.25)
    d = decompose(dates, y)
    np.testing.assert_allclose(d["trend"] + d["season"], y, atol=1e-8)
    np.testing.assert_allclose(d["trend"], 100 + 0.05 * t, atol=1e-8)


def test_experiments_become_lift_studies() -> None:
    ds = _dataset()
    w = weekly(ds)
    window = (0, w.n - 1)
    base = {
        "kind": "go_dark",
        "kpi_name": "revenue",
        "start_date": "2023-06-05",
        "end_date": "2023-07-02",
    }
    exps = [
        {
            **base,
            "experiment_id": "a",
            "channel_id": "meta",
            "estimate": 5000.0,
            "unit": "incremental_kpi",
        },
        {**base, "experiment_id": "b", "channel_id": "meta", "estimate": 2.0, "unit": "roi"},
        {
            **base,
            "experiment_id": "c",
            "channel_id": "search",
            "estimate": 0.1,
            "unit": "relative_lift",
        },
        {
            **base,
            "experiment_id": "d",
            "channel_id": "tv",
            "estimate": 1.0,
            "unit": "incremental_kpi",
        },
        {
            **base,
            "experiment_id": "e",
            "channel_id": "meta",
            "estimate": 100.0,
            "unit": "incremental_kpi",
            "geo_ids": "US-NY",
        },
        {
            **base,
            "experiment_id": "f",
            "channel_id": "meta",
            "estimate": 1.0,
            "unit": "incremental_kpi",
            "start_date": "2021-01-04",
            "end_date": "2021-02-01",
        },
    ]
    kpi = KpiDefinition.model_validate(REVENUE)
    st, used, skipped = studies(ds, w, exps, ["meta", "search"], window, kpi)
    assert [u.experiment_id for u in used] == ["a", "b", "e"]
    assert {s.experiment_id for s in skipped} == {"c", "d", "f"}
    assert st[0]["lift_abs"] == 5000.0 and st[0]["scope"] == "immediate"
    days = [i for i, d in enumerate(ds.dates) if date(2023, 6, 5) <= d <= date(2023, 7, 2)]
    meta_spend = ds.spend[:, days, 0].sum()
    assert st[1]["lift_abs"] == pytest.approx(2.0 * meta_spend)
    ny = ds.spend[1, days, 0].sum()
    assert st[2]["lift_abs"] == pytest.approx(100.0 * meta_spend / ny)


def test_screen_is_deterministic_and_reports_pareto_models() -> None:
    ds = _dataset()
    space = {"min_candidates": 20}
    a = screen(ds, space, iterations=200, trials=2, seed=3)
    b = screen(ds, space, iterations=200, trials=2, seed=3)
    assert a.model_dump(exclude={"timing"}) == b.model_dump(exclude={"timing"})
    assert a.n_models == 400 and a.failed_fits == 0
    assert a.models and all(m.front <= a.pareto_fronts for m in a.models)
    errs = [m.objectives.error_score for m in a.models]
    assert errs == sorted(errs)
    m = a.models[0]
    assert set(m.hyperparameters) == {"meta", "search"}
    assert [t.term for t in m.decomposition] == [
        "(Intercept)",
        "trend",
        "season",
        "price",
        "meta",
        "search",
    ]
    for c in m.channels:
        assert c.roi == pytest.approx(c.contribution / c.spend)
        assert c.revenue_roi == c.roi  # revenue KPI
    assert m.objectives.mape_lift is None
    ScreenResult.model_validate_json(a.model_dump_json())  # the contract round-trips
    c = screen(ds, space, iterations=200, trials=2, seed=4)
    assert c.model_dump(exclude={"timing"}) != a.model_dump(exclude={"timing"})


def test_screen_with_experiments_scores_mape_lift() -> None:
    ds = _dataset()
    exp = {
        "experiment_id": "x",
        "channel_id": "meta",
        "kind": "go_dark",
        "kpi_name": "revenue",
        "start_date": "2023-06-05",
        "end_date": "2023-07-02",
        "estimate": 40000.0,
        "unit": "incremental_kpi",
    }
    r = screen(
        ds, {"min_candidates": 20}, iterations=200, trials=1, seed=1, experiments=[exp], kpi=REVENUE
    )
    assert [s.experiment_id for s in r.data.studies] == ["x"]
    m = r.models[0]
    assert m.objectives.mape_lift is not None and len(m.lift) == 1
    assert m.lift[0].mape == pytest.approx(abs(m.lift[0].modelled - 40000.0) / 40000.0)
    off = screen(
        ds,
        {"min_candidates": 20, "calibrate": False},
        iterations=50,
        trials=1,
        experiments=[exp],
        kpi=REVENUE,
    )
    assert off.data.studies == []


def test_screen_space_validation_and_errors() -> None:
    with pytest.raises(ValueError):
        ScreenSpace.model_validate({"default": {"theta": {"lo": 0.5, "hi": 0.1}}})
    with pytest.raises(ValueError):
        ScreenSpace.model_validate({"surprise": 1})
    ds = _dataset(n_days=7 * 6)
    with pytest.raises(ScreenError) as e:
        screen(ds, {}, iterations=10, trials=1)
    assert e.value.code == "E_SCREEN_WINDOW"


def test_weibull_screen_and_model_specs() -> None:
    ds = _dataset()
    r = screen(
        ds, {"adstock": "weibull_pdf", "min_candidates": 20}, iterations=200, trials=1, seed=2
    )
    m = r.models[0]
    assert m.hyperparameters["meta"].shape is not None and m.hyperparameters["meta"].theta is None
    specs = to_model_specs(r, n=2, kpi="revenue")
    assert 1 <= len(specs) <= 2
    s = specs[0]
    assert [c.name for c in s.channels] == ["meta", "search"]
    lags = {c.adstock.max_lag for c in s.channels}
    assert len(lags) == 1
    lag = lags.pop()
    assert 7 <= lag <= 364 and lag % 7 == 0
    assert all(c.roi_prior is None for c in s.channels)
    assert s.controls == ["price"] and s.time_grain == "day" and s.seasonality == "knots"
    g = screen(ds, {"min_candidates": 20}, iterations=200, trials=1, seed=2)
    pri = to_model_specs(g, n=1, roi_priors=True, prior_sigma=0.3)[0]
    best = [m for m in g.models if m.top_in_cluster] or g.models
    for c, ch in zip(pri.channels, best[0].channels, strict=True):
        if ch.revenue_roi and ch.revenue_roi > 0:
            assert c.roi_prior.mu == pytest.approx(np.log(ch.revenue_roi))
            assert c.roi_prior.sigma == 0.3
    # the lag follows theta (weekly): theta^weeks first drops below 1%
    theta = max(best[0].hyperparameters[c].theta for c in ("meta", "search"))
    weeks = pri.channels[0].adstock.max_lag // 7
    if theta > 0:
        assert theta**weeks >= 0.01 * 0.999 or weeks == 1
        assert theta ** (weeks + 1) < 0.01 or weeks == 52


def test_specs_fit_on_the_core() -> None:
    """Screened specs are accepted by the Rust core and fit on the snapshot."""
    from caliper.engines.caliper_rust import ENGINE, arrays, model_config

    ds = _dataset(n_days=7 * 60)
    r = screen(ds, {"min_candidates": 20}, iterations=120, trials=1, seed=4)
    for spec in to_model_specs(r, n=2, kpi="revenue", roi_priors=True):
        model_config(spec)
        arrays(spec, ds)
    spec = to_model_specs(r, n=1, kpi="revenue")[0]
    spec.sampler.chains, spec.sampler.warmup, spec.sampler.draws = 1, 30, 10
    out = ENGINE.fit(spec, ds, seed=1)
    rois = [e for e in out.estimates if e.metric == "roi"]
    assert [e.channel for e in rois] == ["meta", "search"]
    assert all(np.isfinite(e.estimate) for e in rois)


def test_experiments_must_measure_the_snapshot_kpi() -> None:
    ds = _dataset()
    w = weekly(ds)
    window = (0, w.n - 1)
    base = {
        "kind": "go_dark",
        "channel_id": "meta",
        "start_date": "2023-06-05",
        "end_date": "2023-07-02",
    }
    orders = {**base, "experiment_id": "o", "kpi_name": "orders", "estimate": 500.0}
    orders_kpi = {**orders, "unit": "incremental_kpi"}
    rev_roi = {**base, "experiment_id": "r", "kpi_name": "revenue", "estimate": 2.0, "unit": "roi"}
    # a revenue screen doesn't take an orders lift as revenue
    rev = KpiDefinition.model_validate(REVENUE)
    _, used, skipped = studies(ds, w, [orders_kpi, rev_roi], ["meta"], window, rev)
    assert [u.experiment_id for u in used] == ["r"]
    assert skipped[0].experiment_id == "o" and "'orders'" in skipped[0].reason
    # without the KPI definition nothing can be checked, so nothing is used
    _, used, skipped = studies(ds, w, [orders_kpi, rev_roi], ["meta"], window, None)
    assert used == [] and len(skipped) == 2 and "unknown" in skipped[0].reason
    # an orders KPI: incremental orders as is; ROI (revenue) via revenue_per_kpi
    days = [i for i, d in enumerate(ds.dates) if date(2023, 6, 5) <= d <= date(2023, 7, 2)]
    meta_spend = ds.spend[:, days, 0].sum()
    o_roi = {**rev_roi, "experiment_id": "or", "kpi_name": "orders"}
    k = KpiDefinition(name="orders", is_revenue=False, revenue_per_kpi=50.0)
    st, used, _ = studies(ds, w, [orders_kpi, o_roi], ["meta"], window, k)
    assert [u.experiment_id for u in used] == ["o", "or"]
    assert st[0]["lift_abs"] == 500.0
    assert st[1]["lift_abs"] == pytest.approx(2.0 * meta_spend / 50.0)
    k = KpiDefinition(name="orders", is_revenue=False)
    _, used, skipped = studies(ds, w, [orders_kpi, o_roi], ["meta"], window, k)
    assert [u.experiment_id for u in used] == ["o"] and "revenue_per_kpi" in skipped[0].reason
    # skipped experiments are warnings of the screen
    r = screen(
        ds,
        {"min_candidates": 20},
        iterations=40,
        trials=1,
        experiments=[orders_kpi, rev_roi],
        kpi=REVENUE,
    )
    assert any("experiment o not used" in m for m in r.warnings)


def test_short_lift_studies_are_skipped() -> None:
    """A Monday-Friday test covers one weekly row: its effect can't be scaled
    to its days (Robyn would give an infinite lift and NaN MAPE)."""
    ds = _dataset()
    w = weekly(ds)
    exp = {
        "experiment_id": "short",
        "channel_id": "meta",
        "kind": "go_dark",
        "kpi_name": "revenue",
        "start_date": "2023-06-05",  # a Monday, a weekly row
        "end_date": "2023-06-09",
        "estimate": 1000.0,
        "unit": "incremental_kpi",
    }
    rev = KpiDefinition.model_validate(REVENUE)
    _, used, skipped = studies(ds, w, [exp], ["meta"], (0, w.n - 1), rev)
    assert used == [] and "fewer than two weekly rows" in skipped[0].reason
    # starting mid-week takes the row before: two rows, used
    mid = {**exp, "start_date": "2023-06-07", "end_date": "2023-06-16"}
    _, used, _ = studies(ds, w, [mid], ["meta"], (0, w.n - 1), rev)
    assert [u.experiment_id for u in used] == ["short"]
    r = screen(ds, {"min_candidates": 20}, iterations=40, trials=1, experiments=[exp], kpi=REVENUE)
    assert r.models and r.data.studies == [] and r.failed_fits == 0


def test_a_geo_without_observed_kpi_refuses_the_screen() -> None:
    ds = _dataset()
    ds.kpi_observed[1, :] = False
    with pytest.raises(ScreenError) as e:
        weekly(ds)
    assert e.value.code == "E_SCREEN_GEO_UNOBSERVED" and "US-NY" in str(e.value)
    with pytest.raises(ScreenError):
        screen(ds, {}, iterations=10, trials=1)


def test_specs_keep_each_channels_media_source() -> None:
    from caliper.engines.caliper_rust import arrays

    ds = _dataset()
    ds.exposure = np.zeros_like(ds.spend)
    ds.exposure[:, :, 0] = ds.spend[:, :, 0] * 120.0  # meta has impressions, search none
    r = screen(ds, {"min_candidates": 20, "use_exposure": True}, iterations=120, trials=1, seed=2)
    by = {c.channel_id: c.variable for c in r.models[0].channels}
    assert by == {"meta": "exposure", "search": "spend"}
    assert any("search has no exposure" in m for m in r.warnings)
    spec = to_model_specs(r, n=1)[0]
    cols = {c.name: c.exposure_column for c in spec.channels}
    assert cols == {"meta": "meta", "search": None}
    a = arrays(spec, ds)
    np.testing.assert_array_equal(a["media"][:, :, 0], ds.exposure[:, :, 0])
    np.testing.assert_array_equal(a["media"][:, :, 1], ds.spend[:, :, 1])
    # a spend-only screen gives spend-only specs, even when exposure exists
    r = screen(ds, {"min_candidates": 20}, iterations=60, trials=1, seed=2)
    spec = to_model_specs(r, n=1)[0]
    assert all(c.exposure_column is None for c in spec.channels)
    np.testing.assert_array_equal(arrays(spec, ds)["media"], ds.spend)


def test_weibull_lag_uses_the_screened_history() -> None:
    """Robyn's Weibull scale is a share of the series length: PDF shape 2,
    scale 0.1 over 156 weeks peaks late and carries on for ~39 weeks."""
    from _caliper_engine import screen_transform
    from caliper.screen.service import _max_lag

    space = ScreenSpace(adstock="weibull_pdf")
    h = ScreenChannelHyper(shape=2.0, scale=0.1, alpha=1.0, gamma=0.5, inflexion=None)
    impulse = np.zeros(156)
    impulse[0] = 1.0
    resp = np.asarray(screen_transform("weibull_pdf", impulse, shape=2.0, scale=0.1)["x_decayed"])
    expect = int(np.flatnonzero(resp >= 0.01 * resp.max()).max())
    assert expect == 39
    assert _max_lag(space, h, 156) == 39
    # and the cap
    h = ScreenChannelHyper(shape=2.0, scale=0.4, alpha=1.0, gamma=0.5, inflexion=None)
    assert _max_lag(space, h, 156) == 52


def test_bindings_reject_mismatched_arrays() -> None:
    import _caliper_engine as e

    with pytest.raises(ValueError, match="points"):
        e.screen_pareto_fronts(np.zeros(3), np.zeros(2), 5)
    with pytest.raises(ValueError, match="rows"):
        e.screen_lambda_seq(np.zeros((5, 2)), np.zeros(4))
    with pytest.raises(ValueError):
        e.screen_lambda_seq(np.zeros((5, 0)), np.zeros(5))
    with pytest.raises(ValueError, match="dimension"):
        e.screen_ridge(np.zeros((5, 2)), np.zeros(4), 1.0, np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="dimension"):
        e.screen_ridge(np.zeros((5, 2)), np.zeros(5), 1.0, np.zeros(1), np.zeros(2))


@pytest.mark.db
def test_cli_screen_end_to_end(tmp_path, db_engine, monkeypatch) -> None:  # noqa: ANN001
    import pyarrow as pa
    import pyarrow.parquet as pq
    from typer.testing import CliRunner

    from caliper.cli.main import app
    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace
    from caliper_sim.serve import main as sim

    ws = "ws_screen_e2e"
    with session_scope() as s:
        ensure_workspace(s, ws, "Screen tests", SafetyCaps())
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    demo = tmp_path / "demo"
    assert (
        sim(["export", "--world", "us_dtc", "--n-days", "364", "--out", str(demo), "--clean"]) == 0
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "experiment_id": "meta_lift",
                    "channel_id": "meta",
                    "kind": "platform_lift",
                    "start_date": date(2025, 6, 2),
                    "end_date": date(2025, 6, 29),
                    "geo_ids": None,
                    "kpi_name": "revenue",
                    "estimate": 50000.0,
                    "ci_low": None,
                    "ci_high": None,
                    "ci_level": 0.9,
                    "unit": "incremental_kpi",
                    "notes": None,
                },
                {
                    "experiment_id": "orders_lift",
                    "channel_id": "meta",
                    "kind": "platform_lift",
                    "start_date": date(2025, 6, 2),
                    "end_date": date(2025, 6, 29),
                    "geo_ids": None,
                    "kpi_name": "orders",
                    "estimate": 500.0,
                    "ci_low": None,
                    "ci_high": None,
                    "ci_level": 0.9,
                    "unit": "incremental_kpi",
                    "notes": None,
                },
            ]
        ),
        demo / "experiments.parquet",
    )
    runner = CliRunner()

    def cli(*args: str) -> tuple[int, dict]:
        res = runner.invoke(app, [*args, "--json"])
        return res.exit_code, json.loads(res.stdout)

    code, env = cli("data", "load", "-w", ws, str(demo))
    assert code == 0 and env["ok"], env["errors"]
    snap = env["data"]["snapshot_id"]
    space = tmp_path / "space.json"
    space.write_text(json.dumps({"min_candidates": 20}))
    code, env = cli(
        "screen",
        "-w",
        ws,
        "--snapshot",
        snap,
        "--space",
        str(space),
        "--iterations",
        "160",
        "--trials",
        "2",
        "--seed",
        "5",
    )
    assert code == 0 and env["ok"], env["errors"]
    res = ScreenResult.model_validate(env["data"]["result"])
    assert res.snapshot_id == snap and res.n_models == 320
    assert [s.experiment_id for s in res.data.studies] == ["meta_lift"]
    assert res.data.kpi_name == "revenue"
    assert [k.experiment_id for k in res.data.skipped_experiments] == ["orders_lift"]
    assert any("orders_lift" in w["message"] for w in env["warnings"])
    assert env["data"]["model_specs"][0]["kpi"] == "revenue"
    assert any("caliper fit --spec" in n for n in env["next_steps"])
    # the best screened spec fits on the Rust core through `caliper fit`
    spec = dict(env["data"]["model_specs"][0])
    spec["sampler"] = {"chains": 1, "warmup": 30, "draws": 10, "seed": 1}
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(spec))
    from service_testkit import agent_token

    tok = agent_token(ws)
    code, fitted = cli(
        "fit", "-w", ws, "--spec", str(spec_file), "--snapshot", snap, "--token", tok
    )
    assert code == 0 and fitted["ok"], fitted["errors"]
    assert env["data"]["model_specs"] and env["data"]["model_specs"][0]["time_grain"] == "day"
    code, out = cli("replay", env["data"]["run_id"])
    assert code == 0 and out["data"]["match"] is True, out

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"adstock": "nope"}))
    code, env = cli("screen", "-w", ws, "--snapshot", snap, "--space", str(bad))
    assert code == 1 and env["errors"][0]["code"] == "E_SCREEN_SPACE"

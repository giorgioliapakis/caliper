"""The Rust engine through the Engine contract and the run registry."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest

pytest.importorskip("_caliper_engine")

from caliper.contracts import ModelSpec  # noqa: E402
from caliper.engines import (  # noqa: E402
    ENGINES,
    MMMDataset,
    caliper_rust,  # noqa: E402
)


def _dataset(seed: int = 7, geos: int = 4, weeks: int = 52) -> MMMDataset:
    rng = np.random.default_rng(seed)
    channels = ["meta", "google"]
    pop = rng.uniform(2e5, 1e6, geos)
    spend = rng.uniform(100, 1000, (geos, weeks, 2)) * (rng.uniform(size=(geos, weeks, 2)) > 0.1)
    effect = 0.8 * spend.sum(-1) / (1 + spend.sum(-1) / 2000)
    kpi = pop[:, None] * 0.01 * (1 + 0.1 * rng.normal(size=(geos, weeks))) + effect
    controls = rng.normal(size=(geos, weeks, 1))
    start = date(2025, 1, 6)
    return MMMDataset(
        dates=[start + timedelta(weeks=i) for i in range(weeks)],
        geos=[f"g{i}" for i in range(geos)],
        channels=channels,
        kpi=kpi,
        spend=spend,
        population=pop,
        exposure=spend * rng.uniform(80, 120, 2),
        controls=controls,
        control_names=["price"],
    )


def _spec(**sampler) -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "channels": [
                {"name": "meta", "spend_column": "meta_spend"},
                {
                    "name": "google",
                    "spend_column": "google_spend",
                    "roi_prior": {"mu": 0.0, "sigma": 0.5},
                },
            ],
            "controls": ["price"],
            "sampler": {"chains": 2, "warmup": 200, "draws": 200, "seed": 3, **sampler},
        }
    )


def test_registered_as_rust_engine() -> None:
    e = ENGINES["caliper"]
    assert e.implementation == "rust" and e.version()
    from caliper.runs import PLUGINS

    assert "caliper.engines.caliper_rust" in PLUGINS


def test_fit_gives_roi_mroi_contribution_and_decay_with_90pct_intervals() -> None:
    out = caliper_rust.ENGINE.fit(_spec(), _dataset())
    metrics = {(e.metric, e.channel) for e in out.estimates}
    assert metrics == {
        (m, c) for m in ("roi", "mroi", "contribution", "adstock_decay") for c in ("meta", "google")
    }
    for e in out.estimates:
        assert e.ci_level == 0.9 and e.ci_low <= e.estimate <= e.ci_high
    assert out.draws["roi"].shape == (2, 200, 2)
    d = out.diagnostics
    assert d.rhat_max is not None and d.ess_bulk_min is not None and d.divergences is not None


def test_same_seed_is_bit_identical_and_a_new_seed_differs() -> None:
    data, spec = _dataset(), _spec()
    a = caliper_rust.ENGINE.fit(spec, data)
    b = caliper_rust.ENGINE.fit(spec, data)
    for k in a.draws:
        assert np.array_equal(a.draws[k], b.draws[k]), k
    assert a.estimates == b.estimates
    c = caliper_rust.ENGINE.fit(spec, data, seed=4)
    assert not np.array_equal(a.draws["roi"], c.draws["roi"])


def test_runner_replays_to_the_same_hash() -> None:
    from caliper.contracts import Actor, RunKind
    from caliper.manifest import build_manifest
    from caliper.runs import RUNNERS

    data = _dataset()
    manifest = build_manifest(
        RunKind.FIT,
        caliper_rust.engine_info(),
        Actor(kind="system", id="test"),
        spec=_spec(),
        seeds={"engine": 11},
        data_snapshot_id="snap_test",
    )
    first = caliper_rust._run(manifest, data)
    again = caliper_rust._run(manifest, data)
    assert first.result_hash == again.result_hash
    assert RUNNERS["caliper"] is caliper_rust.caliper_runner


def test_holdout_and_unobserved_kpi_are_separate_masks() -> None:
    data = _dataset()
    data.kpi_observed = np.ones(data.kpi.shape, dtype=bool)
    data.kpi_observed[0, 3] = False
    data.kpi[0, 3] = np.nan  # a dropout: the value is unknown, not zero
    spec = _spec()
    spec.holdout.last_n_periods = 4
    a = caliper_rust.arrays(spec, data)
    assert a["holdout"][:, -4:].all() and a["holdout"].sum() == 4 * 4
    assert a["kpi_observed"][0, 3] == 0 and a["kpi_observed"].sum() == data.kpi.size - 1
    out = caliper_rust.ENGINE.fit(spec, data)
    assert all(np.isfinite(e.estimate) for e in out.estimates)


def test_unobserved_values_do_not_change_the_fit() -> None:
    spec = _spec()
    fits = []
    for fill in (np.nan, 1e12):
        data = _dataset()
        data.kpi_observed = np.ones(data.kpi.shape, dtype=bool)
        data.kpi_observed[1, 10:20] = False
        data.kpi[1, 10:20] = fill
        fits.append(caliper_rust.ENGINE.fit(spec, data))
    assert fits[0].estimates == fits[1].estimates


def test_nan_kpi_without_a_mask_is_refused() -> None:
    data = _dataset()
    data.kpi[0, 0] = np.nan
    with pytest.raises(caliper_rust.UnsupportedSpecError, match="kpi_observed"):
        caliper_rust.ENGINE.fit(_spec(), data)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: setattr(s.channels[0].adstock, "family", "weibull_cdf"), "adstock"),
        (lambda s: setattr(s.channels[0].saturation, "family", "logistic"), "saturation"),
        (lambda s: setattr(s.channels[0].adstock, "max_lag", 3), "max_lag"),
        (lambda s: setattr(s, "seasonality", "fourier"), "fourier"),
        (lambda s: setattr(s, "kpi_is_revenue", False), "revenue_per_kpi"),
    ],
)
def test_unsupported_specs_are_rejected(change, message) -> None:
    spec = _spec()
    change(spec)
    with pytest.raises(caliper_rust.UnsupportedSpecError, match=message):
        caliper_rust.ENGINE.fit(spec, _dataset())


def _daily(days: int, launch_day: int, seed: int = 5) -> MMMDataset:
    """Daily data, three geos: meta spends throughout, `new` only from `launch_day` on."""
    rng = np.random.default_rng(seed)
    spend = rng.uniform(100, 1000, (3, days, 2))
    spend[:, :launch_day, 1] = 0.0
    start = date(2023, 4, 11)
    return MMMDataset(
        dates=[start + timedelta(days=i) for i in range(days)],
        geos=["g0", "g1", "g2"],
        channels=["meta", "new"],
        kpi=5000 + spend.sum(-1) + rng.normal(0, 50, (3, days)),
        spend=spend,
        population=np.array([3e5, 5e5, 7e5]),
    )


def _two_channel_spec() -> ModelSpec:
    return ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "time_grain": "week",
            "channels": [{"name": c, "spend_column": f"{c}_spend"} for c in ("meta", "new")],
            "sampler": {"chains": 1, "warmup": 50, "draws": 50, "seed": 1},
        }
    )


def test_a_channel_with_no_spend_in_the_fitted_weeks_is_refused_with_its_name() -> None:
    """D627: a channel that launched in the partial week the weekly fit drops (the dev
    rehearsal's dtc short-history world) reached the core, which stopped with "media
    channel 0 is all zeros". It is refused before anything runs, naming the channel."""
    from caliper.engines.checks import conform
    from caliper.engines.errors import FitInputError, NoSpendChannelError

    spec = _two_channel_spec()
    # 180 days: 25 whole weeks are fitted, the last 5 days dropped; `new` spends only
    # in those 5 days
    wk, agg = conform(spec, _daily(180, launch_day=176))
    assert agg["weeks"] == 25 and wk.spend[:, :, 1].sum() == 0
    for call in (caliper_rust.ENGINE.validate, caliper_rust.ENGINE.fit):
        with pytest.raises(NoSpendChannelError) as err:
            call(spec, wk)
        assert isinstance(err.value, FitInputError)
        assert err.value.code == "E_CHANNEL_NO_SPEND"
        assert "'new'" in str(err.value) and "'meta'" not in str(err.value)
        assert "'new' has no spend in the 25 periods" in str(err.value)
        assert "Leave the channel out" in (err.value.hint or "")
    # once the channel has spent in a fitted week, the same spec fits
    wk2, _ = conform(spec, _daily(180, launch_day=150))
    caliper_rust.ENGINE.validate(spec, wk2)
    assert np.isfinite(caliper_rust.ENGINE.fit(spec, wk2).draws["roi"]).all()


def test_a_channel_with_spend_but_no_exposure_is_refused() -> None:
    """The model's media is the channel's exposure when it names one: none there, and the
    core has nothing to fit, so it is refused the same way, saying which is missing (D627)."""
    from caliper.engines.errors import NoSpendChannelError

    data = _dataset()
    data.exposure[:, :, 0] = 0.0
    spec = _spec()
    spec.channels[0].exposure_column = "meta_impressions"
    with pytest.raises(NoSpendChannelError, match="'meta' has spend but no exposure"):
        caliper_rust.ENGINE.validate(spec, data)
    data.spend[:, :, 1] = 0.0
    with pytest.raises(NoSpendChannelError, match="no exposure .*; 'google' has no spend"):
        caliper_rust.ENGINE.validate(spec, data)


def _calibrated(spec: ModelSpec, channel: str, start: date, end: date) -> ModelSpec:
    body = spec.model_dump(mode="json")
    period = {"start": str(start), "end": str(end)}
    for c in body["channels"]:
        if c["name"] == channel:
            c["calibration"] = {
                "periods": [period],
                "roi": 1.5,
                "roi_se": 0.3,
                "experiments": [
                    {
                        "experiment_id": "t1",
                        "period": period,
                        "roi": 1.5,
                        "roi_se": 0.3,
                        "weight": 1.0,
                    }
                ],
            }
    return ModelSpec.model_validate(body)


def test_a_calibrated_channel_with_no_spend_in_its_test_weeks_is_refused_with_its_name() -> None:
    """D628: a calibrated channel that spent in the fit but not in its ROI calibration
    period passed `validate` and reached the core, which stopped with "media channel 1 has
    no spend in its ROI calibration period" (an index, not a name). It is refused first,
    by both `validate` and `fit`, naming the channel and the test's dates."""
    from caliper.engines.errors import FitInputError, NoSpendChannelError

    data = _dataset()
    data.spend[:, 10:15, 1] = 0.0  # google is dark in weeks 10-14, where its test ran
    assert data.spend[:, :, 1].sum() > 0
    spec = _calibrated(_spec(), "google", data.dates[10], data.dates[14] + timedelta(days=6))
    for call in (caliper_rust.ENGINE.validate, caliper_rust.ENGINE.fit):
        with pytest.raises(NoSpendChannelError) as err:
            call(spec, data)
        assert isinstance(err.value, FitInputError)
        assert err.value.code == "E_CHANNEL_NO_SPEND"
        msg = str(err.value)
        assert "'google' has spend, but none in its ROI calibration period" in msg
        assert f"{data.dates[10]} to {data.dates[14] + timedelta(days=6)}: 5 fitted periods" in msg
        assert "media channel" not in msg and "'meta'" not in msg
        assert "test's dates" in (err.value.hint or "")
    # spend in one of the test's weeks is enough: the same spec fits
    data.spend[0, 12, 1] = 500.0
    caliper_rust.ENGINE.validate(spec, data)
    assert np.isfinite(caliper_rust.ENGINE.fit(spec, data).draws["roi"]).all()


def test_bad_spend_values_are_not_called_no_spend() -> None:
    """Missing or negative spend is bad data, not a dormant channel: `require_spend` leaves
    it to the checks that name it rather than advising to drop the channel (D627)."""
    from caliper.engines.errors import NoSpendChannelError

    for bad in (np.nan, -1.0):
        data = _dataset()
        data.spend[:, :, 0] = 0.0
        data.spend[0, 0, 0] = bad
        caliper_rust.require_spend(_spec(), data)  # not refused here
        with pytest.raises(ValueError) as err:
            caliper_rust.ENGINE.validate(_spec(), data)
        assert not isinstance(err.value, NoSpendChannelError)


@pytest.mark.db
def test_caliper_fit_recorded_then_replayed_via_cli(db_engine, tmp_path, monkeypatch) -> None:
    """A fit recorded through `caliper fit` (the one pipeline every engine goes through)
    replays bit-identically, and its manifest records the input mapping (D160)."""
    import uuid

    from typer.testing import CliRunner

    from caliper import analyses
    from caliper.cli.main import app
    from caliper.contracts import Actor
    from caliper.data.load import LOAD_ENGINE
    from caliper.datasets import freeze
    from caliper.db import session_scope

    def cli(*args):
        r = CliRunner().invoke(app, [*args, "--json"], env={"CALIPER_TOKEN": ""})
        return r.exit_code, json.loads(r.stdout)

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path}")
    ws = f"ws_rust_{uuid.uuid4().hex[:6]}"
    code, env = cli("workspace", "create", ws, "--admin", "a@example.com")
    assert code == 0, env
    token = env["data"]["admin_token"]
    with session_scope() as s:
        snap = freeze(s, _dataset(seed=21), ws)
        analyses.record(
            s, LOAD_ENGINE, snap, Actor(kind="system", id="test"), workspace_id=ws,
            params={"origin": "test"}, reason="test load",
        )  # fmt: skip
    spec = _spec()
    spec.sampler.seed = 5
    (tmp_path / "spec.json").write_text(spec.model_dump_json())
    code, fit = cli(
        "fit", "--spec", str(tmp_path / "spec.json"), "--snapshot", snap, "-w", ws,
        "--token", token,
    )  # fmt: skip
    assert code == 0, fit
    run_id = fit["data"]["run_id"]
    code, shown = cli("runs", "show", run_id)
    params = shown["data"]["manifest"]["params"]
    assert params["input_mapping"] == caliper_rust.INPUT_MAPPING_VERSION
    code, env = cli("replay", run_id)
    assert code == 0, env
    assert env["data"]["match"] is True
    assert env["data"]["replay_hash"] == fit["data"]["result_hash"]


# --- region-specific seasonality (D626, D627) --------------------------------------------------


#: the setting D626 tuned and held out, and D627 confirmed and adopted as the default
TUNED_HARMONICS = 2


@pytest.fixture
def region_season(monkeypatch):
    monkeypatch.setattr(caliper_rust, "GEO_SEASON_HARMONICS", TUNED_HARMONICS)


def test_region_seasonality_is_on_by_default_on_long_windows() -> None:
    """D627 adopted D626's setting: two yearly harmonics, HalfNormal(1.0) spreads, on fits
    with at least 78 training weeks; shorter windows keep master's model."""
    assert caliper_rust.GEO_SEASON_HARMONICS == TUNED_HARMONICS
    assert caliper_rust.GEO_SEASON_XI_SCALE == 1.0
    assert caliper_rust.GEO_SEASON_MIN_WEEKS == 78
    long = _dataset(weeks=caliper_rust.GEO_SEASON_MIN_WEEKS + 30)
    gs = caliper_rust.calibrated_config(_spec(), long)["geo_seasonality"]
    assert gs["n_terms"] == 2 * TUNED_HARMONICS
    assert gs["xi"] == [{"dist": "half_normal", "scale": 1.0}] * (2 * TUNED_HARMONICS)
    short = _dataset(weeks=caliper_rust.GEO_SEASON_MIN_WEEKS - 1)
    assert "geo_seasonality" not in caliper_rust.calibrated_config(_spec(), short)
    assert caliper_rust.ENGINE.version().endswith("+r6")


def test_geo_seasonality_is_yearly_fourier_on_long_windows_only(region_season) -> None:
    from caliper.engines.caliper_rust import (
        GEO_SEASON_MIN_WEEKS,
        calibrated_config,
        geo_seasonality,
    )

    GEO_SEASON_HARMONICS = caliper_rust.GEO_SEASON_HARMONICS
    long = _dataset(weeks=GEO_SEASON_MIN_WEEKS)
    gs = calibrated_config(_spec(), long)["geo_seasonality"]
    p = 2 * GEO_SEASON_HARMONICS
    assert gs["n_terms"] == p and len(gs["xi"]) == p
    assert all(x["dist"] == "half_normal" and x["scale"] > 0 for x in gs["xi"])
    b = np.asarray(gs["basis"]).reshape(len(long.dates), p)
    # sine and cosine pairs of the calendar's yearly phase, from each period's date
    day = np.array([d.toordinal() for d in long.dates], float)
    for k in range(GEO_SEASON_HARMONICS):
        ph = 2 * np.pi * (k + 1) * day / 365.25
        assert np.allclose(b[:, 2 * k], np.sin(ph)) and np.allclose(b[:, 2 * k + 1], np.cos(ph))
    # too short to tell a yearly cycle from a trend, or a constant baseline: none
    assert "geo_seasonality" not in calibrated_config(
        _spec(), _dataset(weeks=GEO_SEASON_MIN_WEEKS - 1)
    )
    flat = _spec().model_copy(update={"seasonality": "none", "knots": None})
    assert geo_seasonality(flat, long.dates) is None
    # model_config alone (no dates) never has it
    assert "geo_seasonality" not in caliper_rust.model_config(_spec())


def test_region_seasonality_counts_trained_weeks_and_refits_keep_it(region_season) -> None:
    from caliper.contracts.spec import Holdout
    from caliper.engines.caliper_rust import (
        GEO_SEASON_MIN_WEEKS,
        region_seasonality_as,
        region_seasonality_on,
    )

    n = GEO_SEASON_MIN_WEEKS
    long, short = _dataset(weeks=n + 13).dates, _dataset(weeks=n - 1).dates
    assert region_seasonality_on(_spec(), long)
    # the spec's own holdout isn't training data: 78 + 13 weeks with 13 held out is 78
    held = _spec().model_copy(update={"holdout": Holdout(last_n_periods=13)})
    assert region_seasonality_on(held, long)
    held = _spec().model_copy(update={"holdout": Holdout(last_n_periods=14)})
    assert not region_seasonality_on(held, long)
    # a check refitting part of the history keeps the full fit's decision, both ways
    with region_seasonality_as(_spec(), long):
        assert region_seasonality_on(_spec(), short)
        assert "geo_seasonality" in caliper_rust.calibrated_config(_spec(), _dataset(weeks=n - 1))
    with region_seasonality_as(_spec(), short):
        assert not region_seasonality_on(_spec(), long)
    assert not region_seasonality_on(_spec(), short)
    flat = _spec().model_copy(update={"seasonality": "none", "knots": None})
    with region_seasonality_as(_spec(), long):
        assert not region_seasonality_on(flat, long)


def _seasonal_world(seed: int = 3, geos: int = 6, weeks: int = 104):
    """Half the geos peak in summer, half in winter (the shared seasonality cancels); one
    channel's spend follows the summer geos' season in every geo, and has no effect."""
    rng = np.random.default_rng(seed)
    start = date(2024, 1, 1)
    dates = [start + timedelta(weeks=i) for i in range(weeks)]
    ph = 2 * np.pi * np.array([d.toordinal() for d in dates]) / 365.25
    sign = np.where(np.arange(geos) % 2 == 0, 1.0, -1.0)
    pop = rng.uniform(2e5, 6e5, geos)
    real = rng.uniform(300, 900, (geos, weeks)) * (rng.uniform(size=(geos, weeks)) > 0.15)
    null = 600 * (1 + 0.9 * np.sin(ph))[None, :] * (1 + 0.3 * sign[:, None]) + rng.uniform(
        0, 50, (geos, weeks)
    )
    season = 0.35 * sign[:, None] * np.sin(ph)[None, :]
    kpi = pop[:, None] * 0.01 * (1 + season + 0.03 * rng.normal(size=(geos, weeks)))
    kpi = kpi + 1.5 * real / (1 + real / 1500)
    spend = np.stack([real, null], axis=-1)
    ds = MMMDataset(
        dates=dates,
        geos=[f"g{i}" for i in range(geos)],
        channels=["real", "null"],
        kpi=kpi,
        spend=spend,
        population=pop,
    )
    spec = ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "channels": [
                {"name": "real", "spend_column": "real_spend"},
                {"name": "null", "spend_column": "null_spend"},
            ],
            "knots": weeks // 4,
            "sampler": {"chains": 2, "warmup": 300, "draws": 300, "seed": 5},
        }
    )
    return spec, ds


def test_geo_seasonality_keeps_a_regions_season_out_of_media(region_season, monkeypatch) -> None:
    """A channel with no effect whose spend moves with some regions' own season: with
    every region sharing one time effect it is credited with that season's swing; with
    region-specific seasonality it isn't (D626)."""
    spec, ds = _seasonal_world()
    on = caliper_rust.ENGINE.fit(spec, ds)
    names = list(on.extra["param_names"])
    assert any(n.startswith("season_xi.") for n in names)
    assert any(n.startswith("season_dev.") for n in names)
    monkeypatch.setattr(caliper_rust, "GEO_SEASON_HARMONICS", 0)
    off = caliper_rust.ENGINE.fit(spec, ds)
    assert not any(n.startswith("season_") for n in off.extra["param_names"])
    roi = {k: np.median(np.asarray(f.draws["roi"])[..., 1]) for k, f in (("on", on), ("off", off))}
    real = {k: np.median(np.asarray(f.draws["roi"])[..., 0]) for k, f in (("on", on), ("off", off))}
    assert roi["off"] > 3 * roi["on"], roi
    # the null's posterior sits under the ROI prior's pull (median 1.2), well under the
    # real channel's, and the real channel's own estimate doesn't move
    assert roi["on"] < 0.4 * real["on"], (roi, real)
    assert abs(real["on"] / real["off"] - 1) < 0.2, real

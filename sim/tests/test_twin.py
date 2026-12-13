"""Brand twins (D680): a dataset's shape is read faithfully, twins are deterministic per
salt and different across salts, carry no brand ids, refuse what they can't simulate,
and look like the brand when read back the same way."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from caliper_sim.backend import SimulatedWorldBackend
from caliper_sim.brands.presets import preset
from caliper_sim.export import PROVISIONAL_DAYS, export_world
from caliper_sim.serve import main
from caliper_sim.twin import (
    BrandShape,
    TwinUnsupportedError,
    compare,
    describe,
    read_shape,
    twin_config,
    twin_set,
    twin_shape,
)
from caliper_sim.twin.shape import infer_type


@pytest.fixture(scope="module")
def brand(tmp_path_factory):  # noqa: ANN001, ANN201
    b = preset("us_dtc", n_days=400)
    world = SimulatedWorldBackend(b.world).world
    out = tmp_path_factory.mktemp("brand") / "us_dtc"
    export_world(b, world, out, warts=False)
    return b, world, out


@pytest.fixture(scope="module")
def shape(brand) -> BrandShape:  # noqa: ANN001
    return read_shape(brand[2])


@pytest.mark.parametrize(
    ("cid", "name", "platform", "has_geo", "want"),
    [
        ("google_search", "Google Search", "google", True, ("generic_search", "name")),
        ("google_brand_search", None, "google", True, ("brand_search", "name")),
        ("youtube", None, "google", True, ("online_video", "name")),
        ("ctv", None, None, False, ("online_video", "name")),
        ("tv_national", None, None, False, ("linear_tv", "name")),
        ("meta", "Meta", "meta", True, ("paid_social", "name")),
        ("podcasts", None, None, False, ("audio", "name")),
        ("channel_7", None, "amazon", True, ("retail_media", "platform")),
        ("channel_8", None, None, False, ("linear_tv", "default")),
        ("channel_9", None, None, True, ("paid_social", "default")),
        ("connected_tv", None, None, False, ("online_video", "name")),
        ("google_brand", None, "google", True, ("brand_search", "name")),
        ("brand_awareness", None, "meta", True, ("paid_social", "platform")),
        ("research_panel", None, None, True, ("paid_social", "default")),
        ("alternative_media", None, None, True, ("paid_social", "default")),
        ("youtube_brand", None, "google", True, ("online_video", "name")),
        ("display_brand", None, "google", True, ("display", "name")),
        ("bing_brand_search", None, "microsoft", True, ("brand_search", "name")),
    ],
)
def test_channel_types_are_read_from_names_then_platforms(
    cid, name, platform, has_geo, want
) -> None:  # noqa: ANN001
    assert infer_type(cid, name, platform, has_geo) == want


def test_the_shape_is_the_datasets(brand, shape: BrandShape) -> None:  # noqa: ANN001
    b, world, _ = brand
    cfg = b.world
    assert shape.n_geos == len(cfg.geos)
    assert {c.channel_id for c in shape.channels} == {c.channel_id for c in cfg.channels}
    assert sum(c.spend_share for c in shape.channels) == pytest.approx(1.0)
    assert shape.kpi.is_revenue and shape.kpi.yearly_amplitude is not None
    # spend shares against the world's own media table over the complete range
    m = world.media.to_pandas()
    m = m[
        (m["date"] >= shape.start) & (m["date"] < shape.start + np.timedelta64(shape.n_days, "D"))
    ]
    by = m.groupby("channel_id")["spend"].sum()
    for c in shape.channels:
        assert c.spend_share == pytest.approx(by[c.channel_id] / by.sum(), abs=0.01)
    kinds = {c.channel_id: cfg.channels[i].spend_policy.kind for i, c in enumerate(cfg.channels)}
    for c in shape.channels:
        if kinds[c.channel_id] == "random_flights":
            assert c.on_share < 0.95
    # the yearly season peaks where the world's does (day 335 plus the media's pull)
    assert abs(shape.kpi.yearly_peak_day - cfg.baseline.yearly_peak_day) < 45
    assert shape.kpi.geo_noise_sd > 0
    # no region ids or names in the shape: only populations and KPI shares
    flat = json.dumps(shape.to_dict())
    assert not any(g.geo_id in flat or g.name in flat for g in cfg.geos)
    assert BrandShape.from_dict(json.loads(json.dumps(shape.to_dict()))) == shape
    text = describe(shape)
    assert any("treated as" in line for line in text)


def test_twins_are_fixed_by_their_salt_and_differ_across_salts(shape: BrandShape) -> None:
    a = twin_config(shape, "salt-a", 0).config.canonical_json()
    assert twin_config(shape, "salt-a", 0).config.canonical_json() == a
    assert twin_config(shape, "salt-b", 0).config.canonical_json() != a
    assert twin_config(shape, "salt-a", 1).config.canonical_json() != a
    with pytest.raises(ValueError, match="salt"):
        twin_config(shape, "", 0)


def test_a_twin_copies_the_shape_and_carries_no_brand_ids(shape: BrandShape) -> None:
    t = twin_config(shape, "salt-a", 0)
    cfg = t.config
    assert cfg.n_days == shape.n_days + PROVISIONAL_DAYS and cfg.start_date == shape.start
    assert [g.geo_id for g in cfg.geos] == [f"R{i + 1:03d}" for i in range(shape.n_geos)]
    assert [c.channel_id for c in cfg.channels] == [c.channel_id for c in shape.channels]
    for ch, c in zip(cfg.channels, shape.channels, strict=True):
        assert ch.mean_daily_spend == pytest.approx(c.mean_daily_spend)
        assert ch.has_geo == c.has_geo
    assert 0.25 <= t.media_share <= 0.6  # the dtc model's media-share range
    assert set(t.types) == {c.channel_id for c in shape.channels}
    # Black Friday on the brand's calendar, not the template's
    from caliper_sim.worlds.business import black_friday

    bf = [p.start_day for p in cfg.promos if p.days == 5]
    assert bf and all(
        black_friday((shape.start + timedelta(days=d)).year) == shape.start + timedelta(days=d)
        for d in bf
    )
    # region order is the salt's, not the dataset's
    pops = [g.population for g in cfg.geos]
    assert pops != sorted(pops) and pops != [
        g.population for g in twin_config(shape, "salt-b", 0).config.geos
    ]


def test_returns_stay_plausible_for_a_brand_that_spends_little(shape: BrandShape) -> None:
    d = shape.to_dict()
    # 1% of revenue on media (the KPI raised to match): types' ranges cap media's share
    d["kpi"]["mean_daily"] = shape.kpi.mean_daily * shape.spend_to_kpi / 0.01
    d["spend_to_kpi"] = 0.01
    t = twin_config(BrandShape.from_dict(d), "salt-a", 0)
    from caliper_sim.worlds.business import CHANNEL_TYPES

    w = np.array([c.mean_daily_spend * (c.last_day - c.first_day + 1) for c in shape.channels])
    w = w / w.sum()
    hi = sum(wi * CHANNEL_TYPES[c.type].roi.hi for wi, c in zip(w, shape.channels, strict=True))
    assert t.media_share == pytest.approx(0.01 * hi)  # clamped to the types' top
    avg = sum(wi * t.roi_targets[c.channel_id] for wi, c in zip(w, shape.channels, strict=True))
    assert avg == pytest.approx(hi, rel=1e-6)


def test_a_declining_brand_keeps_a_baseline(shape: BrandShape) -> None:
    d = shape.to_dict()
    d["n_days"] = 1095
    d["kpi"]["trend_per_year"] = -0.3
    cfg = twin_config(BrandShape.from_dict(d), "salt-a", 0).config
    assert 1 + cfg.baseline.trend_per_year * cfg.n_days / 365.25 >= 0.29


def test_a_count_kpi_is_refused_for_now(shape: BrandShape) -> None:
    d = shape.to_dict()
    d["kpi"]["is_revenue"] = False
    with pytest.raises(TwinUnsupportedError):
        twin_config(BrandShape.from_dict(d), "salt-a", 0)


def test_a_calibrated_twin_reads_back_like_its_brand(shape: BrandShape, tmp_path: Path) -> None:
    (t,) = twin_set(shape, "salt-c", 1, workdir=tmp_path / "w")
    got = twin_shape(t, tmp_path / "t")
    c = compare(shape, got)
    assert c["regions"]["twin"] == c["regions"]["brand"]
    assert c["days"]["twin"] == c["days"]["brand"]
    assert c["kpi_mean_daily"]["twin"] == pytest.approx(c["kpi_mean_daily"]["brand"], rel=0.1)
    assert c["spend_to_kpi"]["twin"] == pytest.approx(c["spend_to_kpi"]["brand"], rel=0.1)
    assert 0.5 <= c["kpi_noise_sd"]["twin"] / c["kpi_noise_sd"]["brand"] <= 2.0
    assert 0.75 <= c["kpi_geo_noise_sd"]["twin"] / c["kpi_geo_noise_sd"]["brand"] <= 1.33
    assert abs(c["kpi_weekly_amplitude"]["twin"] - c["kpi_weekly_amplitude"]["brand"]) <= 0.03
    assert abs(c["kpi_yearly_amplitude"]["twin"] - c["kpi_yearly_amplitude"]["brand"]) <= 0.1
    for v in c["channels"].values():
        assert v["spend_share"]["twin"] == pytest.approx(v["spend_share"]["brand"], abs=0.02)
        assert abs(v["on_share"]["twin"] - v["on_share"]["brand"]) <= 0.3


def test_the_twin_command(brand, tmp_path: Path, capsys) -> None:  # noqa: ANN001
    assert main(["twin", str(brand[2]), "--salt", "cli", "--n", "1", "--out", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and len(out["data"]["twins"]) == 1 and out["data"]["described"]
    assert (tmp_path / "shape.json").exists() and (tmp_path / "twins" / "0.json").exists()
    for bad in (["--type", "meta=nope"], ["--type", "nosuch=linear_tv"]):
        assert main(["twin", str(brand[2]), "--salt", "cli", *bad]) == 1
        assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "E_TWIN_SHAPE"
    assert main(["twin", str(brand[2]), "--salt", " "]) == 1
    assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "E_TWIN_SALT"


def test_a_shape_reads_through_the_exports_warts(tmp_path: Path) -> None:
    """KPI gaps, an unplaced share of spend and channels that end early: the shape still
    reads, and a region's KPI share isn't shrunk by its missing days."""
    b = preset("us_dtc", n_days=200)
    world = SimulatedWorldBackend(b.world).world
    export_world(b, world, tmp_path / "w", warts=True)
    s = read_shape(tmp_path / "w")
    assert s.kpi.observed_share < 1.0
    assert sum(s.geo_kpi_share) == pytest.approx(1.0)
    # the region with the gap keeps its share: the same world read without warts agrees
    export_world(b, world, tmp_path / "clean", warts=False)
    clean = read_shape(tmp_path / "clean")
    assert np.allclose(s.geo_kpi_share, clean.geo_kpi_share, rtol=0.02)
    assert s.kpi.yearly_amplitude is None  # under 300 days


def test_a_single_region_brand_gets_its_national_noise(shape: BrandShape, tmp_path: Path) -> None:
    """One region: no region-level read, so the national residual sets the twin's noise."""
    d = shape.to_dict()
    d |= {"n_geos": 1, "geo_population": [sum(shape.geo_population)], "geo_kpi_share": [1.0]}
    d["kpi"]["geo_noise_sd"] = None
    d["kpi"]["noise_sd"] = 0.08
    one = BrandShape.from_dict(d)
    (t,) = twin_set(one, "salt-n", 1, workdir=tmp_path / "w")
    got = twin_shape(t, tmp_path / "t")
    assert got.n_geos == 1 and got.kpi.geo_noise_sd is None
    assert 0.75 <= got.kpi.noise_sd / 0.08 <= 1.33


# --- setups fitted on twins and scored (D681) -------------------------------------------------


def test_the_report_setup_is_the_calibrated_configuration(shape: BrandShape) -> None:
    """`report` is what the interval calibration covers; the other setups are outside it
    (so the report would show them the widest widening), for the reason named."""
    from caliper import interval_calibration as ic
    from caliper_sim.twin import score as sc

    prep = sc.prepare(twin_config(shape, "salt-s", 0), shape)
    why = {}
    for name, setup in sc.SETUPS.items():
        spec, wk = sc.spec_for(prep, setup, 1)
        why[name] = ic.unsupported_config(spec.model_dump(mode="json"), {}, len(wk.dates))
    assert why["report"] == []
    assert any("population" in w for w in why["population"])
    assert any("ROI prior" in w for w in why["prior_low"])
    # the truth covers the fitted window: whole weeks, the same spend the fit sees
    spec, wk = sc.spec_for(prep, sc.SETUPS["report"], 1)
    assert len(prep.ds.dates) % 7 != 0  # a part week is trimmed here
    for j, c in enumerate(wk.channels):
        assert prep.truth[c]["spend"] == pytest.approx(float(wk.spend[:, :, j].sum()), rel=1e-6)
        assert prep.truth[c]["roi"] > 0


def test_summarise_pools_channels_per_setup() -> None:
    from caliper_sim.twin.score import summarise

    def ch(c: str, mean: float, truth: float, lo: float, hi: float) -> dict:
        return {"channel": c, "scored": True, "truth": truth, "mean": mean, "lo": lo, "hi": hi,
                "shown_lo": lo / 2, "shown_hi": hi * 2, "log_err": float(np.log(mean / truth)),
                "covered": lo <= truth <= hi, "shown_covered": lo / 2 <= truth <= hi * 2}  # fmt: skip

    recs = [
        {"setup": "report", "status": "ok", "converged": True, "media_credit": 1.2,
         "media_share_est": 0.4, "channels": [ch("a", 2.0, 1.0, 1.5, 3.0), ch("b", 1.0, 1.0, 0.5, 2.0)]},
        {"setup": "report", "status": "ok", "converged": False, "media_credit": 1.6,
         "media_share_est": 1.1, "channels": [ch("a", 0.5, 1.0, 0.4, 0.6), ch("b", 1.0, 2.0, 0.9, 1.1),
                                              {"channel": "c", "scored": False, "truth": None}]},
        {"setup": "report", "status": "refused", "reason": "x"},
    ]  # fmt: skip
    s = summarise(recs)["report"]
    assert (s["twins"], s["fitted"], s["converged"], s["n"]) == (3, 2, 1, 4)
    assert s["media_credit"] == pytest.approx(1.4) and s["media_over_kpi"] == 1
    assert s["abs_log_err"] == pytest.approx(np.log(2))  # median of 0 and ln2 x3
    assert s["coverage"] == 0.25 and s["shown_coverage"] == 1.0
    assert s["channels"]["a"]["signed_log_err"] == pytest.approx(0.0)
    assert s["channels"]["b"]["signed_log_err"] == pytest.approx(-np.log(2) / 2)


def test_the_twin_command_fits_and_scores_setups(brand, tmp_path: Path, capsys) -> None:  # noqa: ANN001
    """`--fit`: one record per twin and setup, scored against the twin's truth; a rerun
    resumes from the records instead of fitting again."""
    args = ["twin", str(brand[2]), "--salt", "fit", "--n", "1", "--out", str(tmp_path),
            "--fit", "report", "--sampler", "1,60,30"]  # fmt: skip
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    rec_path = tmp_path / "fits" / "records" / "twin000_report.json"
    rec = json.loads(rec_path.read_text())
    assert rec["status"] == "ok" and rec["media_credit"] > 0
    # as the report (D644): an unconverged fit is refitted once on the next seed
    assert len(rec["fits"]) == (1 if rec["fits"][0]["converged"] else 2)
    assert [f["seed"] for f in rec["fits"]] == [1, 2][: len(rec["fits"])]
    rows = [c for c in rec["channels"] if c["scored"]]
    assert rows and all(r["lo"] <= r["mean"] <= r["hi"] for r in rows)
    assert all(r["shown_lo"] <= r["lo"] and r["shown_hi"] >= r["hi"] for r in rows)
    assert all(r["covered"] == (r["lo"] <= r["truth"] <= r["hi"]) for r in rows)
    summ = out["data"]["fits"]["summary"]["report"]
    assert summ["fitted"] == 1 and summ["n"] == len(rows)
    # the leans file for `caliper report --twin` (D685): written, but not validated (a quick
    # sampler, one twin), so the report won't show its leans
    from caliper.contracts.twin import TwinLeans

    doc = TwinLeans.model_validate_json((tmp_path / "twin_leans.json").read_text())
    assert not doc.validated and len(doc.not_validated_because) == 2
    assert doc.dataset.channels == [c.channel_id for c in read_shape(brand[2]).channels]
    assert out["data"]["leans"]["validated"] is False
    mtime = rec_path.stat().st_mtime_ns
    assert main(args) == 0
    capsys.readouterr()
    assert rec_path.stat().st_mtime_ns == mtime  # resumed, not refitted
    # another sampler (or salt, or dataset) doesn't reuse the record
    assert main([*args[:-1], "1,61,30"]) == 0
    capsys.readouterr()
    assert json.loads(rec_path.read_text())["key"]["sampler"] == [1, 61, 30]
    for bad in (["--sampler", "0,10,10", "--fit", "report", "--out", str(tmp_path)],
                ["--sampler", "x", "--fit", "report", "--out", str(tmp_path)],
                ["--sampler", "1,10,10"]):  # fmt: skip
        assert main(["twin", str(brand[2]), "--salt", "fit", "--n", "1", *bad]) == 1
        assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "E_TWIN_SAMPLER"
    for bad, code in ((["--fit", "nosuch", "--out", str(tmp_path)], "E_TWIN_SETUP"),
                      (["--fit", "report"], "E_TWIN_OUT")):  # fmt: skip
        assert main(["twin", str(brand[2]), "--salt", "fit", "--n", "1", *bad]) == 1
        assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == code


def test_leans_are_the_median_over_twins_beyond_the_tested_threshold(shape: BrandShape) -> None:
    """D685: per channel, the median signed log error over twins that scored it (as D684's
    holdout scored it); a lean only beyond 0.2 and with 3+ twins; validated only when built
    as D684 tested it (report setup, calibrated sampler, 4+ twins)."""
    from caliper_sim.twin.leans import leans

    ids = [c.channel_id for c in shape.channels]
    a, b, c = ids[0], ids[1], ids[2]

    def rec(errs: dict, status: str = "ok", setup: str = "report") -> dict:
        return {"setup": setup, "status": status, "converged": True,
                "channels": [{"channel": k, "scored": v is not None, "log_err": v}
                             for k, v in errs.items()]}  # fmt: skip

    recs = [
        rec({a: 0.5, b: -0.1, c: -0.5}),
        rec({a: 0.3, b: -0.3, c: -0.4}),
        rec({a: -0.1, b: -0.25, c: None}),
        rec({a: 0.4, b: -0.3, c: None}),
        rec({a: -9.0, b: -9.0, c: -9.0}, setup="population"),  # another setup: ignored
        {"setup": "report", "status": "error", "reason": "x"},
    ]
    doc = leans(shape, recs, salt="s", n_twins=5, sampler=None)
    by = {x.channel: x for x in doc.channels}
    assert by[a].median_signed_log_err == pytest.approx(0.35) and by[a].lean == "over"
    assert by[b].median_signed_log_err == pytest.approx(-0.275) and by[b].lean == "under"
    assert by[c].twins_scored == 2 and by[c].lean == "none"  # under 3 twins: no lean
    assert doc.validated and (doc.fits.twins, doc.fits.fitted, doc.fits.errors) == (5, 4, 1)
    assert doc.dataset.start == shape.start.isoformat() and doc.described == describe(shape)
    quick = leans(shape, recs, salt="s", n_twins=3, sampler=(1, 50, 50))
    assert not quick.validated and len(quick.not_validated_because) == 2

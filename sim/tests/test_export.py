"""`caliper-sim export`: a world written as a data-contract dataset round-trips
through the validator and the loader, and its deliberate warts are flagged."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from caliper import clock
from caliper.data import to_dataset, validate
from caliper_sim.backend import SimulatedWorldBackend
from caliper_sim.brands.presets import preset
from caliper_sim.export import (
    GAP_MISSING_DAYS,
    GAP_ZERO_DAYS,
    PROVISIONAL_DAYS,
    SETTLE_DAYS,
    UNKNOWN_SHARE,
    export_world,
)
from caliper_sim.serve import main


@pytest.fixture(scope="module")
def world():  # noqa: ANN201
    brand = preset("us_dtc", n_days=120)
    return brand, SimulatedWorldBackend(brand.world).world


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_export_round_trips_and_its_warts_are_flagged(world, tmp_path, fmt) -> None:  # noqa: ANN001
    brand, w = world
    info = export_world(brand, w, tmp_path / "us", fmt=fmt)
    report, src = validate(tmp_path / "us")
    assert report.ok, [f.as_dict() for f in report.errors]
    by = {f.code: f for f in report.findings}
    gap = info["warts"]["kpi_gap"]
    unobserved = by["W_DATA_KPI_UNOBSERVED"]
    assert unobserved.count == GAP_MISSING_DAYS + GAP_ZERO_DAYS
    assert unobserved.examples == [{"geo_id": gap["geo_id"], "unobserved_days": unobserved.count}]
    unplaced = info["warts"]["unknown_geo_spend"]["channel_id"]
    assert by["W_DATA_UNKNOWN_GEO_SPEND"].message.startswith(f"{unplaced}: 4.0%")
    # the explicit zeros are unobserved, so they aren't also a zero run
    assert "W_DATA_KPI_ZERO_RUN" not in by
    assert not {c for c in by if c.startswith("E_")}
    # the provisional days are in the export but outside the complete range
    assert by["W_DATA_ROWS_OUTSIDE_COMPLETE"].count > 0

    ds = to_dataset(src, report.manifest)
    cfg = w.config
    # the world's last days are provisional (prepare-data section 4), so not loaded
    assert ds.dates[0] == cfg.start_date and len(ds.dates) == cfg.n_days - PROVISIONAL_DAYS
    in_complete = lambda d: d <= ds.dates[-1]  # noqa: E731
    assert ds.geos == sorted(g.geo_id for g in cfg.geos)
    # spend reconciles with the world to the cent per row, UNKNOWN aside
    media = w.media.to_pydict()
    for c in ds.channels:
        world_total = sum(
            s
            for d, ch, s in zip(media["date"], media["channel_id"], media["spend"], strict=True)
            if ch == c and in_complete(d)
        )
        got = ds.spend[:, :, ds.channels.index(c)].sum()
        share = UNKNOWN_SHARE if c == unplaced else 0.0
        n_rows = sum(1 for ch in media["channel_id"] if ch == c)
        assert got == pytest.approx(world_total * (1 - share), abs=0.01 * n_rows)
        assert ds.geo_coverage[c] == pytest.approx(1 - share, abs=1e-3)
    # the KPI is unobserved exactly on the gap, and matches the world elsewhere
    g = ds.geos.index(gap["geo_id"])
    t0 = (date.fromisoformat(gap["start"]) - cfg.start_date).days
    want = np.ones(ds.kpi.shape, bool)
    want[g, t0 : t0 + GAP_MISSING_DAYS + GAP_ZERO_DAYS] = False
    np.testing.assert_array_equal(ds.kpi_observed, want)
    world_kpi = sum(
        v
        for d, v in zip(w.kpi["date"].to_pylist(), w.kpi["value"].to_pylist(), strict=True)
        if in_complete(d)
    )
    gap_value = sum(
        v
        for d, geo, v in zip(
            w.kpi["date"].to_pylist(),
            w.kpi["geo_id"].to_pylist(),
            w.kpi["value"].to_pylist(),
            strict=True,
        )  # fmt: skip
        if geo == gap["geo_id"] and t0 <= (d - cfg.start_date).days < t0 + 7
    )
    assert ds.kpi.sum() == pytest.approx(world_kpi - gap_value, abs=0.01 * ds.kpi.size)


def test_clean_export_has_no_warts(world, tmp_path) -> None:  # noqa: ANN001
    brand, w = world
    export_world(brand, w, tmp_path / "clean", warts=False)
    report, src = validate(tmp_path / "clean")
    codes = {f.code for f in report.findings}
    assert report.ok and not codes & {"W_DATA_KPI_UNOBSERVED", "W_DATA_UNKNOWN_GEO_SPEND"}
    assert to_dataset(src, report.manifest).kpi_observed.all()


def test_cli_export_moves_the_calendar(tmp_path, capsys, monkeypatch) -> None:  # noqa: ANN001
    # "yesterday" is relative to the brand's today (caliper.clock, Australia/* here), not
    # this machine's date; pin it so the test means the same thing at any hour in any zone
    today = date(2026, 10, 17)
    monkeypatch.setenv(clock.ENV, today.isoformat())
    end = today - timedelta(days=1)
    assert main(["export", "--world", "au_brand", "--n-days", "60", "--out",
                 str(tmp_path / "au"), "--end", "yesterday", "--format", "csv"]) == 0  # fmt: skip
    out = json.loads(capsys.readouterr().out)
    # the data runs to yesterday; complete.end is 3 days before today (prepare-data
    # section 4), and the complete range is still exactly --n-days long
    assert out["provisional"]["end"] == end.isoformat()
    assert out["complete"]["end"] == (today - timedelta(days=3)).isoformat()
    manifest = yaml.safe_load((tmp_path / "au" / "dataset.yaml").read_text())
    assert manifest["complete"] == out["complete"]
    assert manifest["complete"]["start"] == (today - timedelta(days=62)).isoformat()
    assert manifest["reporting_currency"] == "AUD" and manifest["timezone"].startswith("Australia/")
    report, _ = validate(tmp_path / "au")
    assert report.ok, [f.as_dict() for f in report.errors]


def test_export_follows_the_documented_complete_end_rule(tmp_path, capsys) -> None:  # noqa: ANN001
    """prepare-data section 4 tells real brands to end complete three days before
    the pull and keep the later days as provisional rows; the demo does the same
    (the acceptance run found the export vouching for every day up to yesterday)."""
    skill = Path(__file__).resolve().parents[2] / ".agents/skills/prepare-data/SKILL.md"
    assert f"complete.end = pull_date - {SETTLE_DAYS}" in skill.read_text()
    last = date(2026, 3, 19)  # data to the 19th, pulled on the 20th
    assert main(["export", "--world", "us_dtc", "--n-days", "28", "--out",
                 str(tmp_path / "us"), "--end", last.isoformat()]) == 0  # fmt: skip
    out = json.loads(capsys.readouterr().out)
    pull = last + timedelta(days=1)
    assert (
        out["complete"]["end"] == (pull - timedelta(days=SETTLE_DAYS)).isoformat() == "2026-03-17"
    )
    assert out["provisional"] == {"start": "2026-03-18", "end": "2026-03-19"}
    report, src = validate(tmp_path / "us")
    assert report.ok and report.summary["complete"]["days"] == 28
    outside = [f for f in report.findings if f.code == "W_DATA_ROWS_OUTSIDE_COMPLETE"]
    assert {f.table for f in outside} >= {"media_daily", "kpi_daily"}
    assert max(src.con.execute("SELECT max(date) FROM media_daily").fetchone()) == last


def test_demo_channel_endings_are_declared_as_deliberate(tmp_path) -> None:  # noqa: ANN001
    """Every channel-ending warning the demo raises is declared in its warts, and only those."""
    brand = preset("us_dtc", n_days=365 + PROVISIONAL_DAYS)  # as `caliper-sim export` builds it
    info = export_world(brand, SimulatedWorldBackend(brand.world).world, tmp_path / "demo")
    report, _ = validate(tmp_path / "demo")
    raised = {
        f.code: f.message
        for f in report.findings
        if f.code in {"W_DATA_CHANNEL_ENDS_EARLY", "W_DATA_CHANNEL_WENT_DARK"}
    }
    raised_by_channel = {
        c: code
        for code, msg in raised.items()
        for c in info["warts"]["channel_endings"]
        if c in msg
    }
    declared = {c: e["expected_warning"] for c, e in info["warts"]["channel_endings"].items()}
    assert (
        declared
        == raised_by_channel
        == {
            "pinterest": "W_DATA_CHANNEL_ENDS_EARLY",
            "tiktok": "W_DATA_CHANNEL_WENT_DARK",
        }
    )
    manifest = yaml.safe_load((tmp_path / "demo" / "dataset.yaml").read_text())
    assert "channel_endings" in manifest["notes"]


def test_promo_control_sends_the_brands_promotion_calendar(tmp_path) -> None:  # noqa: ANN001
    """`promo_control` adds a `promo` flag to controls_daily: 1 on promotion days in the
    promotion's regions, 0 elsewhere (D382); off by default."""
    from caliper_sim.lab.grid import WorldTask, seed_for
    from caliper_sim.worlds import simulate

    cell = ("dtc", "small", "sampled")
    i = next(
        i
        for i in range(200, 260)
        if (cfg := WorldTask("dev", *cell, seed=seed_for("dev", cell, i), index=i).config()).promos
        and len(cfg.geos) >= 2
    )
    cfg = WorldTask("dev", *cell, seed=seed_for("dev", cell, i), index=i).config()
    w = simulate(cfg)
    from caliper_sim.brands.presets import Brand

    brand = Brand(brand_id=cfg.world_id, name="b", timezone="UTC", world=cfg)
    export_world(brand, w, tmp_path / "plain", warts=False)
    report, src = validate(tmp_path / "plain")
    assert "promo" not in to_dataset(src, report.manifest).control_names
    export_world(brand, w, tmp_path / "promo", warts=False, promo_control=True)
    report, src = validate(tmp_path / "promo")
    assert report.ok, [f.as_dict() for f in report.errors]
    ds = to_dataset(src, report.manifest)
    flag = ds.controls[:, :, ds.control_names.index("promo")]
    want = np.zeros(len(ds.dates))
    for p in cfg.promos:
        want[p.start_day : p.start_day + p.days] = 1.0
    assert set(np.unique(flag)) <= {0.0, 1.0}
    np.testing.assert_array_equal(flag, np.broadcast_to(want[: flag.shape[1]], flag.shape))
    # a promotion with no regions runs nowhere in the simulator, so it is flagged nowhere;
    # one listing a region is flagged there only (None alone means every region)
    first = cfg.promos[0]
    g0 = cfg.geos[0].geo_id
    for geos, where in (([], set()), ([g0], {0})):
        c2 = cfg.model_copy(update={"promos": [first.model_copy(update={"geo_ids": geos})]})
        w2 = simulate(c2)
        b2 = Brand(brand_id=c2.world_id, name="b", timezone="UTC", world=c2)
        out = tmp_path / f"promo_{len(geos)}"
        export_world(b2, w2, out, warts=False, promo_control=True)
        report, src = validate(out)
        ds = to_dataset(src, report.manifest)
        flag = ds.controls[:, :, ds.control_names.index("promo")]
        assert {i for i in range(flag.shape[0]) if flag[i].any()} == where

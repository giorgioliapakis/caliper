"""`caliper data import-sommmelier`: a Sommmelier CSV becomes a contract dataset (D648)."""

from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from caliper.data import to_dataset, validate
from caliper.data.sommmelier import SommmelierImportError, import_sommmelier
from caliper.engines.checks import _weekly

START = date(2024, 1, 1)  # a Monday
WEEKS = 30
GEOS = {"US": 330_000_000, "UK": 67_000_000}
COLUMNS = [
    "date", "geo", "population", "conversions", "revenue",
    "meta_spend", "meta_impressions", "google_spend", "google_impressions",
    "tiktok_spend", "tiktok_reach", "tiktok_frequency",
    "is_holiday", "price_control", "newsletter_organic", "promo_treatment", "notes",
]  # fmt: skip


def rows(weeks: int = WEEKS, step: int = 7) -> list[dict[str, object]]:
    out = []
    for w in range(weeks):
        for k, (g, pop) in enumerate(GEOS.items()):
            conv = 1000 + 37 * w + 400 * k
            out.append(
                {
                    "date": (START + timedelta(days=step * w)).isoformat(),
                    "geo": g,
                    "population": pop,
                    "conversions": conv,
                    "revenue": conv * (20 + (w % 3)),  # value per conversion varies 20-22
                    "meta_spend": 5000 + 101 * w + 7 * k,
                    "meta_impressions": 1_000_000 + 999 * w,
                    "google_spend": 3000 + 53 * (w % 5),
                    "google_impressions": 700_000,
                    "tiktok_spend": 0 if w < 4 else 1500.5,
                    "tiktok_reach": 9000,
                    "tiktok_frequency": 1.7,
                    "is_holiday": int(w % 13 == 0),
                    "price_control": 9.99 + 0.01 * w,
                    "newsletter_organic": 300 + w,
                    "promo_treatment": 0.1 * (w % 2),
                    "notes": "x",
                }
            )
    return out


def write_csv(path: Path, data: list[dict[str, object]], columns: list[str] = COLUMNS) -> Path:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(data)
    return path


def codes(result) -> set[str]:  # noqa: ANN001
    return {w["code"] for w in result.warnings}


def test_weekly_rows_are_spread_and_sum_back_to_the_csv(tmp_path) -> None:  # noqa: ANN001
    data = rows()
    res = import_sommmelier(
        write_csv(tmp_path / "s.csv", data),
        tmp_path / "out",
        brand="Acme",
        currency="GBP",
        timezone="Europe/London",
        geo_unit="country",
    )
    assert res.cadence == "weekly"
    assert (res.first_day, res.last_day) == (START, START + timedelta(days=7 * WEEKS - 1))
    assert res.channels == ["meta", "google", "tiktok"]
    assert res.controls == ["is_holiday", "newsletter_organic", "price_control", "promo_treatment"]
    assert {
        "W_IMPORT_REACH_DROPPED",
        "W_IMPORT_ORGANIC_AS_CONTROL",
        "W_IMPORT_TREATMENT_AS_CONTROL",
        "W_IMPORT_REVENUE_PER_KPI_AVERAGED",
        "W_IMPORT_COLUMN_IGNORED",
    } <= codes(res)
    assert "W_IMPORT_ASSUMED" not in codes(res)
    total_rev = sum(r["revenue"] for r in data)  # type: ignore[misc]
    total_conv = sum(r["conversions"] for r in data)  # type: ignore[misc]
    assert res.kpi["revenue_per_kpi"] == pytest.approx(total_rev / total_conv, rel=1e-6)

    report, src = validate(str(tmp_path / "out"))
    assert report.ok, [f.problem() for f in report.errors]
    m = report.manifest
    assert (m.brand, m.reporting_currency, m.geo_unit) == ("Acme", "GBP", "country")
    ds = to_dataset(src, m)
    wk = _weekly(ds, WEEKS)
    gi = {g: i for i, g in enumerate(wk.geos)}
    ci = {c: i for i, c in enumerate(wk.channels)}
    for r in data:
        w = (date.fromisoformat(str(r["date"])) - START).days // 7
        g = gi[str(r["geo"])]
        assert wk.kpi[g, w] == pytest.approx(r["conversions"])
        for c in ("meta", "google", "tiktok"):
            assert wk.spend[g, w, ci[c]] == pytest.approx(r[f"{c}_spend"])
        assert wk.controls is not None
        k = wk.control_names.index("price_control")
        assert wk.controls[g, w, k] == pytest.approx(r["price_control"])
    assert ds.population.tolist() == [GEOS[g] for g in ds.geos]


def test_blank_kpi_is_unobserved_and_blank_spend_is_zero(tmp_path) -> None:  # noqa: ANN001
    data = rows()
    data[6]["conversions"] = ""
    data[6]["revenue"] = ""
    data[7]["meta_spend"] = ""
    data[7]["meta_impressions"] = ""
    del data[9]  # a geo-week with no row at all
    res = import_sommmelier(write_csv(tmp_path / "s.csv", data), tmp_path / "out")
    assert {"W_IMPORT_KPI_BLANK", "W_IMPORT_MISSING_ROWS", "W_IMPORT_ASSUMED"} <= codes(res)
    report, src = validate(str(tmp_path / "out"))
    ds = to_dataset(src, report.manifest)
    assert ds.kpi_observed is not None
    gi = {g: i for i, g in enumerate(ds.geos)}
    blank = (gi[str(data[6]["geo"])], (date.fromisoformat(str(data[6]["date"])) - START).days)
    assert not ds.kpi_observed[blank[0], blank[1] : blank[1] + 7].any()
    zero = (gi[str(data[7]["geo"])], (date.fromisoformat(str(data[7]["date"])) - START).days)
    assert ds.spend[zero[0], zero[1] : zero[1] + 7, ds.channels.index("meta")].sum() == 0.0
    assert int((~ds.kpi_observed).sum()) == 14  # two geo-weeks unobserved, nothing else


def test_daily_rows_are_taken_as_they_are(tmp_path) -> None:  # noqa: ANN001
    data = rows(weeks=60, step=1)
    res = import_sommmelier(write_csv(tmp_path / "s.csv", data), tmp_path / "out", kpi="revenue")
    assert res.cadence == "daily" and res.kpi == {
        "name": "revenue",
        "is_revenue": True,
        "description": "Imported from Sommmelier column 'revenue'",
    }
    report, src = validate(str(tmp_path / "out"))
    ds = to_dataset(src, report.manifest)
    assert len(ds.dates) == 60
    assert ds.kpi.sum() == pytest.approx(sum(r["revenue"] for r in data))  # type: ignore[misc]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda d, c: (d, [x for x in c if x != "population"]), "E_IMPORT_MISSING_COLUMN"),
        (lambda d, c: (d, [x for x in c if not x.endswith("_spend")]), "E_IMPORT_NO_CHANNELS"),
        (lambda d, c: (d + [dict(d[0])], c), "E_IMPORT_DUPLICATE"),
        (
            lambda d, c: (
                [
                    {**r, "date": (START + timedelta(days=3 * i)).isoformat()}
                    for i, r in enumerate(d[:6])
                ],
                c,
            ),
            "E_IMPORT_CADENCE",
        ),  # fmt: skip
        (lambda d, c: ([{**d[0], "meta_spend": "abc"}] + d[1:], c), "E_IMPORT_VALUE"),
        (lambda d, c: ([{**d[0], "geo": "NATIONAL"}] + d[1:], c), "E_IMPORT_VALUE"),
        (lambda d, c: ([{**r, "population": 0} for r in d], c), "E_IMPORT_POPULATION"),
    ],
)
def test_what_cannot_be_imported_is_refused(tmp_path, change, code) -> None:  # noqa: ANN001
    data, cols = change(rows(), list(COLUMNS))
    with pytest.raises(SommmelierImportError) as exc:
        import_sommmelier(write_csv(tmp_path / "s.csv", data, cols), tmp_path / "out")
    assert exc.value.code == code and exc.value.hint
    assert not (tmp_path / "out").exists()


def test_an_existing_folder_needs_overwrite(tmp_path) -> None:  # noqa: ANN001
    src = write_csv(tmp_path / "s.csv", rows())
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "experiments.csv").write_text("stale\n")
    with pytest.raises(SommmelierImportError, match="isn't empty"):
        import_sommmelier(src, tmp_path / "out")
    res = import_sommmelier(src, tmp_path / "out", overwrite=True)
    # experiments are dated by hand: --overwrite keeps them, and says so
    assert (tmp_path / "out" / "experiments.csv").read_text() == "stale\n"
    assert "W_IMPORT_KEPT_EXPERIMENTS" in codes(res)
    (tmp_path / "f").write_text("")
    with pytest.raises(SommmelierImportError, match="is a file"):
        import_sommmelier(src, tmp_path / "f")


def test_experiments_come_back_as_drafts_in_roi(tmp_path) -> None:  # noqa: ANN001
    cal = {
        "experiments": [
            {"channel": "meta", "experiment_type": "geo_lift", "lift_estimate": 0.15,
             "metric": "incremental_kpi_per_currency", "lift_ci_lower": 0.1,
             "lift_ci_upper": 0.2, "test_period_weeks": 4, "test_spend": 50000,
             "test_conversions": 10000, "notes": "Q4 test"},
            {"channel": "google", "experiment_type": "holdout", "lift_estimate": 0.2,
             "metric": "monetary_roi", "test_spend": 1000, "test_conversions": 10000},
            {"channel": "tiktok", "experiment_type": "geo_lift", "lift_estimate": 0.1,
             "metric": "monetary_roi"},
            {"channel": "radio", "experiment_type": "geo_lift", "lift_estimate": 0.1,
             "metric": "monetary_roi", "test_spend": 1, "test_conversions": 1},
        ],
        "prior_beliefs": [{"channel": "meta", "expected_roi_low": 1, "expected_roi_high": 2}],
    }  # fmt: skip
    (tmp_path / "cal.json").write_text(json.dumps(cal))
    data = [{**r, "revenue": int(r["conversions"]) * 10} for r in rows()]  # type: ignore[call-overload]
    res = import_sommmelier(
        write_csv(tmp_path / "s.csv", data), tmp_path / "out", calibration=tmp_path / "cal.json"
    )
    assert res.kpi["revenue_per_kpi"] == 10.0
    meta, google = res.experiment_drafts
    # Sommmelier: ROI = lift x test_conversions / test_spend, in KPI per currency; x $10
    assert (meta["estimate"], meta["ci_low"], meta["ci_high"]) == (0.3, 0.2, 0.4)
    assert meta["unit"] == "roi" and meta["kind"] == "geo_holdout" and meta["start_date"] is None
    # monetary_roi on a count KPI: Sommmelier's test_conversions may be conversions, so the
    # figure may be conversions per currency (2.0) or revenue per currency (20.0): a person says
    assert google["estimate"] is None and google["ci_low"] is None
    assert google["notes"].endswith("see the units warning.")
    amb = next(w for w in res.warnings if w["code"] == "W_IMPORT_EXPERIMENT_UNITS_AMBIGUOUS")
    assert "2 if test_conversions was revenue, 20 if it was conversions" in amb["message"]
    assert {
        "W_IMPORT_EXPERIMENTS_NEED_DATES",
        "W_IMPORT_EXPERIMENT_SKIPPED",
        "W_IMPORT_PRIORS_NOT_USED",
        "W_IMPORT_EXPERIMENT_NO_INTERVAL",
        "W_IMPORT_EXPERIMENT_KIND",
    } <= codes(res)
    assert not (tmp_path / "out" / "experiments.parquet").exists()
    # dated, the draft is a valid experiments row
    meta.update(start_date="2024-03-04", end_date="2024-03-31", geo_ids="UK")
    with (tmp_path / "out" / "experiments.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(meta))
        w.writeheader()
        w.writerow({k: "" if v is None else v for k, v in meta.items()})
    report, _ = validate(str(tmp_path / "out"))
    assert report.ok, [f.problem() for f in report.errors]


def test_cli_imports_then_validates(tmp_path) -> None:  # noqa: ANN001
    from caliper.cli.main import app

    src = write_csv(tmp_path / "s.csv", rows())
    res = CliRunner().invoke(
        app, ["data", "import-sommmelier", str(src), "--out", str(tmp_path / "o"), "--json"]
    )
    env = json.loads(res.stdout)
    assert res.exit_code == 0 and env["ok"], env["errors"]
    assert env["data"]["validation"]["ok"] and env["data"]["cadence"] == "weekly"
    assert "W_IMPORT_ASSUMED" in {w["code"] for w in env["warnings"]}
    assert env["next_steps"][0].startswith("caliper data load")

    res = CliRunner().invoke(
        app, ["data", "import-sommmelier", str(src), "--out", str(tmp_path / "o"), "--json"]
    )
    env = json.loads(res.stdout)
    assert res.exit_code == 1 and env["errors"][0]["code"] == "E_IMPORT_OUT_EXISTS"


def test_sommmelier_examples_shape(tmp_path) -> None:  # noqa: ANN001
    """Sommmelier's own sample header (its README's example) imports and validates."""
    header = ("date,geo,conversions,revenue,population,meta_spend,meta_impressions,google_spend,"
              "google_impressions,tiktok_spend,tiktok_impressions,is_holiday,product_launch")  # fmt: skip
    lines = [header]
    for w in range(26):
        d = (START + timedelta(days=7 * w)).isoformat()
        lines.append(f"{d},US,{1500 + w},{15000 + 10 * w},330000000,5000,1200000,3000,800000,"
                     f"1500,450000,0,{int(w == 3)}")  # fmt: skip
    (tmp_path / "s.csv").write_text("\n".join(lines) + "\n")
    res = import_sommmelier(tmp_path / "s.csv", tmp_path / "out")
    assert res.controls == ["is_holiday", "product_launch"]
    report, src = validate(str(tmp_path / "out"))
    assert report.ok
    ds = to_dataset(src, report.manifest)
    np.testing.assert_allclose(ds.spend.sum(), 26 * (5000 + 3000 + 1500))


def test_week_end_labels_shift_each_week_back(tmp_path) -> None:  # noqa: ANN001
    """Dates that are week endings (Sundays) cover the six days before."""
    data = [{**r, "date": (date.fromisoformat(str(r["date"])) + timedelta(days=6)).isoformat()}
            for r in rows()]  # fmt: skip
    res = import_sommmelier(write_csv(tmp_path / "s.csv", data), tmp_path / "out", week_label="end")
    assert (res.first_day, res.last_day) == (START, START + timedelta(days=7 * WEEKS - 1))
    spread = next(w for w in res.warnings if w["code"] == "W_IMPORT_WEEKLY_SPREAD")
    assert "Sundays, taken as each week's last day" in spread["message"]
    assert "caliper design" in spread["hint"]
    report, src = validate(str(tmp_path / "out"))
    wk = _weekly(to_dataset(src, report.manifest), WEEKS)
    g, c = wk.geos.index("US"), wk.channels.index("meta")
    for r in data:
        if r["geo"] == "US":
            w = (date.fromisoformat(str(r["date"])) - START).days // 7
            assert wk.spend[g, w, c] == pytest.approx(r["meta_spend"])
            assert wk.exposure is not None
            assert wk.exposure[g, w, c] == pytest.approx(r["meta_impressions"])
    assert "not valid for geo-test design" in (report.manifest.notes or "")


def test_a_revenue_per_kpi_column_is_preferred(tmp_path) -> None:  # noqa: ANN001
    data = [{**r, "revenue_per_conversion": 25.0} for r in rows()]
    res = import_sommmelier(
        write_csv(tmp_path / "s.csv", data, [*COLUMNS, "revenue_per_conversion"]), tmp_path / "o"
    )
    assert res.kpi["revenue_per_kpi"] == 25.0 and "W_IMPORT_REVENUE_COLUMNS" in codes(res)


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"date,geo,population\n2024-01-01,M\xfcnchen,5\n", "E_IMPORT_ENCODING"),
        (b"date,geo,population\n2024-01-01,US,5,extra\n", "E_IMPORT_CSV"),
    ],
)
def test_unreadable_csvs_are_clean_errors(tmp_path, content, code) -> None:  # noqa: ANN001
    (tmp_path / "s.csv").write_bytes(content)
    with pytest.raises(SommmelierImportError) as exc:
        import_sommmelier(tmp_path / "s.csv", tmp_path / "out")
    assert exc.value.code == code


@pytest.mark.parametrize(
    "cal",
    [
        {"experiments": {"channel": "meta"}},
        {"experiments": ["meta"]},
        {"experiments": [{"channel": "meta", "lift_estimate": 0.1, "test_spend": "500",
                          "test_conversions": 10, "metric": "monetary_roi"}]},
        [1, 2],
    ],
)  # fmt: skip
def test_malformed_calibration_is_a_clean_error(tmp_path, cal) -> None:  # noqa: ANN001
    (tmp_path / "cal.json").write_text(json.dumps(cal))
    with pytest.raises(SommmelierImportError) as exc:
        import_sommmelier(
            write_csv(tmp_path / "s.csv", rows()), tmp_path / "o", calibration=tmp_path / "cal.json"
        )
    assert exc.value.code == "E_IMPORT_CALIBRATION"

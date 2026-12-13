"""Import a Sommmelier dataset into the input data contract (D648).

Sommmelier (Caliper's predecessor, a Meridian wrapper) takes one wide CSV with
a row per geo and period: `date` (or `time`), `geo`, `population`, the KPI
(`conversions` or `revenue`), `{channel}_spend` and `{channel}_impressions`
per channel, and optional `revenue` / `revenue_per_kpi` /
`revenue_per_conversion`, `{x}_control` (plus `is_holiday`, `product_launch`,
`is_promotion`), `{x}_organic`, `{x}_treatment`, `{ch}_reach` and
`{ch}_frequency` columns. Its `calibration.json` lists experiments, platform
conversions and prior beliefs.

This writes the same data as a contract dataset directory (`dataset.yaml` and
Parquet tables) for `caliper data validate` and `caliper data load`:

- **Weekly rows are spread evenly over their seven days** (spend, impressions
  and the KPI divided by 7; controls repeated). The model sums daily data into
  whole weeks from the first day (D627's engine), so with `complete.start` on
  the first week's first day each week sums back to exactly the CSV's row.
  A row's date is the week's first day unless `week_label="end"`. Daily tools
  (geo-test design, readouts, daily fits) would read seven equal days as real
  daily variation, so the import warns that they need real daily data. Daily
  CSVs are taken as they are.
- A blank spend is zero (a missing media row is zero spend, D111); a blank KPI
  is unobserved, never zero. A geo missing a week has no KPI that week and is
  reported.
- `{x}_organic` and `{x}_treatment` columns become controls: Caliper has no
  organic-media or treatment variable, so they lose carryover and saturation.
  Reach and frequency are dropped (weekly reach can't be split into days).
- With a count KPI and revenue, one value per KPI unit goes in the manifest (a
  revenue-per-KPI column weighted by the KPI if there is one, as Sommmelier
  preferred, else total revenue over total KPI); the contract has one value.
- Experiments from `calibration.json` are converted to the contract's ROI unit
  as Sommmelier computes it (lift x test_conversions / test_spend, a 90%
  interval; `monetary_roi` on a count KPI is ambiguous and left for a person)
  but are **not written**: Sommmelier records carry no dates and
  Caliper calibrates over the test's days, so they come back as drafts for the
  team to date and add as `experiments.csv`. Platform conversions and prior
  beliefs aren't imported: Caliper doesn't take them as priors.

Nothing is inferred silently: every choice above comes back as a warning.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from caliper.contracts.data import DATA_CONTRACT_VERSION, RESERVED_GEOS

#: Sommmelier's control names that need no `_control` suffix (`mmm/detection.py`).
COMMON_CONTROLS = frozenset({"is_holiday", "product_launch", "is_promotion"})
#: Channel names whose ad platform is obvious. Others get no platform.
PLATFORMS = {
    "meta": "meta",
    "facebook": "meta",
    "instagram": "meta",
    "google": "google",
    "youtube": "google",
    "tiktok": "tiktok",
    "snapchat": "snapchat",
    "pinterest": "pinterest",
    "linkedin": "linkedin",
    "reddit": "reddit",
    "twitter": "x",
    "x": "x",
    "bing": "microsoft",
    "microsoft": "microsoft",
}
#: Sommmelier experiment types to the contract's kinds.
KINDS = {
    "geo_lift": "geo_holdout",
    "geo_holdout": "geo_holdout",
    "holdout": "geo_holdout",
    "go_dark": "go_dark",
    "platform_lift": "platform_lift",
    "conversion_lift": "platform_lift",
    "brand_lift": "platform_lift",
}
REVENUE_PER_KPI_COLUMNS = ("revenue_per_kpi", "revenue_per_conversion")
GEO_UNITS = ("country", "region", "market", "postcode")


class SommmelierImportError(Exception):
    """The CSV can't be imported as it is. Carries an envelope error."""

    def __init__(self, code: str, message: str, hint: str) -> None:
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


@dataclass
class ImportResult:
    out: Path
    cadence: str
    first_day: date
    last_day: date
    geos: list[str]
    channels: list[str]
    kpi: dict[str, Any]
    controls: list[str]
    rows: dict[str, int]
    warnings: list[dict[str, str]] = field(default_factory=list)
    experiment_drafts: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "out": str(self.out),
            "cadence": self.cadence,
            "first_day": self.first_day.isoformat(),
            "last_day": self.last_day.isoformat(),
            "geos": self.geos,
            "channels": self.channels,
            "kpi": self.kpi,
            "controls": self.controls,
            "rows": self.rows,
            "experiment_drafts": self.experiment_drafts,
        }


def _warn(out: list[dict[str, str]], code: str, message: str, hint: str) -> None:
    out.append({"code": code, "message": message, "hint": hint})


def _channel_id(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "_", name.strip().lower())).strip("_")


def _parse_date(v: str, line: int) -> date:
    try:
        return date.fromisoformat(v.strip()[:10])
    except ValueError:
        raise SommmelierImportError(
            "E_IMPORT_DATE",
            f"line {line}: {v!r} is not a date",
            "Dates must be ISO (YYYY-MM-DD), one per row.",
        ) from None


def _number(v: str | None, column: str, line: int) -> float | None:
    if v is None or v.strip() == "" or v.strip().lower() in ("nan", "null", "none", "na"):
        return None
    try:
        x = float(v)
    except ValueError:
        raise SommmelierImportError(
            "E_IMPORT_VALUE",
            f"line {line}, column {column!r}: {v!r} is not a number",
            "Every spend, impression, KPI, population and control cell must be a number or blank.",
        ) from None
    if not math.isfinite(x):
        raise SommmelierImportError(
            "E_IMPORT_VALUE",
            f"line {line}, column {column!r}: {v!r} is not finite",
            "Replace it with the real figure, or leave it blank if it wasn't measured.",
        )
    return x


def _cadence(dates: list[date]) -> int:
    """7 for weekly rows, 1 for daily; raises otherwise."""
    if len(dates) < 2:
        raise SommmelierImportError(
            "E_IMPORT_CADENCE",
            f"the CSV has {len(dates)} distinct date(s)",
            "Sommmelier data is one row per geo per week, over at least 26 weeks.",
        )
    gaps = {(b - a).days for a, b in zip(dates, dates[1:], strict=False)}
    if gaps == {1}:
        return 1
    if all(g % 7 == 0 for g in gaps):
        return 7
    raise SommmelierImportError(
        "E_IMPORT_CADENCE",
        f"dates are neither daily nor weekly (gaps of {sorted(gaps)[:5]} days)",
        "Use one date per week, always the same weekday (the week's first day), or daily dates.",
    )


def import_sommmelier(
    csv_path: Path,
    out: Path,
    *,
    brand: str | None = None,
    currency: str | None = None,
    timezone: str | None = None,
    geo_unit: str | None = None,
    kpi: str | None = None,
    calibration: Path | None = None,
    overwrite: bool = False,
    week_label: str = "start",
) -> ImportResult:
    """Write `out/` as a contract dataset from a Sommmelier CSV. Raises SommmelierImportError."""
    warnings: list[dict[str, str]] = []
    if not csv_path.is_file():
        raise SommmelierImportError(
            "E_IMPORT_NOT_FOUND", f"{csv_path} is not a file", "Pass the Sommmelier CSV's path."
        )
    if out.exists() and not out.is_dir():
        raise SommmelierImportError(
            "E_IMPORT_OUT_EXISTS", f"{out} is a file", "Pass a folder for --out."
        )
    if week_label not in ("start", "end"):
        raise SommmelierImportError(
            "E_IMPORT_ARGUMENT",
            f"--week-label {week_label!r} is not start or end",
            "Say whether each row's date is the first or the last day of its week.",
        )
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise SommmelierImportError(
            "E_IMPORT_OUT_EXISTS",
            f"{out} already exists and isn't empty",
            "Pick a new folder, or pass --overwrite to replace the dataset files in it "
            "(experiments.csv or .parquet there is kept).",
        )
    if geo_unit is not None and geo_unit not in GEO_UNITS:
        raise SommmelierImportError(
            "E_IMPORT_ARGUMENT",
            f"--geo-unit {geo_unit!r} is not one of {', '.join(GEO_UNITS)}",
            "Say what one geo is: a country, a region, a market or a postcode.",
        )
    if currency is not None and not re.fullmatch(r"[A-Z]{3}", currency):
        raise SommmelierImportError(
            "E_IMPORT_ARGUMENT",
            f"--currency {currency!r} is not an ISO 4217 code",
            "Use three capital letters, e.g. USD, GBP, AUD.",
        )

    try:
        with csv_path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            header = [h for h in (reader.fieldnames or [])]
            raw = list(reader)
    except UnicodeDecodeError:
        raise SommmelierImportError(
            "E_IMPORT_ENCODING",
            f"{csv_path} is not UTF-8 text",
            "Save the CSV as UTF-8 (in Excel: CSV UTF-8) and import again.",
        ) from None
    except csv.Error as exc:
        raise SommmelierImportError(
            "E_IMPORT_CSV", f"{csv_path} is not a readable CSV: {exc}", "Export the CSV again."
        ) from None
    if any(r.get(None) for r in raw):  # type: ignore[call-overload]
        raise SommmelierImportError(
            "E_IMPORT_CSV",
            f"{csv_path} has rows with more cells than the header",
            "Quote cells that contain commas, or export the CSV again.",
        )
    if not raw:
        raise SommmelierImportError(
            "E_IMPORT_EMPTY", f"{csv_path} has no rows", "Export the data again."
        )
    lower = {h.strip().lower(): h for h in header}

    date_col = lower.get("date") or lower.get("time")
    geo_col = lower.get("geo")
    pop_col = lower.get("population")
    missing = [
        n
        for n, c in (("date (or time)", date_col), ("geo", geo_col), ("population", pop_col))
        if c is None
    ]
    if missing:
        raise SommmelierImportError(
            "E_IMPORT_MISSING_COLUMN",
            f"the CSV has no {', '.join(missing)} column",
            "Sommmelier's CSV needs date, geo and population columns; Caliper needs population to "
            "scale geos. Add it (one constant per geo) and import again.",
        )
    assert date_col and geo_col and pop_col

    if kpi is None:
        kpi = "conversions" if "conversions" in lower else "revenue" if "revenue" in lower else None
    if kpi is None or kpi.lower() not in lower:
        raise SommmelierImportError(
            "E_IMPORT_MISSING_COLUMN",
            f"no KPI column {kpi!r}" if kpi else "no conversions or revenue column",
            "Pass --kpi <column> naming the outcome the model explains.",
        )
    kpi_col = lower[kpi.lower()]
    kpi_name = _channel_id(kpi_col)
    is_revenue = kpi_name == "revenue"

    used = {date_col, geo_col, pop_col, kpi_col}
    channels: dict[str, dict[str, str | None]] = {}
    for h in header:
        hl = h.strip().lower()
        if not hl.endswith("_spend"):
            continue
        base = hl[: -len("_spend")]
        cid = _channel_id(base)
        if not cid:
            continue
        if cid in channels:
            raise SommmelierImportError(
                "E_IMPORT_CHANNEL_CLASH",
                f"two spend columns become channel {cid!r}",
                "Rename one so the channel names differ in letters or digits.",
            )
        imp = next(
            (
                lower[c]
                for c in (f"{base}_impressions", f"{base}_impression", f"{base}_imps")
                if c in lower
            ),
            None,
        )
        channels[cid] = {"spend": h, "impressions": imp}
        used.update(c for c in (h, imp) if c)
        dropped = [lower[c] for c in (f"{base}_reach", f"{base}_frequency") if c in lower]
        if dropped:
            used.update(dropped)
            _warn(
                warnings,
                "W_IMPORT_REACH_DROPPED",
                f"{', '.join(dropped)} not imported",
                "Weekly reach and frequency can't be split into days; Caliper models spend "
                "and impressions. Nothing to do unless you can export daily reach.",
            )
    if not channels:
        raise SommmelierImportError(
            "E_IMPORT_NO_CHANNELS",
            "no {channel}_spend columns",
            "Name each channel's spend column <channel>_spend, e.g. meta_spend.",
        )

    controls: dict[str, str] = {}
    as_control: dict[str, list[str]] = {"organic": [], "treatment": []}
    for h in header:
        hl = h.strip().lower()
        if h in used:
            continue
        kind = None
        if hl.endswith("_control") or hl in COMMON_CONTROLS:
            kind = "control"
        elif hl.endswith("_organic"):
            kind = "organic"
        elif hl.endswith("_treatment"):
            kind = "treatment"
        if kind is None:
            continue
        name = _channel_id(hl)
        if name in controls:
            raise SommmelierImportError(
                "E_IMPORT_CONTROL_CLASH",
                f"two columns become control {name!r}",
                "Rename one so the names differ in letters or digits.",
            )
        controls[name] = h
        used.add(h)
        if kind != "control":
            as_control[kind].append(h)
    if as_control["organic"]:
        _warn(
            warnings,
            "W_IMPORT_ORGANIC_AS_CONTROL",
            f"{', '.join(as_control['organic'])} imported as controls",
            "Caliper has no organic-media variable: these enter the model as controls, with no "
            "carryover or saturation, and get no ROI.",
        )
    if as_control["treatment"]:
        _warn(
            warnings,
            "W_IMPORT_TREATMENT_AS_CONTROL",
            f"{', '.join(as_control['treatment'])} imported as controls",
            "Caliper has no separate treatment variable: these enter the model as controls.",
        )

    rev_col = lower.get("revenue") if not is_revenue else None
    rpk_col = next((lower[c] for c in REVENUE_PER_KPI_COLUMNS if c in lower), None)
    if rev_col:
        used.add(rev_col)
    if rpk_col:
        used.add(rpk_col)

    # Parse rows.
    parsed: dict[tuple[date, str], dict[str, Any]] = {}
    for i, r in enumerate(raw, start=2):
        d = _parse_date(r.get(date_col) or "", i)
        g = (r.get(geo_col) or "").strip()
        if not g:
            raise SommmelierImportError(
                "E_IMPORT_VALUE", f"line {i}: blank geo", "Every row needs a geo."
            )
        if g.upper() in RESERVED_GEOS:
            raise SommmelierImportError(
                "E_IMPORT_VALUE",
                f"line {i}: geo {g!r} is reserved in Caliper",
                "Rename the geo: UNKNOWN and NATIONAL have a fixed meaning in the data contract.",
            )
        if (d, g) in parsed:
            raise SommmelierImportError(
                "E_IMPORT_DUPLICATE",
                f"line {i}: a second row for {g} on {d}",
                "Keep one row per geo per period (sum or dedupe them first).",
            )
        parsed[(d, g)] = {
            "line": i,
            "population": _number(r.get(pop_col), pop_col, i),
            "kpi": _number(r.get(kpi_col), kpi_col, i),
            "revenue": _number(r.get(rev_col), rev_col, i) if rev_col else None,
            "rpk": _number(r.get(rpk_col), rpk_col, i) if rpk_col else None,
            "media": {
                cid: (
                    _number(r.get(c["spend"]), c["spend"], i),  # type: ignore[arg-type]
                    _number(r.get(c["impressions"]), c["impressions"], i)  # type: ignore[arg-type]
                    if c["impressions"]
                    else None,
                )
                for cid, c in channels.items()
            },
            "controls": {n: _number(r.get(c), c, i) for n, c in controls.items()},
        }

    dates = sorted({d for d, _ in parsed})
    step = _cadence(dates)
    cadence = "weekly" if step == 7 else "daily"
    geos = sorted({g for _, g in parsed})
    # A weekly row covers its date and the six days after (week_label start) or before (end).
    lead = step - 1 if week_label == "end" else 0
    first, last = dates[0] - timedelta(days=lead), dates[-1] + timedelta(days=step - 1 - lead)
    if step == 7:
        wd = dates[0].strftime("%A")
        _warn(
            warnings,
            "W_IMPORT_WEEKLY_SPREAD",
            f"weekly rows (dated {wd}s, taken as each week's {'last' if lead else 'first'} day) "
            "spread evenly over their seven days",
            "Weekly fits see exactly the CSV's weeks. Daily tools don't: designing or reading a "
            "geo test (caliper design, readout, guard) and daily-grain fits need real daily data, "
            "as seven equal days would overstate their precision. If the dates are week "
            "endings, import with --week-label end.",
        )

    every = [
        dates[0] + timedelta(days=k * step) for k in range((dates[-1] - dates[0]).days // step + 1)
    ]
    holes = [(d, g) for d in every for g in geos if (d, g) not in parsed]
    if holes:
        ex = ", ".join(f"{g} {d}" for d, g in holes[:3])
        _warn(
            warnings,
            "W_IMPORT_MISSING_ROWS",
            f"{len(holes)} geo-{'week' if step == 7 else 'day'}(s) have no row (e.g. {ex})",
            "Their KPI is unobserved (left out, never zero) and their spend is zero. If a "
            "channel did spend then, add the rows and import again.",
        )

    # Population: one per geo.
    population: dict[str, int] = {}
    for g in geos:
        vals = [p["population"] for (d, gg), p in parsed.items() if gg == g]
        vals = [v for v in vals if v is not None]
        if not vals or max(vals) <= 0:
            raise SommmelierImportError(
                "E_IMPORT_POPULATION",
                f"geo {g!r} has no positive population",
                "Fill in the geo's population (people or households); it scales the model.",
            )
        if min(vals) != max(vals):
            _warn(
                warnings,
                "W_IMPORT_POPULATION_VARIES",
                f"{g}'s population varies ({min(vals):,.0f} to {max(vals):,.0f}); the latest is used",
                "Caliper takes one population per geo.",
            )
        latest = max((d for d, gg in parsed if gg == g))
        population[g] = max(1, round(parsed[(latest, g)]["population"] or max(vals)))

    # KPI value.
    kpi_def: dict[str, Any] = {"name": kpi_name, "is_revenue": is_revenue}
    kpi_def["description"] = f"Imported from Sommmelier column {kpi_col!r}"
    if not is_revenue:
        # Sommmelier's order (`model/builder.py`): a revenue-per-KPI column first, then revenue.
        rpk, how, per = None, None, []
        if rpk_col:
            pairs = [
                (p["kpi"], p["rpk"])
                for p in parsed.values()
                if p["kpi"] is not None and p["rpk"] is not None
            ]
            w = sum(k for k, _ in pairs)
            if w > 0:
                rpk = sum(k * v for k, v in pairs) / w
                per = [v for _, v in pairs]
                how = f"{rpk_col} weighted by {kpi_col}"
        both = [
            (p["kpi"], p["revenue"])
            for p in parsed.values()
            if rev_col and p["kpi"] is not None and p["revenue"] is not None
        ]
        if rpk is None and both and sum(k for k, _ in both) > 0:
            rpk = sum(v for _, v in both) / sum(k for k, _ in both)
            per = [v / k for k, v in both if k > 0]
            how = f"total {rev_col} over total {kpi_col}"
        elif rpk is not None and rev_col:
            _warn(
                warnings,
                "W_IMPORT_REVENUE_COLUMNS",
                f"both {rpk_col} and {rev_col} are present; {rpk_col} is used, as Sommmelier did",
                f"Check they agree: {rev_col} divided by {kpi_col} should equal {rpk_col}.",
            )
        if rpk is not None and rpk > 0:
            kpi_def["revenue_per_kpi"] = float(f"{rpk:.6g}")
            lo, hi = min(per), max(per)
            if hi > lo * 1.05:
                _warn(
                    warnings,
                    "W_IMPORT_REVENUE_PER_KPI_AVERAGED",
                    f"value per {kpi_name} ranges {lo:.4g} to {hi:.4g} across rows; one "
                    f"average ({kpi_def['revenue_per_kpi']}, {how}) is used",
                    "The contract takes one value per KPI unit. If it changed a lot (a price "
                    "change), model revenue instead: --kpi revenue.",
                )
        else:
            _warn(
                warnings,
                "W_IMPORT_NO_KPI_VALUE",
                f"no revenue for {kpi_name}: returns will be in {kpi_name} per unit of spend",
                "Add a revenue or revenue_per_conversion column (or set kpi.revenue_per_kpi in "
                "dataset.yaml) to get ROI in money.",
            )

    ignored = [h for h in header if h not in used]
    if ignored:
        _warn(
            warnings,
            "W_IMPORT_COLUMN_IGNORED",
            f"not imported: {', '.join(repr(h) for h in ignored)}",
            "Rename a column with Sommmelier's suffixes (_spend, _impressions, _control, "
            "_organic, _treatment) if it should be in the model.",
        )

    # Rows, spread over days.
    media_rows: list[dict[str, Any]] = []
    kpi_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    negative = []
    for (d, g), p in sorted(parsed.items()):
        days = [d + timedelta(days=k - lead) for k in range(step)]
        for cid, (spend, imp) in p["media"].items():
            s = spend or 0.0
            if s < 0 or (imp is not None and imp < 0):
                negative.append(f"{cid} {g} {d}")
            if s == 0 and not imp:
                continue  # absent media is zero spend
            for day in days:
                media_rows.append(
                    {
                        "date": day,
                        "geo_id": g,
                        "channel_id": cid,
                        "spend": s / step,
                        "impressions": None if imp is None else imp / step,
                    }
                )
        if p["kpi"] is not None:
            for day in days:
                kpi_rows.append(
                    {
                        "date": day,
                        "geo_id": g,
                        "kpi_name": kpi_name,
                        "value": p["kpi"] / step,
                        "observed": True,
                    }
                )
        for name, v in p["controls"].items():
            if v is None:
                continue
            for day in days:
                control_rows.append({"date": day, "geo_id": g, "control_name": name, "value": v})
    blank_kpi = sum(1 for p in parsed.values() if p["kpi"] is None)
    if blank_kpi:
        _warn(
            warnings,
            "W_IMPORT_KPI_BLANK",
            f"{blank_kpi} row(s) have no {kpi_col}: those periods are unobserved",
            "Left out of the fit, never read as zero sales. Fill them in if the figure exists.",
        )
    if negative:
        _warn(
            warnings,
            "W_IMPORT_NEGATIVE",
            f"negative spend or impressions in {len(negative)} cell(s) (e.g. {negative[0]})",
            "Written as they are; `caliper data validate` refuses them. Fix the source "
            "(refunds belong in the period they reverse).",
        )

    if brand is None or currency is None or timezone is None or geo_unit is None:
        assumed = []
        if brand is None:
            brand = csv_path.stem
            assumed.append(f"brand {brand!r}")
        if currency is None:
            currency = "USD"
            assumed.append("currency USD")
        if timezone is None:
            timezone = "UTC"
            assumed.append("timezone UTC")
        if geo_unit is None:
            geo_unit = "market"
            assumed.append("geo unit market")
        _warn(
            warnings,
            "W_IMPORT_ASSUMED",
            f"not given, so assumed: {', '.join(assumed)}",
            "Sommmelier's CSV doesn't say; pass --brand, --currency, --timezone and --geo-unit, "
            "or edit dataset.yaml. The timezone sets which days count as complete, the "
            "currency and timezone are checked against ad accounts before a test, and the "
            "geo unit labels the model.",
        )

    manifest = {
        "contract_version": DATA_CONTRACT_VERSION,
        "brand": brand,
        "reporting_currency": currency,
        "timezone": timezone,
        "kpi": kpi_def,
        "geo_unit": geo_unit,
        "complete": {"start": first.isoformat(), "end": last.isoformat()},
        "notes": f"Imported from Sommmelier CSV {csv_path.name} ({cadence} rows"
        + (
            f", each week spread evenly over its seven days, dates taken as the week's "
            f"{'last' if lead else 'first'} day; not valid for geo-test design or readouts, "
            "which need real daily data"
            if step == 7
            else ""
        )
        + ") by caliper data import-sommmelier.",
    }

    drafts = (
        _experiment_drafts(calibration, kpi_def, set(channels), warnings) if calibration else []
    )

    out.mkdir(parents=True, exist_ok=True)
    kept = [f.name for f in out.glob("experiments.*")] if out.exists() else []
    if kept:
        _warn(
            warnings,
            "W_IMPORT_KEPT_EXPERIMENTS",
            f"kept {', '.join(kept)} from the earlier import",
            "Experiments are dated by hand, so --overwrite leaves them; delete the file to drop them.",
        )
    for stale in ("media_daily", "kpi_daily", "geos", "channels", "controls_daily"):
        for ext in ("parquet", "csv"):
            (out / f"{stale}.{ext}").unlink(missing_ok=True)
    (out / "dataset.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    schema_media = pa.schema(
        [
            ("date", pa.date32()),
            ("geo_id", pa.string()),
            ("channel_id", pa.string()),
            ("spend", pa.float64()),
            ("impressions", pa.float64()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(media_rows, schema=schema_media), out / "media_daily.parquet"
    )
    pq.write_table(
        pa.Table.from_pylist(
            kpi_rows,
            schema=pa.schema(
                [
                    ("date", pa.date32()),
                    ("geo_id", pa.string()),
                    ("kpi_name", pa.string()),
                    ("value", pa.float64()),
                    ("observed", pa.bool_()),
                ]
            ),
        ),
        out / "kpi_daily.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [{"geo_id": g, "name": g, "population": population[g]} for g in geos],
            schema=pa.schema(
                [("geo_id", pa.string()), ("name", pa.string()), ("population", pa.int64())]
            ),
        ),
        out / "geos.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "channel_id": cid,
                    "platform": PLATFORMS.get(cid),
                    "has_geo": True,
                    "name": channels[cid]["spend"][: -len("_spend")],  # type: ignore[index]
                }
                for cid in channels
            ],
            schema=pa.schema(
                [
                    ("channel_id", pa.string()),
                    ("platform", pa.string()),
                    ("has_geo", pa.bool_()),
                    ("name", pa.string()),
                ]
            ),
        ),
        out / "channels.parquet",
    )
    if control_rows:
        pq.write_table(
            pa.Table.from_pylist(
                control_rows,
                schema=pa.schema(
                    [
                        ("date", pa.date32()),
                        ("geo_id", pa.string()),
                        ("control_name", pa.string()),
                        ("value", pa.float64()),
                    ]
                ),
            ),
            out / "controls_daily.parquet",
        )
    return ImportResult(
        out=out,
        cadence=cadence,
        first_day=first,
        last_day=last,
        geos=geos,
        channels=list(channels),
        kpi=kpi_def,
        controls=sorted(controls),
        rows={
            "media_daily": len(media_rows),
            "kpi_daily": len(kpi_rows),
            "geos": len(geos),
            "channels": len(channels),
            "controls_daily": len(control_rows),
        },
        warnings=warnings,
        experiment_drafts=drafts,
    )


def _experiment_drafts(
    path: Path, kpi_def: dict[str, Any], channels: set[str], warnings: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """Sommmelier experiments as contract `experiments` rows with no dates (D648)."""
    try:
        cal = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SommmelierImportError(
            "E_IMPORT_CALIBRATION",
            f"can't read {path}: {exc}",
            "Pass Sommmelier's data/calibration.json, or leave --calibration out.",
        ) from None
    if not isinstance(cal, dict):
        raise SommmelierImportError(
            "E_IMPORT_CALIBRATION",
            f"{path} is not a JSON object",
            "Pass Sommmelier's calibration.json.",
        )
    exps = cal.get("experiments") or []
    if not isinstance(exps, list) or not all(isinstance(e, dict) for e in exps):
        raise SommmelierImportError(
            "E_IMPORT_CALIBRATION",
            f"{path}: experiments must be a list of objects",
            "Pass Sommmelier's calibration.json as it wrote it.",
        )

    def num(e: dict[str, Any], k: str, n: int) -> float | None:
        v = e.get(k)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise SommmelierImportError(
                "E_IMPORT_CALIBRATION",
                f"{path}: experiment {n}'s {k} is {v!r}, not a number",
                "Write it as a plain number (no quotes), or remove it.",
            )
        return float(v)

    drafts: list[dict[str, Any]] = []
    skipped: list[str] = []
    ambiguous: list[str] = []
    no_interval: list[str] = []
    other_kind: list[str] = []
    rpk = kpi_def.get("revenue_per_kpi")
    for n, e in enumerate(exps, start=1):
        ch = _channel_id(str(e.get("channel", "")))
        label = f"experiment {n} ({e.get('channel')})"
        conv, spend = num(e, "test_conversions", n), num(e, "test_spend", n)
        lift, lo, hi = (num(e, k, n) for k in ("lift_estimate", "lift_ci_lower", "lift_ci_upper"))
        if ch not in channels:
            skipped.append(f"{label}: no such channel in the CSV")
            continue
        if not (conv and spend and spend > 0 and lift is not None):
            skipped.append(f"{label}: needs lift_estimate, test_conversions and test_spend")
            continue
        # Sommmelier (`experiment_to_prior`): ROI = lift x test_conversions / test_spend, in the
        # KPI's units per unit of spend; Caliper's `roi` is revenue per unit of spend.
        per_spend = conv / spend
        metric = e.get("metric")
        scale: float | None = per_spend
        if metric not in ("monetary_roi", "incremental_kpi_per_currency"):
            skipped.append(f"{label}: unknown metric {metric!r}")
            continue
        if not kpi_def["is_revenue"]:
            if metric == "incremental_kpi_per_currency":
                if not rpk:
                    skipped.append(
                        f"{label}: in {kpi_def['name']} per currency, and no value per unit"
                    )
                    continue
                scale = per_spend * rpk
            else:
                # Sommmelier labels every test monetary_roi when the CSV has revenue, but its
                # test_conversions are conversions: the figure may be conversions per currency.
                scale = None
                ambiguous.append(
                    f"{label}: {lift * per_spend:.4g} if test_conversions was revenue, "
                    + (f"{lift * per_spend * rpk:.4g}" if rpk else "unknown")
                    + " if it was conversions"
                )
        kind = KINDS.get(str(e.get("experiment_type", "")).lower())
        if kind is None or str(e.get("experiment_type", "")).lower() == "geo_lift":
            other_kind.append(f"{label}: {e.get('experiment_type')!r} -> {kind or 'other'}")
        if lo is None or hi is None:
            no_interval.append(label)
        weeks = e.get("test_period_weeks")

        def r(x: float | None, scale: float | None = scale) -> float | None:
            return None if x is None or scale is None else float(f"{x * scale:.6g}")

        drafts.append(
            {
                "experiment_id": f"sommmelier_{n}_{ch}",
                "channel_id": ch,
                "kind": kind or "other",
                "start_date": None,
                "end_date": None,
                "geo_ids": None,
                "kpi_name": kpi_def["name"],
                "estimate": r(lift),
                "ci_low": r(lo),
                "ci_high": r(hi),
                "ci_level": 0.9,
                "unit": "roi",
                "notes": "Imported from Sommmelier"
                + (f" ({weeks} weeks)" if weeks else "")
                + (f": {e['notes']}" if e.get("notes") else "")
                + f". Lift {lift:g} of {conv:g} test-period {kpi_def['name']} over "
                f"{spend:g} spend (if that total includes the lift, the ROI is overstated "
                f"by a factor {1 + lift:g}). Dates and treated geos to be filled in."
                + (" Estimate to be filled in: see the units warning." if scale is None else ""),
            }
        )
    if ambiguous:
        _warn(
            warnings,
            "W_IMPORT_EXPERIMENT_UNITS_AMBIGUOUS",
            "; ".join(ambiguous),
            "These say monetary_roi but the KPI is a count, so the ROI depends on whether "
            "test_conversions held revenue or conversions. Ask whoever ran the test and fill in "
            "estimate, ci_low and ci_high (revenue per unit of spend) in the draft.",
        )
    if no_interval:
        _warn(
            warnings,
            "W_IMPORT_EXPERIMENT_NO_INTERVAL",
            f"{', '.join(no_interval)} have no interval",
            "Caliper doesn't calibrate on a test without one (Sommmelier assumed a wide one). "
            "Add ci_low and ci_high from the test's readout.",
        )
    if other_kind:
        _warn(
            warnings,
            "W_IMPORT_EXPERIMENT_KIND",
            "; ".join(other_kind),
            "Sommmelier's geo_lift may be a holdout or a scale-up; set kind to geo_holdout or "
            "geo_scale as the test was run.",
        )
    if drafts:
        _warn(
            warnings,
            "W_IMPORT_EXPERIMENTS_NEED_DATES",
            f"{len(drafts)} experiment(s) converted to ROI but not written: Sommmelier "
            "records have no dates",
            "Each is in data.experiment_drafts. Fill in start_date, end_date (and geo_ids for a "
            "geo test), save them as experiments.csv in the dataset folder, then validate. "
            "Sommmelier treated the interval as 90%; check that with whoever ran the test. "
            "Caliper takes the interval as given, while Sommmelier widened it (a log-ROI sigma "
            "of at least 1.5), so the same test pulls the model much harder here.",
        )
    if skipped:
        _warn(
            warnings,
            "W_IMPORT_EXPERIMENT_SKIPPED",
            "; ".join(skipped),
            "Add the missing fields in calibration.json, or enter the test as experiments.csv.",
        )
    others = [k for k in ("platform_conversions", "prior_beliefs") if cal.get(k)]
    if others:
        _warn(
            warnings,
            "W_IMPORT_PRIORS_NOT_USED",
            f"{' and '.join(others)} not imported",
            "Caliper doesn't set priors from platform-reported conversions or team beliefs; "
            "geo tests are what narrow a channel's range. Note them in context/ if useful.",
        )
    return drafts

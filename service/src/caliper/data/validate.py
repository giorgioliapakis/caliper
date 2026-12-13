"""`caliper data validate`: every check on a contract dataset, every problem listed.

Each finding has a stable code (`E_DATA_*` blocks loading, `W_DATA_*` loads
but needs a look), the table it's about, a count, up to three example rows
and a hint written for the agent preparing the data. Checks run in SQL on the
typed DuckDB views from `caliper.data.source`. CHECKS lists them all; the
prepare-data and validate-data skills explain each one (D112).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from caliper import clock
from caliper.contracts import Problem
from caliper.contracts.data import NATIONAL_GEO, RESERVED_GEOS, TABLES, UNKNOWN_GEO, DataManifest
from caliper.data.rules import (
    control_outliers,
    declared_spend_end,
    kpi_level,
    late_start,
    level_shifts,
    regional_trends,
    spend_gaps,
    spend_scale_jumps,
)
from caliper.data.source import Source, open_source

#: Share of a channel's spend in UNKNOWN above which the warning says it's a problem.
UNKNOWN_SHARE_HIGH = 0.10
#: Observed share of the KPI's geo-days below which the dataset can't be loaded.
KPI_COVERAGE_MIN = 0.5
#: Days of observed zero KPI in a geo that normally reports, while most others report.
KPI_ZERO_RUN_DAYS = 3

#: code -> (severity, what it means). The skills document each one.
CHECKS: dict[str, tuple[str, str]] = {
    "E_DATA_SOURCE_MISSING": ("error", "The path isn't a directory"),
    "E_DATA_SOURCE_UNREADABLE": ("error", "The Postgres schema can't be read"),
    "E_DATA_MANIFEST_MISSING": ("error", "No dataset.yaml"),
    "E_DATA_MANIFEST_INVALID": ("error", "dataset.yaml doesn't match the data_manifest schema"),
    "E_DATA_TABLE_MISSING": ("error", "A required table isn't there"),
    "E_DATA_TABLE_AMBIGUOUS": ("error", "A table exists as both Parquet and CSV"),
    "E_DATA_TABLE_UNREADABLE": ("error", "A table file can't be read"),
    "E_DATA_COLUMN_MISSING": ("error", "A required column isn't there"),
    "W_DATA_COLUMN_UNKNOWN": ("warning", "A column the contract doesn't define (ignored)"),
    "E_DATA_TYPE": ("error", "Values that don't parse as the column's type"),
    "E_DATA_NULL": ("error", "Required values that are empty"),
    "E_DATA_DUPLICATE_KEY": ("error", "The same key on more than one row"),
    "E_DATA_NON_FINITE": ("error", "NaN or infinite numbers"),
    "E_DATA_NEGATIVE": ("error", "Negative spend, delivery or KPI"),
    "E_DATA_CURRENCY": ("error", "Money not in the reporting currency"),
    "E_DATA_RESERVED_GEO": ("error", "geos defines UNKNOWN or NATIONAL"),
    "E_DATA_POPULATION": ("error", "Geo population that isn't a whole number above zero"),
    "E_DATA_CHANNEL_ID": ("error", "channel_id that isn't lowercase letters, digits and _"),
    "E_DATA_UNKNOWN_GEO": ("error", "geo_id that isn't in geos"),
    "E_DATA_UNKNOWN_CHANNEL": ("error", "channel_id that isn't in channels"),
    "W_DATA_NATIONAL_MISMATCH": ("warning", "NATIONAL rows for a geo channel, or the reverse"),
    "W_DATA_CHANNEL_NO_SPEND": ("warning", "A channel with no spend in the complete range"),
    "E_DATA_COMPLETE_IN_FUTURE": ("error", "The complete range includes today or later"),
    "E_DATA_COMPLETE_BEYOND_DATA": ("error", "The complete range runs past the data"),
    "W_DATA_ROWS_OUTSIDE_COMPLETE": ("warning", "Rows outside the complete range (not loaded)"),
    "W_DATA_CHANNEL_ENDS_EARLY": (
        "warning",
        "An always-on channel stops a few days before the end: late data?",
    ),
    "W_DATA_CHANNEL_WENT_DARK": (
        "warning",
        "A channel with no spend for more than a week at the end: paused, or missing rows?",
    ),
    "E_DATA_CHANNEL_ACTIVE_RANGE": ("error", "A channel's active_to is before its active_from"),
    "E_DATA_SPEND_OUTSIDE_ACTIVE": (
        "error",
        "Spend on days a channel declared it wasn't live (before active_from or after active_to)",
    ),
    "W_DATA_CHANNEL_GAP": (
        "warning",
        "An always-on channel with no spend for days mid-range: paused, or missing rows?",
    ),
    "W_DATA_CHANNEL_STARTS_LATE": (
        "warning",
        "A channel's first spend is weeks into the range: launched then, or rows missing?",
    ),
    "W_DATA_SPEND_SCALE_JUMP": (
        "warning",
        "A channel's spend 20x above or below its usual level on some days: a unit slip?",
    ),
    "W_DATA_MEDIA_DAY_EMPTY": ("warning", "Days in the range with no media rows at all"),
    "E_DATA_KPI_NOT_FOUND": ("error", "No rows for the manifest's KPI"),
    "E_DATA_KPI_VALUE_MISSING": ("error", "Observed KPI rows without a value"),
    "E_DATA_KPI_DAY_EMPTY": ("error", "Days in the range with no row for the KPI in any geo"),
    "E_DATA_KPI_COVERAGE": ("error", "Under half the KPI's geo-days are observed"),
    "W_DATA_KPI_UNOBSERVED": ("warning", "KPI geo-days that are unobserved"),
    "W_DATA_KPI_ZERO_RUN": ("warning", "Observed zero KPI for days while other geos report"),
    "W_DATA_KPI_LEVEL_SHIFT": (
        "warning",
        "The KPI steps to a new level and stays there, and spend doesn't explain it",
    ),
    "W_DATA_REGIONAL_TREND": (
        "warning",
        "Some geos' KPI grows or shrinks steadily against the rest, and spend didn't follow",
    ),
    "W_DATA_UNKNOWN_GEO_SPEND": ("warning", "Spend the company couldn't place in a geo"),
    "W_DATA_SPEND_WITHOUT_EXPOSURE": ("warning", "Spend with zero impressions"),
    "W_DATA_EXPOSURE_PARTIAL": ("warning", "Impressions on some of a channel's rows only"),
    "W_DATA_CLICKS_EXCEED_IMPRESSIONS": ("warning", "More clicks than impressions"),
    "E_DATA_CONTROL_INCOMPLETE": ("error", "A control missing for some geo-days in the range"),
    "W_DATA_CONTROL_OUTLIER": ("warning", "Control values far outside the control's usual range"),
    "E_DATA_EXPERIMENT_DATES": ("error", "An experiment that ends before it starts"),
    "E_DATA_EXPERIMENT_INTERVAL": ("error", "An experiment estimate outside its interval"),
}


@dataclass
class Finding:
    code: str
    table: str | None
    message: str
    hint: str
    count: int = 1
    examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def severity(self) -> str:
        return CHECKS[self.code][0]

    def problem(self) -> Problem:
        where = f"[{self.table}] " if self.table else ""
        return Problem(code=self.code, message=f"{where}{self.message}", hint=self.hint)

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "table": self.table,
            "count": self.count,
            "message": self.message,
            "hint": self.hint,
            "examples": self.examples[:3],
        }


@dataclass
class DataReport:
    origin: str
    manifest: DataManifest | None
    findings: list[Finding]
    summary: dict[str, Any]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "origin": self.origin,
            "manifest": self.manifest.model_dump(mode="json") if self.manifest else None,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "findings": [f.as_dict() for f in self.findings],
            "summary": self.summary,
        }


def validate(
    source: str | Path, manifest: Path | None = None, schema: str | None = None
) -> tuple[DataReport, Source]:
    """Run every check. Returns the report and the open source (for loading)."""
    src = open_source(str(source), manifest, schema)
    v = _Validator(src)
    v.run()
    return DataReport(src.origin, src.manifest, v.findings, v.summary), src


def _jsonable(v: Any) -> Any:
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, float) and not np.isfinite(v):
        return str(v)
    return v


class _Validator:
    def __init__(self, src: Source) -> None:
        self.src = src
        self.con = src.con
        self.m = src.manifest
        self.findings: list[Finding] = [
            Finding(i.code, i.table, i.message, i.hint, i.count, i.examples) for i in src.issues
        ]
        self.summary: dict[str, Any] = {}

    # helpers ----------------------------------------------------------------
    def rows(self, sql: str, params: list | None = None, limit: int | None = 3) -> list[dict]:
        q = f"SELECT * FROM ({sql}) _q" + (f" LIMIT {limit}" if limit else "")
        cur = self.con.execute(q, params or [])
        cols = [d[0] for d in cur.description]
        return [{c: _jsonable(v) for c, v in zip(cols, r, strict=True)} for r in cur.fetchall()]

    def scalar(self, sql: str, params: list | None = None) -> Any:
        return self.con.execute(sql, params or []).fetchone()[0]

    def flag(self, code: str, table: str | None, where_sql: str, message: str, hint: str) -> int:
        """Count rows of `table` matching `where_sql`; add a finding if any."""
        n = self.scalar(f"SELECT count(*) FROM {table} WHERE {where_sql}")
        if n:
            ex = self.rows(
                f"SELECT COLUMNS(c -> NOT starts_with(c, '_has_')) FROM {table} WHERE {where_sql}"
            )
            self.findings.append(Finding(code, table, f"{message}: {n} row(s).", hint, n, ex))
        return n

    def has(self, table: str) -> bool:
        return table in self.src.present

    @property
    def rng(self) -> tuple[date, date] | None:
        return (self.m.complete.start, self.m.complete.end) if self.m else None

    # checks -----------------------------------------------------------------
    def run(self) -> None:
        self.shape()
        self.rows_check()
        self.references()
        self.summary["tables"] = {
            t: int(self.scalar(f"SELECT count(*) FROM {t}")) for t in sorted(self.src.present)
        }
        if self.m is None or not {"media_daily", "kpi_daily", "geos"} <= self.src.present:
            return
        self.complete_range()
        self.kpi()
        self.media()
        self.controls()
        self.level_shift()
        self.regional_trend()
        self.experiments()

    def shape(self) -> None:
        for name, cols in self.src.columns.items():
            spec = TABLES[name]
            missing = [c for c, req in spec.columns.items() if req and c not in cols]
            if missing:
                self.findings.append(
                    Finding(
                        "E_DATA_COLUMN_MISSING",
                        name,
                        f"Missing required column(s) {missing}.",
                        f"{name} needs {[c for c, r in spec.columns.items() if r]}; "
                        f"optional: {[c for c, r in spec.columns.items() if not r]}.",
                        len(missing),
                    )
                )
            extra = [c for c in cols if c not in spec.columns]
            if extra:
                self.findings.append(
                    Finding(
                        "W_DATA_COLUMN_UNKNOWN",
                        name,
                        f"Column(s) the contract doesn't define, ignored: {extra}.",
                        "Drop them, or rename them if they're a contract column under another "
                        "name.",
                        len(extra),
                    )
                )
            bad = [f'(_has_{c} AND "{c}" IS NULL)' for c in spec.columns if c in cols]
            if bad:
                self.flag(
                    "E_DATA_TYPE",
                    name,
                    " OR ".join(bad),
                    "Values that don't parse as the column's type",
                    "Dates are YYYY-MM-DD; numbers plain decimals (no currency symbols or "
                    "thousands separators); booleans true/false.",
                )

    def rows_check(self) -> None:
        for name, spec in TABLES.items():
            if not self.has(name):
                continue
            cols = self.src.columns[name]
            req = [c for c, r in spec.columns.items() if r and c in cols]
            if req:
                # a type error is already reported; only count genuinely empty values
                self.flag(
                    "E_DATA_NULL",
                    name,
                    " OR ".join(f'(NOT _has_{c} AND "{c}" IS NULL)' for c in req),
                    f"Empty values in required columns {req}",
                    "Fill them, or drop the rows if they aren't real.",
                )
            key = [c for c in spec.key if c in cols]
            if len(key) == len(spec.key):
                k = ", ".join(f'"{c}"' for c in key)
                n = self.scalar(
                    f"SELECT coalesce(sum(n), 0) FROM (SELECT count(*) n FROM {name} "
                    f"GROUP BY {k} HAVING count(*) > 1)"
                )
                if n:
                    ex = self.rows(
                        f"SELECT {k}, count(*) AS copies FROM {name} GROUP BY {k} "
                        "HAVING count(*) > 1 ORDER BY 1"
                    )
                    hint = {
                        "media_daily": "Keep only the latest restated row per date, geo and "
                        "channel, and sum campaigns and platform geo keys that map to the same geo.",
                        "kpi_daily": "Keep one row per date, geo and KPI. Two sources writing one "
                        "KPI name (two shops, Shopify and GA4) must be summed on purpose, or get "
                        "different kpi_names.",
                    }.get(name, "Keep one row per key.")
                    self.findings.append(
                        Finding(
                            "E_DATA_DUPLICATE_KEY",
                            name,
                            f"{n} rows share a key ({', '.join(key)}).",
                            hint,
                            int(n),
                            ex,
                        )
                    )
        nums = {
            "media_daily": ["spend", "impressions", "clicks", "reach"],
            "kpi_daily": ["value"],
            "controls_daily": ["value"],
            "geos": ["population"],
            "experiments": ["estimate", "ci_low", "ci_high"],
        }
        for name, cols in nums.items():
            if not self.has(name):
                continue
            self.flag(
                "E_DATA_NON_FINITE",
                name,
                " OR ".join(f'NOT isfinite("{c}")' for c in cols),
                f"NaN or infinite values in {cols}",
                "Usually a division by zero or a failed currency conversion upstream: fix the "
                "source query, don't replace them with zero.",
            )
        for name, cols in {
            "media_daily": ["spend", "impressions", "clicks", "reach"],
            "kpi_daily": ["value"],
        }.items():
            if self.has(name):
                self.flag(
                    "E_DATA_NEGATIVE",
                    name,
                    " OR ".join(f'"{c}" < 0' for c in cols),
                    f"Negative values in {cols}",
                    "Refunds and credits belong in the day they happened, netted, never below "
                    "zero for a day; check the sign convention of the source.",
                )
        if self.m is not None:
            cur = self.m.reporting_currency
            if self.has("media_daily") and "currency" in self.src.columns["media_daily"]:
                self.flag(
                    "E_DATA_CURRENCY",
                    "media_daily",
                    f"currency IS NOT NULL AND currency <> '{cur}'",
                    f"Spend not in the reporting currency {cur}",
                    f"Convert to {cur} at each transaction date's rate before export (not "
                    "today's rate), and use a finite rate above zero; then drop the currency "
                    "column or set it to the reporting currency.",
                )
        if self.has("geos"):
            self.flag(
                "E_DATA_RESERVED_GEO",
                "geos",
                f"geo_id IN {RESERVED_GEOS}",
                "UNKNOWN and NATIONAL are reserved geo ids",
                "Don't list them in geos; use them only in media_daily (and UNKNOWN in "
                "kpi_daily) for spend or sales you can't place.",
            )
            self.flag(
                "E_DATA_POPULATION",
                "geos",
                "population IS NOT NULL AND isfinite(population) "
                "AND (population <= 0 OR population <> floor(population))",
                "Population that isn't a whole number above zero",
                "Use the latest census or the platform's audience size for each geo.",
            )
        if self.has("channels"):
            self.flag(
                "E_DATA_CHANNEL_ID",
                "channels",
                "channel_id IS NOT NULL AND NOT regexp_full_match(channel_id, '[a-z0-9_]+')",
                "channel_id that isn't lowercase letters, digits and _",
                "Use ids like meta, google_search, tv.",
            )

    def references(self) -> None:
        geos = "(SELECT geo_id FROM geos)"
        if self.has("geos"):
            for name, allowed in (
                ("media_daily", RESERVED_GEOS),
                ("kpi_daily", (UNKNOWN_GEO,)),
                ("controls_daily", ()),
            ):
                if not self.has(name):
                    continue
                extra = "".join(f" AND geo_id <> '{a}'" for a in allowed)
                self.flag(
                    "E_DATA_UNKNOWN_GEO",
                    name,
                    f"geo_id IS NOT NULL AND geo_id NOT IN {geos}{extra}",
                    "geo_id not listed in geos",
                    "Map every platform region to one of your geos with a crosswalk; what "
                    "can't be mapped goes to UNKNOWN (media and KPI), national-only media to "
                    "NATIONAL.",
                )
        if self.has("channels"):
            for name in ("media_daily", "experiments"):
                if self.has(name):
                    self.flag(
                        "E_DATA_UNKNOWN_CHANNEL",
                        name,
                        "channel_id IS NOT NULL AND channel_id NOT IN (SELECT channel_id FROM channels)",
                        "channel_id not listed in channels",
                        "Add the channel to channels, or fix the campaign-to-channel mapping.",
                    )
            if self.has("media_daily"):
                self.flag(
                    "W_DATA_NATIONAL_MISMATCH",
                    "media_daily",
                    "spend > 0 AND ((geo_id = 'NATIONAL' AND channel_id IN (SELECT channel_id "
                    "FROM channels WHERE has_geo)) OR (geo_id <> 'NATIONAL' AND channel_id IN "
                    "(SELECT channel_id FROM channels WHERE NOT has_geo)))",
                    "NATIONAL rows for a channel with has_geo true, or geo rows for one with "
                    "has_geo false",
                    "NATIONAL is for media bought nationally (spread by population on load); "
                    "set has_geo to match how the channel is bought.",
                )

    def complete_range(self) -> None:
        start, end = self.rng
        n_days = (end - start).days + 1
        self.summary["complete"] = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "days": n_days,
        }
        today = clock.today(self.m.timezone)  # CALIPER_TODAY pins it
        if end >= today:
            self.findings.append(
                Finding(
                    "E_DATA_COMPLETE_IN_FUTURE",
                    None,
                    f"complete.end is {end}, but today ({today} in {self.m.timezone}) isn't over.",
                    "End complete.end three days before the day you pull the data (pulled on the "
                    "20th: the 17th), so the newest days have settled; later rows can stay in "
                    "the export as provisional. Restatements further back are handled by "
                    "re-pulling each platform's restatement window on every refresh "
                    "(prepare-data, section 4).",
                )
            )
        last = self.scalar("SELECT max(date) FROM kpi_daily WHERE kpi_name = ?", [self.m.kpi.name])
        last_media = self.scalar("SELECT max(date) FROM media_daily")
        for what, d in (("kpi_daily", last), ("media_daily", last_media)):
            if d is not None and d < end:
                self.findings.append(
                    Finding(
                        "E_DATA_COMPLETE_BEYOND_DATA",
                        what,
                        f"complete.end is {end} but the last row is {d}.",
                        "Either the export is missing days or complete.end claims too much: "
                        "end it at the last day every table has settled."
                        + (
                            " If every channel really spent nothing on those last days, send "
                            "their zero-spend rows so the media table vouches for them."
                            if what == "media_daily"
                            else ""
                        ),
                    )
                )
        for name in ("media_daily", "kpi_daily", "controls_daily"):
            if self.has(name):
                n = self.scalar(
                    f"SELECT count(*) FROM {name} WHERE date < ? OR date > ?", [start, end]
                )
                if n:
                    self.findings.append(
                        Finding(
                            "W_DATA_ROWS_OUTSIDE_COMPLETE",
                            name,
                            f"{n} row(s) outside the complete range {start}..{end} won't be loaded.",
                            "Fine for provisional days; widen complete only once they've settled.",
                            int(n),
                        )
                    )

    def _geo_ids(self) -> list[str]:
        return [
            r[0]
            for r in self.con.execute(
                f"SELECT DISTINCT geo_id FROM geos WHERE geo_id IS NOT NULL "
                f"AND geo_id NOT IN {RESERVED_GEOS} ORDER BY 1"
            ).fetchall()
        ]

    def kpi(self) -> None:
        start, end = self.rng
        kpi = self.m.kpi.name
        n_any = self.scalar("SELECT count(*) FROM kpi_daily WHERE kpi_name = ?", [kpi])
        if not n_any:
            names = [
                r[0] for r in self.con.execute("SELECT DISTINCT kpi_name FROM kpi_daily").fetchall()
            ]
            self.findings.append(
                Finding(
                    "E_DATA_KPI_NOT_FOUND",
                    "kpi_daily",
                    f"No rows for the manifest's KPI {kpi!r}; kpi_daily has {sorted(map(str, names))[:10]}.",
                    "Set kpi.name in dataset.yaml to the kpi_name to model.",
                )
            )
            return
        self.flag(
            "E_DATA_KPI_VALUE_MISSING",
            "kpi_daily",
            'observed AND "value" IS NULL AND NOT _has_value',
            "Rows marked observed with no value",
            "Send the value, or observed: false if the day wasn't measured.",
        )
        geos = self._geo_ids()
        n_days = (end - start).days + 1
        G = len(geos)
        if not G:
            return
        gi = {g: i for i, g in enumerate(geos)}
        vals = np.full((G, n_days), np.nan)
        present = np.zeros((G, n_days), dtype=bool)
        for d, g, v, obs in self.con.execute(
            "SELECT date, geo_id, value, observed FROM kpi_daily "
            "WHERE kpi_name = ? AND date BETWEEN ? AND ?",
            [kpi, start, end],
        ).fetchall():
            if g not in gi or d is None:
                continue
            t = (d - start).days
            present[gi[g], t] = True
            if obs and v is not None and np.isfinite(v):
                vals[gi[g], t] = v
        observed = ~np.isnan(vals)
        self._kpi_vals = vals
        share = float(observed.mean())
        self.summary["kpi"] = {"name": kpi, "observed_share": round(share, 4)}
        empty_days = [start + timedelta(days=int(t)) for t in np.nonzero(~present.any(axis=0))[0]]
        if empty_days:
            self.findings.append(
                Finding(
                    "E_DATA_KPI_DAY_EMPTY",
                    "kpi_daily",
                    f"{len(empty_days)} day(s) in the complete range have no {kpi} row in any geo "
                    f"(first {empty_days[0]}).",
                    "A whole missing day is almost always a failed export. If the KPI really "
                    "wasn't recorded, send those rows with observed: false.",
                    len(empty_days),
                    [{"date": d.isoformat()} for d in empty_days[:3]],
                )
            )
        if share < KPI_COVERAGE_MIN:
            self.findings.append(
                Finding(
                    "E_DATA_KPI_COVERAGE",
                    "kpi_daily",
                    f"Only {share:.0%} of {kpi}'s geo-days are observed.",
                    "Check the geo mapping of the KPI source (most rows may be in UNKNOWN), or "
                    "choose a coarser geo unit.",
                )
            )
        unobs = ~observed
        if unobs.any():
            per_geo = sorted(
                ((geos[g], int(unobs[g].sum())) for g in range(G) if unobs[g].any()),
                key=lambda x: -x[1],
            )
            self.findings.append(
                Finding(
                    "W_DATA_KPI_UNOBSERVED",
                    "kpi_daily",
                    f"{int(unobs.sum())} of {unobs.size} {kpi} geo-days are unobserved (absent or "
                    f"observed: false); they're masked, not treated as zero.",
                    "Expected for known tracking gaps. If these days really had zero sales, "
                    "send them as observed rows with value 0.",
                    int(unobs.sum()),
                    [{"geo_id": g, "unobserved_days": n} for g, n in per_geo[:3]],
                )
            )
        runs = _zero_runs(vals, KPI_ZERO_RUN_DAYS)
        if runs:
            ex = [
                {"geo_id": geos[g], "start": (start + timedelta(days=a)).isoformat(), "days": n}
                for g, a, n in runs
            ]
            self.findings.append(
                Finding(
                    "W_DATA_KPI_ZERO_RUN",
                    "kpi_daily",
                    f"{len(runs)} run(s) of {KPI_ZERO_RUN_DAYS}+ days of observed zero {kpi} in a "
                    "geo that normally reports, while most other geos report.",
                    "That's usually broken tracking, not zero sales: send those days with "
                    "observed: false (keep the value if you like).",
                    len(runs),
                    ex,
                )
            )

    def active_ranges(self) -> dict[str, tuple[date | None, date | None]]:
        """Each channel's declared live range (`channels.active_from`/`active_to`), checked:
        a range that ends before it starts, or spend outside it, is an error (D195). A
        channel that declares nothing is assumed live throughout."""
        if not self.has("channels") or not {"active_from", "active_to"} & set(
            self.src.columns.get("channels", [])
        ):
            return {}
        ranges = {
            c: (a, b)
            for c, a, b in self.con.execute(
                "SELECT channel_id, active_from, active_to FROM channels "
                "WHERE active_from IS NOT NULL OR active_to IS NOT NULL"
            ).fetchall()
        }
        bad = sorted(c for c, (a, b) in ranges.items() if a and b and b < a)
        if bad:
            self.findings.append(
                Finding(
                    "E_DATA_CHANNEL_ACTIVE_RANGE",
                    "channels",
                    f"active_to is before active_from for {bad}.",
                    "Swap them, or leave the one you don't know empty.",
                    len(bad),
                    [
                        {
                            "channel_id": c,
                            "active_from": str(ranges[c][0]),
                            "active_to": str(ranges[c][1]),
                        }
                        for c in bad
                    ],
                )
            )
        outside = self.con.execute(
            "SELECT m.channel_id, count(*), min(m.date), max(m.date) FROM media_daily m "
            "JOIN channels c USING (channel_id) WHERE m.spend > 0 AND "
            "((c.active_from IS NOT NULL AND m.date < c.active_from) OR "
            "(c.active_to IS NOT NULL AND m.date > c.active_to)) GROUP BY 1 ORDER BY 1"
        ).fetchall()
        if outside:
            n = sum(k for _, k, _, _ in outside)
            self.findings.append(
                Finding(
                    "E_DATA_SPEND_OUTSIDE_ACTIVE",
                    "media_daily",
                    f"Spend on {n} row(s) outside the channel's declared active range: "
                    + ", ".join(f"{c} ({k}, {lo} to {hi})" for c, k, lo, hi in outside)
                    + ".",
                    "Either the range in channels is wrong (fix active_from/active_to) or those "
                    "rows are (fix the export). The two can't both be right.",
                    n,
                    [
                        {"channel_id": c, "rows": k, "first": str(lo), "last": str(hi)}
                        for c, k, lo, hi in outside[:3]
                    ],
                )
            )
        return {c: r for c, r in ranges.items() if c not in bad}

    def media(self) -> None:
        start, end = self.rng
        rng = [start, end]
        by_ch = self.con.execute(
            "SELECT channel_id, sum(spend) AS total, "
            "coalesce(sum(spend) FILTER (WHERE geo_id = 'UNKNOWN'), 0) AS unplaced, "
            "max(date) FILTER (WHERE spend > 0) AS last_day "
            "FROM media_daily WHERE date BETWEEN ? AND ? GROUP BY channel_id ORDER BY 1",
            rng,
        ).fetchall()
        spend = {c: (t or 0.0, u or 0.0, last) for c, t, u, last in by_ch}
        self.summary["channels"] = {
            c: {
                "spend": round(t, 2),
                "unknown_share": round(u / t, 4) if t else 0.0,
                "last_spend_day": last.isoformat() if last else None,
            }
            for c, (t, u, last) in spend.items()
        }
        if self.has("channels"):
            listed = [
                r[0]
                for r in self.con.execute("SELECT channel_id FROM channels ORDER BY 1").fetchall()
            ]
            idle = [c for c in listed if not spend.get(c, (0,))[0]]
            if idle:
                self.findings.append(
                    Finding(
                        "W_DATA_CHANNEL_NO_SPEND",
                        "channels",
                        f"No spend in the complete range: {idle}.",
                        "Fine if they're dormant (they're left out of the model); otherwise "
                        "their media rows are missing.",
                        len(idle),
                    )
                )
        for c, (t, u, _) in spend.items():
            if t > 0 and u > 0:
                high = u / t > UNKNOWN_SHARE_HIGH
                self.findings.append(
                    Finding(
                        "W_DATA_UNKNOWN_GEO_SPEND",
                        "media_daily",
                        f"{c}: {u / t:.1%} of spend is in UNKNOWN"
                        + (" (too much to trust its geo split)." if high else "."),
                        "Extend the geo crosswalk (platform region names and codes to your geos); "
                        "UNKNOWN spend is left out of the model and lowers readiness.",
                    )
                )
        # how each channel's spend ends: the same rule readiness uses (caliper.data.rules)
        n_days = (end - start).days + 1
        daily = {c: np.zeros(n_days) for c in spend if c is not None}
        for c, d, s in self.con.execute(
            "SELECT channel_id, date, sum(spend) FROM media_daily "
            "WHERE date BETWEEN ? AND ? AND channel_id IS NOT NULL GROUP BY 1, 2",
            rng,
        ).fetchall():
            if s is not None and np.isfinite(s):
                daily[c][(d - start).days] = s
        active = self.active_ranges()
        for c in sorted(daily):
            _, until = active.get(c, (None, None))
            # a declared pause or end: the quiet days after active_to are expected, so only
            # the days up to it can say the channel went dark or is late (D195)
            e, last_i = declared_spend_end(daily[c], start, until)
            upto = start + timedelta(days=last_i)
            if e is None:
                continue
            where = "complete.end" if upto == end else "its declared active_to"
            last = start + timedelta(days=e.last)
            if e.kind == "late":
                self.findings.append(
                    Finding(
                        "W_DATA_CHANNEL_ENDS_EARLY",
                        "media_daily",
                        f"{c} spent on almost every day until {last}, then nothing for the last "
                        f"{e.days} day(s) before {where} ({upto}). Its newest rows may not "
                        "have arrived yet.",
                        f"Check the export has {c}'s latest days. If they're late, end complete.end "
                        f"at {last} or wait for them. If {c} really was paused or ended, declare "
                        f"it: set channels.active_to = {last} for {c} and this warning goes away "
                        "(missing rows look the same as a pause; only you know which it is), and "
                        "note why in context/data-sources.md.",
                        e.days,
                        [{"channel_id": c, "last_spend_day": last.isoformat(), "days": e.days}],
                    )
                )
            else:
                self.findings.append(
                    Finding(
                        "W_DATA_CHANNEL_WENT_DARK",
                        "media_daily",
                        f"{c} has no spend for the last {e.days} days before {where} ({upto}) "
                        f"(last spend {last}).",
                        f"Ask whoever runs {c} whether it was paused or stopped. If it was, that's "
                        "fine: those days count as zero spend, and its effect is measured from "
                        f"when it ran; declare it with channels.active_to = {last} for {c} and "
                        "this warning goes away; note why in context/data-sources.md. If it was "
                        "still running, its rows are missing: "
                        "fix the export.",
                        e.days,
                        [{"channel_id": c, "last_spend_day": last.isoformat(), "days": e.days}],
                    )
                )
        self._daily_spend = sum(daily.values(), np.zeros(n_days))
        for c in sorted(daily):
            _, until = active.get(c, (None, None))
            upto = n_days if until is None else max(0, min(n_days, (until - start).days + 1))
            gaps = spend_gaps(daily[c][:upto])
            if not gaps:
                continue
            ex = [
                {
                    "channel_id": c,
                    "first_day": (start + timedelta(days=a)).isoformat(),
                    "last_day": (start + timedelta(days=a + n - 1)).isoformat(),
                    "days": n,
                }
                for a, n in gaps
            ]
            spans = ", ".join(f"{e['first_day']} to {e['last_day']}" for e in ex[:3])
            self.findings.append(
                Finding(
                    "W_DATA_CHANNEL_GAP",
                    "media_daily",
                    f"{c} spends on almost every day but has no spend on {spans} "
                    f"({sum(n for _, n in gaps)} days), then spends again.",
                    f"Ask whoever runs {c}. If it was paused, that's fine: those days are zero "
                    "spend and they help measure it; note the pause in "
                    "context/data-sources.md. If it was running, the export dropped those days "
                    "and the model will read them as zero spend: re-pull them.",
                    len(gaps),
                    ex[:3],
                )
            )
        self._late_and_scale(daily, active, start, n_days)
        days = {
            r[0]
            for r in self.con.execute(
                "SELECT DISTINCT date FROM media_daily WHERE date BETWEEN ? AND ?", rng
            ).fetchall()
        }
        empty = [
            start + timedelta(days=i)
            for i in range(n_days)
            if start + timedelta(days=i) not in days
        ]
        if empty and days:
            self.findings.append(
                Finding(
                    "W_DATA_MEDIA_DAY_EMPTY",
                    "media_daily",
                    f"{len(empty)} day(s) with no media rows at all (first {empty[0]}).",
                    "Absent media rows mean zero spend. A day with none on any channel is more "
                    "often a failed export partition.",
                    len(empty),
                    [{"date": d.isoformat()} for d in empty[:3]],
                )
            )
        if "impressions" in self.src.columns["media_daily"]:
            self.flag(
                "W_DATA_SPEND_WITHOUT_EXPOSURE",
                "media_daily",
                "spend > 0 AND impressions = 0",
                "Spend with zero impressions",
                "Often a mis-joined delivery report; check the source, or leave impressions "
                "empty if unknown.",
            )
            partial = self.rows(
                "SELECT channel_id, count(*) FILTER (WHERE impressions IS NULL) AS without, "
                "count(*) FILTER (WHERE impressions IS NOT NULL) AS with FROM media_daily "
                "WHERE spend > 0 GROUP BY channel_id "
                "HAVING count(*) FILTER (WHERE impressions IS NULL) > 0 "
                "AND count(*) FILTER (WHERE impressions IS NOT NULL) > 0",
                limit=None,
            )
            if partial:
                self.findings.append(
                    Finding(
                        "W_DATA_EXPOSURE_PARTIAL",
                        "media_daily",
                        f"Channels with impressions on some rows only: {[p['channel_id'] for p in partial]}.",
                        "Send impressions on every row of a channel or none; models that use "
                        "exposure need it throughout.",
                        len(partial),
                        partial[:3],
                    )
                )
            if "clicks" in self.src.columns["media_daily"]:
                self.flag(
                    "W_DATA_CLICKS_EXCEED_IMPRESSIONS",
                    "media_daily",
                    "clicks > impressions",
                    "More clicks than impressions",
                    "Usually two reports joined at different grains.",
                )

    def _late_and_scale(
        self,
        daily: dict[str, np.ndarray],
        active: dict[str, tuple[date | None, date | None]],
        start: date,
        n_days: int,
    ) -> None:
        """D652: a channel whose spend starts weeks into the range, and spend 20x off a
        channel's usual level (`caliper.data.rules.late_start`, `spend_scale_jumps`)."""
        for c in sorted(daily):
            since, until = active.get(c, (None, None))
            if since is not None:
                continue  # its quiet days before active_from are declared
            first = late_start(daily[c])
            if first is None:
                continue
            d = start + timedelta(days=first)
            self.findings.append(
                Finding(
                    "W_DATA_CHANNEL_STARTS_LATE",
                    "media_daily",
                    f"{c}'s first spend is on {d}, {first} days after complete.start "
                    f"({start}); every day before it reads as zero spend.",
                    f"Ask whoever runs {c}. If it launched on {d}, that's fine: declare it "
                    f"with channels.active_from = {d} for {c} and this warning goes away "
                    f"(its effect is measured from then, on {n_days - first} days). If it ran "
                    "earlier, the export starts late for it: re-pull its earlier rows.",
                    first,
                    [{"channel_id": c, "first_spend_day": d.isoformat(), "days_in": first}],
                )
            )
        for c in sorted(daily):
            _, until = active.get(c, (None, None))
            upto = n_days if until is None else max(0, min(n_days, (until - start).days + 1))
            jumps = spend_scale_jumps(daily[c][:upto])
            if not jumps:
                continue
            ex = [
                {
                    "channel_id": c,
                    "kind": j.kind,
                    "first_day": (start + timedelta(days=j.first)).isoformat(),
                    "last_day": (start + timedelta(days=j.last)).isoformat(),
                    "days": j.days,
                    "times_usual": round(j.times_usual, 4),
                    "at_edge": j.at_edge,
                }
                for j in jumps
            ]

            def say(e: dict[str, Any]) -> str:
                k = e["times_usual"]
                size = f"{k:.0f}x" if k >= 1 else f"1/{1 / k:.0f}"
                # near the channel's first or last spend either side may be the slip (D652)
                edge = "; either side may be the slip" if e["at_edge"] else ""
                if e["kind"] == "step":
                    # a step can't say which side is the slip: the days after, or before
                    return (
                        f"from {e['first_day']} on, {size} of before (either side may be the slip)"
                    )
                return f"{e['first_day']} to {e['last_day']} ({e['days']} days, {size} usual{edge})"

            self.findings.append(
                Finding(
                    "W_DATA_SPEND_SCALE_JUMP",
                    "media_daily",
                    f"{c}'s spend jumps far from its usual level: "
                    + "; ".join(say(e) for e in ex[:3])
                    + (f"; and {len(ex) - 3} more" if len(ex) > 3 else "")
                    + ".",
                    "A jump near 100x (or 1/100) is nearly always units: cents written as "
                    "whole currency, or the reverse, on some days. Near 1,000x, thousands; "
                    "other factors, a second currency. Check those days against the platform "
                    "and fix the export; the model would read them as real spend. Near a "
                    "channel's first or last spend (at_edge) the flagged days may be the "
                    "right ones and the rest wrong. "
                    "If the "
                    "spend really changed that much (a launch at test budget, then scaled), "
                    "note it in context/data-sources.md.",
                    len(ex),
                    ex,
                )
            )

    def controls(self) -> None:
        if not self.has("controls_daily"):
            return
        start, end = self.rng
        n_days = (end - start).days + 1
        need = n_days * len(self._geo_ids())
        short = self.rows(
            "SELECT control_name, count(DISTINCT (date, geo_id)) AS cells FROM controls_daily "
            f"WHERE date BETWEEN ? AND ? AND geo_id NOT IN {RESERVED_GEOS} AND value IS NOT NULL "
            "GROUP BY control_name HAVING count(DISTINCT (date, geo_id)) < ?",
            [start, end, need],
            limit=None,
        )
        if short:
            self.findings.append(
                Finding(
                    "E_DATA_CONTROL_INCOMPLETE",
                    "controls_daily",
                    f"Controls without a value for every geo-day in the range ({need} needed): "
                    f"{[(s['control_name'], s['cells']) for s in short]}.",
                    "A control needs every geo and day; fill known values (a promo flag is 0 "
                    "when there's no promo), or leave the control out.",
                    len(short),
                    short[:3],
                )
            )

        rows = self.con.execute(
            "SELECT control_name, date, geo_id, value FROM controls_daily "
            f"WHERE date BETWEEN ? AND ? AND geo_id NOT IN {RESERVED_GEOS} AND value IS NOT NULL "
            "ORDER BY 1, 2, 3",
            [start, end],
        ).fetchall()
        by_name: dict[str, list[tuple[date, str, float]]] = {}
        for n, d, g, v in rows:
            by_name.setdefault(n, []).append((d, g, float(v)))
        for n in sorted(by_name):
            cells = by_name[n]
            vals = np.array([v for _, _, v in cells])
            out = control_outliers(vals)
            if not out.any():
                continue
            med = float(np.median(vals[np.isfinite(vals)]))
            ex = [
                {"control_name": n, "date": d.isoformat(), "geo_id": g, "value": v}
                for (d, g, v), o in zip(cells, out, strict=True)
                if o
            ]
            self.findings.append(
                Finding(
                    "W_DATA_CONTROL_OUTLIER",
                    "controls_daily",
                    f"{n}: {int(out.sum())} value(s) far from its usual level (median "
                    f"{med:.4g}), e.g. {ex[0]['value']:.4g} in {ex[0]['geo_id']} on "
                    f"{ex[0]['date']}.",
                    "Usually a unit mix-up (a percentage among fractions, cents among "
                    "dollars) or a typo. Fix them at the source; a model fitted with them "
                    "reads the control's effect from a handful of wrong days. If they're "
                    "real, leave them and note why in context/data-sources.md.",
                    int(out.sum()),
                    ex[:3],
                )
            )

    def level_shift(self) -> None:
        vals = getattr(self, "_kpi_vals", None)
        spend = getattr(self, "_daily_spend", None)
        if vals is None or spend is None or vals.shape[1] != len(spend):
            return
        start, _ = self.rng
        found = level_shifts(kpi_level(vals), spend)
        if not found:
            return
        kpi = self.m.kpi.name
        ex = [
            {
                "first_day": (start + timedelta(days=s.day)).isoformat(),
                "kpi_change": round(s.kpi_ratio - 1, 3),
                "spend_change": round(s.spend_ratio - 1, 3) if np.isfinite(s.spend_ratio) else None,
            }
            for s in found
        ]
        e = ex[0]
        moved = (
            f"spend moved {e['spend_change']:+.0%}"
            if e["spend_change"] is not None
            else "there was no spend to compare"
        )
        self.findings.append(
            Finding(
                "W_DATA_KPI_LEVEL_SHIFT",
                "kpi_daily",
                f"{kpi} steps {e['kpi_change']:+.0%} from {e['first_day']} and stays there, "
                f"across geos, while {moved}"
                + (f" ({len(found)} such steps)." if len(found) > 1 else "."),
                "Ask what changed that day. A tracking or definition change (a tag, an "
                "attribution setting, what counts as an order): restate one side so the "
                "series is on one basis, or start complete.start after it. A real change in "
                "the business (a price change, a new market): add a control that is 0 "
                "before and 1 from that day. Left alone, the model reads it as demand "
                "changing and can credit or blame the media running then.",
                len(found),
                ex[:3],
            )
        )

    def regional_trend(self) -> None:
        vals = getattr(self, "_kpi_vals", None)
        if vals is None or vals.shape[0] < 3:
            return
        start, end = self.rng
        geos = self._geo_ids()
        if len(geos) != vals.shape[0]:
            return
        gi = {g: i for i, g in enumerate(geos)}
        spend = np.zeros(vals.shape)
        for d, g, v in self.con.execute(
            "SELECT date, geo_id, sum(spend) FROM media_daily WHERE date BETWEEN ? AND ? "
            f"AND geo_id NOT IN {RESERVED_GEOS} AND spend IS NOT NULL GROUP BY 1, 2",
            [start, end],
        ).fetchall():
            if g in gi and d is not None and v is not None:
                spend[gi[g], (d - start).days] += float(v)
        found = regional_trends(vals, spend)
        if not found:
            return
        kpi = self.m.kpi.name
        ex = [
            {
                "geo_id": geos[r.geo],
                "kpi_share_change_per_year": round(float(np.expm1(r.per_year)), 3),
                "spend_share_change_per_year": (
                    round(float(np.expm1(r.spend_per_year)), 3)
                    if np.isfinite(r.spend_per_year)
                    else None
                ),
                "kpi_share": round(r.kpi_share, 3),
            }
            for r in found
        ]
        held = sum(r.kpi_share for r in found)
        said = ", ".join(
            f"{e['geo_id']} {e['kpi_share_change_per_year']:+.0%} a year" for e in ex[:3]
        )
        self.findings.append(
            Finding(
                "W_DATA_REGIONAL_TREND",
                "kpi_daily",
                f"{len(found)} geo(s), {held:.0%} of {kpi}, grow or shrink steadily against "
                f"the others ({said}"
                + (f"; and {len(ex) - 3} more" if len(ex) > 3 else "")
                + "), and their share of spend didn't move with them.",
                "The model gives every geo one shared trend, so media running where "
                f"{kpi} grows can take credit for the growth (on simulated brands built "
                "this way, media credit came out about 1.8x too high; the ranges stayed "
                "wide). Ask why those geos moved: a market ramping up, distribution won or "
                "lost, a competitor, a store count. If there's a cause you can measure by "
                "geo and day (stores, distribution, a 0/1 from the day a competitor "
                "arrived), add it as a control. Otherwise read the channel returns as "
                "likely too high, and note it in context/data-sources.md.",
                len(found),
                ex[:3],
            )
        )

    def experiments(self) -> None:
        if not self.has("experiments"):
            return
        self.flag(
            "E_DATA_EXPERIMENT_DATES",
            "experiments",
            "end_date < start_date",
            "Experiments that end before they start",
            "Check the dates.",
        )
        self.flag(
            "E_DATA_EXPERIMENT_INTERVAL",
            "experiments",
            "(ci_low IS NOT NULL AND ci_low > estimate) OR (ci_high IS NOT NULL AND ci_high < estimate)",
            "Estimates outside their own interval",
            "ci_low <= estimate <= ci_high, in the same unit.",
        )


def _zero_runs(vals: np.ndarray, min_days: int) -> list[tuple[int, int, int]]:
    """(geo, first day, length) of runs of observed zeros, in geos observed
    above zero on at least half the days, while at least half the other geos
    report above zero. The rule the connectors used for KPI gaps (D82)."""
    G, T = vals.shape
    if min_days * 2 > T:
        return []
    pos = np.nan_to_num(vals, nan=0.0) > 0
    out = []
    for g in range(G):
        if pos[g].sum() < T / 2:
            continue
        others = np.delete(pos, g, axis=0)
        report = others.sum(axis=0) >= others.shape[0] / 2 if others.size else np.ones(T, bool)
        zero = (vals[g] == 0) & report
        t = 0
        while t < T:
            if not zero[t]:
                t += 1
                continue
            u = t
            while u < T and zero[u]:
                u += 1
            if u - t >= min_days:
                out.append((g, t, u - t))
            t = u
    return out


__all__ = ["CHECKS", "DataReport", "Finding", "validate", "NATIONAL_GEO"]

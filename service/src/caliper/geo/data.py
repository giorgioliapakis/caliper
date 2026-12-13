# Data-quality checks ported from meridian-geox 1.0.1
# (data_quality/data_quality.py), Copyright 2026 The Meridian GeoX Authors,
# Apache-2.0. Modified by Caliper: rewritten for Caliper's long frame and
# cell spend columns; outlier gaps computed by the Rust engine.
# Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
"""Geo panels and data-quality checks.

Input is a long table: one row per `date` and `geo`, a KPI column
(conversions or revenue) and one spend column per channel, named by the
channel id. Rows for the same date and geo are summed; a missing date-geo
pair counts as zero, as in meridian-geox.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from caliper.contracts.geo import GeoCell, GeoQualityIssue, GeoQualityReport

#: meridian-geox 1.0.1 data_quality thresholds.
MAX_GEOS = 500
MAX_ZERO_RESPONSE_PCT = 0.5
MAX_MISSING_DAYS_PCT = 0.3
OUTLIER_IQR_MULTIPLIER = 3.0


def _engine():
    import _caliper_engine  # built with `make engine`

    return _caliper_engine


def _to_float(col: pd.Series) -> np.ndarray:
    """Numbers as float64; anything unreadable becomes NaN. Text is parsed with
    Python's float, which rounds correctly (pandas' fast parser can be an ulp
    off, which would change the design)."""
    if pd.api.types.is_numeric_dtype(col):
        return col.to_numpy(dtype=float, na_value=np.nan)

    def one(v) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan

    return np.array([one(v) for v in col], dtype=float)


def normalise_frame(frame: pd.DataFrame, kpi: str) -> pd.DataFrame:
    """Copy with `date` as naive midnight datetime64 and `geo` as str.

    Checks the columns, that the KPI is a finite number everywhere, that the
    data is daily (meridian-geox refuses weekly data), and that the total
    KPI is positive.
    """
    missing = {"date", "geo", kpi} - set(frame.columns)
    if missing:
        raise ValueError(f"geo data is missing columns {sorted(missing)}")
    df = frame.copy()
    try:
        dates = pd.to_datetime(df["date"])
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "geo dates could not be read as dates (dates with different UTC offsets, such as "
            "either side of a daylight-saving change, can't be mixed; give plain dates like "
            f"2024-02-01): {exc}"
        ) from exc
    if getattr(dates.dt, "tz", None) is not None:
        # Keep the local calendar day: converting to UTC first would move a
        # local midnight east of UTC back to the previous day.
        dates = dates.dt.tz_localize(None)
    df["date"] = dates.dt.normalize()
    df["geo"] = df["geo"].astype(str)
    values = _to_float(df[kpi])
    df[kpi] = values
    if (bad := ~np.isfinite(values)).any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"{kpi} has {int(bad.sum())} missing or infinite values (first: geo "
            f"{df['geo'].iloc[i]} on {df['date'].iloc[i].date()}); fill them (0 if nothing "
            "happened) or drop those rows"
        )
    if values.sum() <= 0:
        raise ValueError(f"total {kpi} must be greater than 0")
    unique = pd.Series(df["date"].unique()).sort_values()
    if len(unique) > 1 and (unique.diff().dt.days.dropna() >= 7).all():
        raise ValueError(
            "geo data must be daily (one row per geo and day); weekly data isn't supported"
        )
    return df


def cell_spend_column(cell: GeoCell) -> str | None:
    return f"__spend__{'+'.join(cell.channel_ids)}" if cell.channel_ids else None


def add_cell_spend(df: pd.DataFrame, cells: list[GeoCell]) -> pd.DataFrame:
    """Add one summed spend column per cell (its channels' spend)."""
    out = df.copy()
    for cell in cells:
        col = cell_spend_column(cell)
        if col is None:
            continue
        missing = [c for c in cell.channel_ids if c not in out.columns]
        if missing:
            raise ValueError(f"geo data has no spend column for channels {missing}")
        for ch in cell.channel_ids:
            spend = _to_float(out[ch])
            if not np.isfinite(spend).all():
                raise ValueError(
                    f"spend for {ch} has missing or infinite values; use 0 for days with no spend"
                )
            if (spend < 0).any():
                raise ValueError(f"spend for {ch} is negative on some rows; spend must be >= 0")
            out[ch] = spend
        out[col] = out[cell.channel_ids].sum(axis=1)
    return out


@dataclass
class GeoPanel:
    """Dense date x geo arrays, geos in string order (meridian-geox's)."""

    dates: list[date]
    geos: list[str]
    kpi: np.ndarray  # (T, G)
    spend: dict[str, np.ndarray] = field(default_factory=dict)  # column -> (T, G)

    @classmethod
    def from_frame(
        cls, df: pd.DataFrame, kpi: str, spend_columns: list[str], geos: list[str] | None = None
    ) -> GeoPanel:
        def pivot(col: str) -> pd.DataFrame:
            p = df.pivot_table(index="date", columns="geo", values=col, aggfunc="sum").fillna(0.0)
            cols = sorted(p.columns) if geos is None else geos
            return p.reindex(columns=cols, fill_value=0.0).sort_index()

        k = pivot(kpi)
        spend = {
            c: pivot(c).reindex(index=k.index, fill_value=0.0).to_numpy(float)
            for c in spend_columns
        }
        return cls(
            dates=[d.date() for d in k.index],
            geos=[str(g) for g in k.columns],
            kpi=np.ascontiguousarray(k.to_numpy(float)),
            spend={c: np.ascontiguousarray(v) for c, v in spend.items()},
        )

    def rows(self, keep: np.ndarray) -> GeoPanel:
        return GeoPanel(
            dates=[d for d, k in zip(self.dates, keep, strict=True) if k],
            geos=self.geos,
            kpi=np.ascontiguousarray(self.kpi[keep]),
            spend={c: np.ascontiguousarray(v[keep]) for c, v in self.spend.items()},
        )

    def content_hash(self) -> str:
        h = hashlib.sha256()
        h.update(
            repr(([d.isoformat() for d in self.dates], self.geos, sorted(self.spend))).encode()
        )
        for a in [self.kpi, *(self.spend[c] for c in sorted(self.spend))]:
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def check_quality(
    df: pd.DataFrame,
    kpi: str,
    cells: list[GeoCell],
    *,
    is_design: bool,
    pretest_end: date | None = None,
    exclude_outlier_dates: bool = True,
    exclude_geos_no_response: bool = True,
) -> GeoQualityReport:
    """meridian-geox's data checks (`data_quality._check_data_quality`).

    `df` already has the requested exclusions applied and the cell spend
    columns added. Outlier dates are pre-test dates whose total KPI is far
    off a straight-line trend fitted without them (leave-one-out gaps above
    Q3 + 3 x IQR). Outlier geos (design only) have spend but no response.
    """
    issues: list[GeoQualityIssue] = []
    n_geos = df["geo"].nunique()
    if n_geos > MAX_GEOS:
        issues.append(
            GeoQualityIssue(
                metric="Too Many Geos",
                value=n_geos,
                threshold=MAX_GEOS,
                message=f"More than {MAX_GEOS} geos. Very fine geos add noise and spill-over "
                "between treatment and control; coarser geos usually give a better test.",
            )
        )
    pre = df if is_design or pretest_end is None else df[df["date"] <= pd.Timestamp(pretest_end)]
    outlier_dates: list[date] = []
    outlier_geos: list[str] = []
    if not pre.empty:
        expected = (pre["date"].max() - pre["date"].min()).days + 1
        by_date = pre.groupby("date")[kpi].sum().sort_index()
        missing = round(1.0 - int(by_date.gt(0).sum()) / expected, 10) if expected > 0 else 0.0
        if missing > MAX_MISSING_DAYS_PCT:
            issues.append(
                GeoQualityIssue(
                    metric="Percentage of missing conversion days",
                    value=missing,
                    threshold=MAX_MISSING_DAYS_PCT,
                    message="More than 30% of pre-test days have no response at all.",
                )
            )
        for i, cell in enumerate(cells):
            col = cell_spend_column(cell)
            if col is None or cell.experiment_type.value == "holdback":
                continue
            s = pre.groupby("date")[col].sum()
            miss = round(1.0 - (int(s.gt(0).sum()) / expected if expected > 0 else 0.0), 10)
            if miss > MAX_MISSING_DAYS_PCT:
                issues.append(
                    GeoQualityIssue(
                        metric=f"Percentage of missing spend days (cell_{i + 1})",
                        value=miss,
                        threshold=MAX_MISSING_DAYS_PCT,
                        message=f"More than 30% of pre-test days have no spend for cell_{i + 1}.",
                    )
                )
    dups = int(df.duplicated(subset=["date", "geo"]).sum())
    if dups > 0:
        issues.append(
            GeoQualityIssue(
                metric="Duplicate Entries",
                value=dups,
                threshold=0,
                message="Some geos have more than one row for a date; they are summed.",
            )
        )
    spend_cols = [c for c in (cell_spend_column(c) for c in cells) if c is not None]
    if is_design and spend_cols:
        g = df.groupby("geo")[[*spend_cols, kpi]].sum()
        bad = g[(g[spend_cols].sum(axis=1) > 0) & (g[kpi] <= 0)].index.astype(str).tolist()
        if bad:
            outlier_geos = sorted(bad)
            issues.append(
                GeoQualityIssue(
                    metric="Spend > 0 and no conversions",
                    value=len(bad),
                    message="Some geos have spend but no response"
                    + (
                        "; they are left out of the design and readout."
                        if exclude_geos_no_response
                        else "."
                    ),
                )
            )
    if not pre.empty:
        by_date = pre.groupby("date")[kpi].sum().sort_index()
        if len(by_date) > 3:
            t = (by_date.index - by_date.index[0]).days.to_numpy(float)
            gaps, cutoff = _engine().geo_outlier_gaps(
                by_date.to_numpy(float), t, OUTLIER_IQR_MULTIPLIER
            )
            found = [
                d.date()
                for d, gp in zip(by_date.index, gaps, strict=True)
                if gp > cutoff and gp > 1e-5
            ]
            if found:
                outlier_dates = sorted(found)
                issues.append(
                    GeoQualityIssue(
                        metric="Outlier pretest dates",
                        value=len(found),
                        message="Some pre-test days are far off the trend"
                        + ("; they are left out." if exclude_outlier_dates else "."),
                    )
                )
        pv = pre.pivot_table(index="date", columns="geo", values=kpi, aggfunc="sum").fillna(0)
        zero = float((pv == 0).to_numpy().mean())
        if zero > MAX_ZERO_RESPONSE_PCT:
            issues.append(
                GeoQualityIssue(
                    metric="Percentage of zero response",
                    value=zero,
                    threshold=MAX_ZERO_RESPONSE_PCT,
                    message="More than half of pre-test geo-days have zero response.",
                )
            )
    return GeoQualityReport(issues=issues, outlier_geos=outlier_geos, outlier_dates=outlier_dates)

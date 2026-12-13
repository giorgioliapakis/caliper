"""A small valid contract dataset to start from, and a writer. Tests mutate
one thing and check the validator says exactly what's wrong."""

from __future__ import annotations

import copy
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
import yaml

START = date(2025, 1, 1)
DAYS = 42
GEOS = [
    ("US-CA", "California", 4_000_000),
    ("US-TX", "Texas", 3_000_000),
    ("US-NY", "New York", 2_000_000),
]


def day(i: int) -> date:
    return START + timedelta(days=i)


def base(days: int = DAYS) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """(manifest, tables): 3 geos, Meta by geo and national TV, 42 days (or `days`), revenue."""
    manifest = {
        "contract_version": "1",
        "brand": "Test brand",
        "reporting_currency": "USD",
        "timezone": "America/New_York",
        "kpi": {"name": "revenue", "is_revenue": True},
        "geo_unit": "region",
        "complete": {"start": START.isoformat(), "end": day(days - 1).isoformat()},
    }
    media, kpi = [], []
    for i in range(days):
        for g, (gid, _, pop) in enumerate(GEOS):
            spend = round(100.0 + 10 * g + (i % 7) * 3.0, 2)
            media.append(
                {
                    "date": day(i),
                    "geo_id": gid,
                    "channel_id": "meta",
                    "spend": spend,
                    "impressions": spend * 100,
                    "clicks": spend,
                }
            )
            kpi.append(
                {
                    "date": day(i),
                    "geo_id": gid,
                    "kpi_name": "revenue",
                    "value": round(pop / 1000 + 2 * spend + (i % 5) * 7.0, 2),
                    "observed": True,
                }
            )
        media.append(
            {
                "date": day(i),
                "geo_id": "NATIONAL",
                "channel_id": "tv",
                "spend": 900.0,
                "impressions": 50000.0,
                "clicks": None,
            }
        )
    tables = {
        "media_daily": media,
        "kpi_daily": kpi,
        "geos": [{"geo_id": g, "name": n, "population": p} for g, n, p in GEOS],
        "channels": [
            {"channel_id": "meta", "platform": "meta", "has_geo": True},
            {"channel_id": "tv", "platform": None, "has_geo": False},
        ],
    }
    return manifest, tables


def write(
    root: Path,
    manifest: dict[str, Any] | None,
    tables: dict[str, list[dict[str, Any]]],
    fmt: str = "csv",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if manifest is not None:
        (root / "dataset.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    for name, rows in tables.items():
        rows = copy.deepcopy(rows)
        if fmt == "csv":
            cols = list(dict.fromkeys(k for r in rows for k in r))
            lines = [",".join(cols)]
            for r in rows:
                lines.append(",".join(_csv(r.get(c)) for c in cols))
            (root / f"{name}.csv").write_text("\n".join(lines) + "\n")
        else:
            t = pa.Table.from_pylist(rows)
            pq.write_table(t, root / f"{name}.parquet")
    return root


def _csv(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, date):
        return v.isoformat()
    v = str(v)
    return '"' + v.replace('"', '""') + '"' if any(ch in v for ch in ',"\n') else v


__all__ = ["DAYS", "GEOS", "START", "base", "day", "pcsv", "write"]

"""Warehouse tables in Fivetran and Airbyte layouts.

Many brands already sync ads data with Fivetran or Airbyte; Caliper reads those
tables instead of pulling the APIs (6.1). This writes the simulators' delivery
in each tool's naming conventions so the staging models can be tested:

Fivetran (schemas `facebook_ads`, `google_ads`):
- `facebook_ads.account_history`, `campaign_history`, `basic_ad`,
  `demographics_region` (prebuilt report: account x date x region)
- `google_ads.account_history`, `campaign_history`, `campaign_stats`,
  `user_location_report` (custom report named after its GAQL resource)
- every table has `_fivetran_synced`; history tables are keyed by
  (`id`, `updated_time`/`updated_at`)

Airbyte (schemas `airbyte_facebook_marketing`, `airbyte_google_ads`):
- `ads_insights`, `ads_insights_region`, `campaigns`, `ad_account`
- `campaign`, `user_location_view`, `customer` with GAQL-style dotted column
  names (`segments.date`, `metrics.cost_micros`)
- every table has `_airbyte_raw_id`, `_airbyte_extracted_at`, `_airbyte_meta`,
  `_airbyte_generation_id`

Written to a DuckDB file or a directory of Parquet files (`schema/table.parquet`).
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from caliper_sim.env import SimEnv

Layout = Literal["fivetran", "airbyte"]


def _rows_meta(env: SimEnv) -> list[dict[str, Any]]:
    core = env.meta
    d = core.delivery()
    s0 = env.config.start_date
    geo_ids = env.cube().geo_ids
    out = []
    for i in range(len(d)):
        c = core.campaigns[int(d.campaign[i])]
        g = int(d.geo[i])
        out.append(
            {
                "date": s0 + timedelta(days=int(d.day[i])),
                "campaign": c,
                "region": env.crosswalk.by_geo[geo_ids[g]].name if g >= 0 else "Unknown",
                "spend": int(d.spend_cents[i]) / 100,
                "impressions": int(d.impressions[i]),
                "clicks": int(d.clicks[i]),
            }
        )
    return out


def _rows_google(env: SimEnv) -> list[dict[str, Any]]:
    core = env.google
    d = core.delivery()
    s0 = env.config.start_date
    geo_ids = env.cube().geo_ids
    out = []
    for i in range(len(d)):
        g = int(d.geo[i])
        out.append(
            {
                "date": s0 + timedelta(days=int(d.day[i])),
                "campaign": core.campaigns[int(d.campaign[i])],
                "region": env.crosswalk.by_geo[geo_ids[g]].google_resource if g >= 0 else None,
                "cost_micros": int(d.spend_cents[i]) * 10_000,
                "impressions": int(d.impressions[i]),
                "clicks": int(d.clicks[i]),
            }
        )
    return out


def fivetran_tables(env: SimEnv, synced: datetime) -> dict[str, dict[str, pa.Table]]:
    m, g = env.meta, env.google
    meta_rows = _rows_meta(env)
    fb: dict[str, list[dict[str, Any]]] = {
        "account_history": [
            {
                "id": int(m.account.id),
                "updated_time": synced,
                "name": m.account.name,
                "currency": m.account.currency,
                "timezone_name": m.account.timezone,
                "account_status": 1,
                "_fivetran_synced": synced,
            }
        ],
        "campaign_history": [
            {
                "id": int(c.id),
                "updated_time": synced,
                "account_id": int(m.account.id),
                "name": c.name,
                "objective": "OUTCOME_SALES",
                "status": "ACTIVE",
                "smart_promotion_type": "AUTOMATED_SHOPPING_ADS"
                if c.automated
                else "GUIDED_CREATION",
                "created_time": datetime.combine(c.created_on, datetime.min.time(), UTC),
                "_fivetran_synced": synced,
            }
            for c in m.campaigns
        ],
    }
    by_ad: dict[tuple, dict[str, Any]] = {}
    by_region: dict[tuple, dict[str, Any]] = {}
    for r in meta_rows:
        c = r["campaign"]
        k = (int(m.ad_id(c)), r["date"])
        a = by_ad.setdefault(
            k,
            {
                "ad_id": k[0],
                "date": r["date"],
                "account_id": int(m.account.id),
                "impressions": 0,
                "inline_link_clicks": 0,
                "spend": 0.0,
                "_fivetran_synced": synced,
            },
        )
        a["impressions"] += r["impressions"]
        a["inline_link_clicks"] += r["clicks"]
        a["spend"] = round(a["spend"] + r["spend"], 2)
        k2 = (r["date"], r["region"])
        b = by_region.setdefault(
            k2,
            {
                "account_id": int(m.account.id),
                "date": r["date"],
                "region": r["region"],
                "impressions": 0,
                "spend": 0.0,
                "_fivetran_synced": synced,
            },
        )
        b["impressions"] += r["impressions"]
        b["spend"] = round(b["spend"] + r["spend"], 2)
    fb["basic_ad"] = list(by_ad.values())
    fb["demographics_region"] = list(by_region.values())

    grows = _rows_google(env)
    ga: dict[str, list[dict[str, Any]]] = {
        "account_history": [
            {
                "id": int(g.cid),
                "updated_at": synced,
                "descriptive_name": g.account.name,
                "currency_code": g.account.currency,
                "time_zone": g.account.timezone,
                "_fivetran_synced": synced,
            }
        ],
        "campaign_history": [
            {
                "id": int(c.id),
                "updated_at": synced,
                "customer_id": int(g.cid),
                "name": c.name,
                "status": "ENABLED",
                "advertising_channel_type": g.channel_type(c),
                "_fivetran_synced": synced,
            }
            for c in g.campaigns
        ],
        "user_location_report": [
            {
                "customer_id": int(g.cid),
                "date": r["date"],
                "campaign_id": int(r["campaign"].id),
                "geo_target_region": r["region"],
                "cost_micros": r["cost_micros"],
                "impressions": r["impressions"],
                "clicks": r["clicks"],
                "_fivetran_synced": synced,
            }
            for r in grows
        ],
    }
    stats: dict[tuple, dict[str, Any]] = {}
    for r in grows:
        k = (int(r["campaign"].id), r["date"])
        s = stats.setdefault(
            k,
            {
                "customer_id": int(g.cid),
                "date": r["date"],
                "id": k[0],
                "ad_network_type": "SEARCH",
                "device": "DESKTOP",
                "cost_micros": 0,
                "impressions": 0,
                "clicks": 0,
                "_fivetran_synced": synced,
            },
        )
        for f in ("cost_micros", "impressions", "clicks"):
            s[f] += r[f]
    ga["campaign_stats"] = list(stats.values())
    return {
        "facebook_ads": {k: pa.Table.from_pylist(v) for k, v in fb.items()},
        "google_ads": {k: pa.Table.from_pylist(v) for k, v in ga.items()},
    }


def airbyte_tables(env: SimEnv, synced: datetime) -> dict[str, dict[str, pa.Table]]:
    m, g = env.meta, env.google

    def meta_cols(i: int) -> dict[str, Any]:
        return {
            "_airbyte_raw_id": str(uuid.UUID(int=i + 1)),
            "_airbyte_extracted_at": synced,
            "_airbyte_meta": json.dumps({"changes": [], "sync_id": 1}),
            "_airbyte_generation_id": 0,
        }

    meta_rows = _rows_meta(env)
    fb: dict[str, list[dict[str, Any]]] = {
        "ad_account": [
            {
                "account_id": m.account.id,
                "id": f"act_{m.account.id}",
                "name": m.account.name,
                "currency": m.account.currency,
                "timezone_name": m.account.timezone,
                **meta_cols(0),
            }
        ],
        "campaigns": [
            {
                "id": c.id,
                "account_id": m.account.id,
                "name": c.name,
                "objective": "OUTCOME_SALES",
                "smart_promotion_type": "AUTOMATED_SHOPPING_ADS"
                if c.automated
                else "GUIDED_CREATION",
                "created_time": datetime.combine(c.created_on, datetime.min.time(), UTC),
                **meta_cols(i),
            }
            for i, c in enumerate(m.campaigns)
        ],
        "ads_insights_region": [
            {
                "account_id": m.account.id,
                "campaign_id": r["campaign"].id,
                "date_start": r["date"],
                "date_stop": r["date"],
                "region": r["region"],
                "spend": r["spend"],
                "impressions": r["impressions"],
                "clicks": r["clicks"],
                "account_currency": m.account.currency,
                **meta_cols(i),
            }
            for i, r in enumerate(meta_rows)
        ],
    }
    agg: dict[tuple, dict[str, Any]] = {}
    for r in meta_rows:
        k = (r["campaign"].id, r["date"])
        a = agg.setdefault(
            k,
            {
                "account_id": m.account.id,
                "campaign_id": k[0],
                "date_start": r["date"],
                "date_stop": r["date"],
                "spend": 0.0,
                "impressions": 0,
                "clicks": 0,
                "account_currency": m.account.currency,
            },
        )
        a["spend"] = round(a["spend"] + r["spend"], 2)
        a["impressions"] += r["impressions"]
        a["clicks"] += r["clicks"]
    fb["ads_insights"] = [v | meta_cols(i) for i, v in enumerate(agg.values())]

    grows = _rows_google(env)
    ga = {
        "customer": [
            {
                "customer.id": int(g.cid),
                "customer.descriptive_name": g.account.name,
                "customer.currency_code": g.account.currency,
                "customer.time_zone": g.account.timezone,
                **meta_cols(0),
            }
        ],
        "campaign": [
            {
                "campaign.id": int(c.id),
                "campaign.name": c.name,
                "campaign.status": "ENABLED",
                "campaign.advertising_channel_type": g.channel_type(c),
                **meta_cols(i),
            }
            for i, c in enumerate(g.campaigns)
        ],
        "user_location_view": [
            {
                "customer.id": int(g.cid),
                "campaign.id": int(r["campaign"].id),
                "segments.date": r["date"],
                "segments.geo_target_region": r["region"],
                "metrics.cost_micros": r["cost_micros"],
                "metrics.impressions": r["impressions"],
                "metrics.clicks": r["clicks"],
                **meta_cols(i),
            }
            for i, r in enumerate(grows)
        ],
    }
    return {
        "airbyte_facebook_marketing": {k: pa.Table.from_pylist(v) for k, v in fb.items()},
        "airbyte_google_ads": {k: pa.Table.from_pylist(v) for k, v in ga.items()},
    }


def write_warehouse(
    env: SimEnv,
    path: Path,
    layout: Layout = "fivetran",
    fmt: Literal["duckdb", "parquet"] = "duckdb",
    synced: datetime | None = None,
) -> dict[str, list[str]]:
    """Write every table; returns {schema: [tables]}."""
    synced = synced or datetime.combine(env.clock.today, datetime.min.time(), UTC)
    tables = (fivetran_tables if layout == "fivetran" else airbyte_tables)(env, synced)
    if fmt == "parquet":
        for schema, ts in tables.items():
            (path / schema).mkdir(parents=True, exist_ok=True)
            for name, t in ts.items():
                pq.write_table(t, path / schema / f"{name}.parquet")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(path))
        try:
            for schema, ts in tables.items():
                con.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                for name, t in ts.items():
                    con.register("_t", t)
                    con.execute(f'CREATE OR REPLACE TABLE "{schema}"."{name}" AS SELECT * FROM _t')
                    con.unregister("_t")
        finally:
            con.close()
    return {s: sorted(ts) for s, ts in tables.items()}

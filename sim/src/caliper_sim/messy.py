"""A deliberately messy dataset, for the messy-data dry run (D650).

    caliper-sim export --world us_dtc --messy --out data/messy/us_dtc

The ordinary export's warts (one geo's short KPI gap, 4% of spend in UNKNOWN) are the
mild end of real data. `--messy` adds what a growth team's first export more often looks
like. Two messes are in the world itself, so the simulator's truth knows about them:

- **a channel turned off**: the first channel (meta in us_dtc) is paused in every geo
  for five weeks (an intervention with spend multiplier 0), so the KPI really loses its
  effect for those weeks;
- **a tracking break**: from 62% of the way through the history the reported KPI is
  25% lower than the truth (a `tracking_change`: a checkout tag that stopped firing on
  some orders). Truth is unchanged; what a team sees drops.

The rest are made on the way out, the way exports break:

- **a spend export gap**: the second channel's rows (google_search) are missing for 9
  days in the middle of the history while it really ran; missing media reads as zero
  spend (D111), so the data says it was off when it wasn't;
- **KPI gaps**: six geos send no KPI rows for 10 days (unobserved, as the contract
  says, D111);
- **control outliers**: `price_index` (about 1) is sent as a percentage (about 100) on
  eight scattered geo-days, as when two pricing feeds are stacked; `holiday` is left
  alone.

Every mess is listed in `dataset.yaml` notes and in the export's output (`messes`), with
its dates, so a check can ask whether the validator, the readiness gates and the report
noticed it. Pure function of the world and the dates: same inputs, same mess.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from caliper.contracts import Intervention, WorldConfig

PAUSE_START_FRAC, PAUSE_DAYS = 0.18, 35
TRACKING_FRAC, TRACKING_MAGNITUDE = 0.62, -0.25
SPEND_GAP_FRAC, SPEND_GAP_DAYS = 0.42, 9
KPI_GAP_FRAC, KPI_GAP_DAYS, KPI_GAP_GEOS = 0.33, 10, 6
CONTROL = "price_index"
CONTROL_SCALE = 100.0
CONTROL_OUTLIERS = 8


def messy_world(cfg: WorldConfig) -> tuple[WorldConfig, list[Intervention], dict[str, Any]]:
    """The world with a tracking break, and the intervention that pauses the first
    channel; returns (config, interventions, notes in day offsets)."""
    n = cfg.n_days
    paused = cfg.channels[0].channel_id
    pause_start = int(n * PAUSE_START_FRAC)
    track_day = int(n * TRACKING_FRAC)
    breaks = [
        *[b.model_dump() for b in cfg.breaks],
        {"kind": "tracking_change", "day": track_day, "magnitude": TRACKING_MAGNITUDE},
    ]
    new = WorldConfig.model_validate({**cfg.model_dump(), "breaks": breaks})
    pause = Intervention(
        channel_id=paused,
        geo_ids=[g.geo_id for g in cfg.geos],
        start_day=pause_start,
        end_day=pause_start + PAUSE_DAYS,
        spend_multiplier=0.0,
        label="messy:channel-off",
    )
    notes = {
        "channel_off": {"channel_id": paused, "day": pause_start, "days": PAUSE_DAYS},
        "tracking_break": {"day": track_day, "reported_change": TRACKING_MAGNITUDE},
    }
    return new, [pause], notes


def apply(
    tables: dict[str, list[dict[str, Any]]],
    *,
    start: date,
    n_days: int,
    channel_ids: list[str],
    geo_ids: list[str],
    kpi_name: str,
    world_notes: dict[str, Any],
) -> dict[str, Any]:
    """Break `tables` in place the way exports break; returns every mess with its dates."""
    day = lambda t: start + timedelta(days=int(t))  # noqa: E731
    notes: dict[str, Any] = {}
    for k, v in world_notes.items():
        v = dict(v)
        v["start"] = day(v.pop("day")).isoformat()
        notes[k] = v
    if "channel_off" in notes:
        off = notes["channel_off"]
        off["end"] = (
            date.fromisoformat(off["start"]) + timedelta(days=off["days"] - 1)
        ).isoformat()

    gap_ch = channel_ids[1 % len(channel_ids)]
    g0 = int(n_days * SPEND_GAP_FRAC)
    gap_days = {day(g0 + i) for i in range(SPEND_GAP_DAYS)}
    before = len(tables["media_daily"])
    tables["media_daily"] = [
        r
        for r in tables["media_daily"]
        if not (r["channel_id"] == gap_ch and r["date"] in gap_days)
    ]
    notes["spend_export_gap"] = {
        "channel_id": gap_ch,
        "start": day(g0).isoformat(),
        "days": SPEND_GAP_DAYS,
        "rows_dropped": before - len(tables["media_daily"]),
        "truth": "the channel ran; its rows are missing, so they read as zero spend",
    }

    k0 = int(n_days * KPI_GAP_FRAC)
    k_days = {day(k0 + i) for i in range(KPI_GAP_DAYS)}
    step = max(1, len(geo_ids) // KPI_GAP_GEOS)
    k_geos = set(geo_ids[2::step][:KPI_GAP_GEOS])
    tables["kpi_daily"] = [
        r
        for r in tables["kpi_daily"]
        if not (r["kpi_name"] == kpi_name and r["geo_id"] in k_geos and r["date"] in k_days)
    ]
    notes["kpi_gaps"] = {
        "geo_ids": sorted(k_geos),
        "start": day(k0).isoformat(),
        "days": KPI_GAP_DAYS,
    }

    ctl = [r for r in tables.get("controls_daily", []) if r["control_name"] == CONTROL]
    if ctl:
        ctl.sort(key=lambda r: (r["date"], r["geo_id"]))
        stride = len(ctl) // (CONTROL_OUTLIERS + 1)
        hit = []
        for i in range(1, CONTROL_OUTLIERS + 1):
            r = ctl[i * stride]
            r["value"] = r["value"] * CONTROL_SCALE
            hit.append({"date": r["date"].isoformat(), "geo_id": r["geo_id"]})
        notes["control_outliers"] = {
            "control_name": CONTROL,
            "scale": CONTROL_SCALE,
            "cells": hit,
        }
    return notes

"""Write a simulated world straight into Caliper's input data contract (D114).

    caliper-sim export --world us_dtc --out data/demo/us_dtc/

The result is what a company's agent would hand Caliper: `dataset.yaml` plus
`media_daily`, `kpi_daily`, `geos`, `channels` (and `controls_daily` when the
world has controls), as Parquet or CSV. Spend is rounded to cents and
delivery to whole numbers, as platforms report them; zero rows are dropped,
because a missing media row means zero spend.

Two warts the contract says are the company's job are put in on purpose
(`--clean` leaves them out), so the validator has something real to flag:
- **a KPI tracking gap**: one geo's KPI is missing for 4 days, then sent as
  explicit zeros marked `observed: false` for 3 more (W_DATA_KPI_UNOBSERVED);
- **unplaced spend**: 4% of the first geo-targeted channel's spend is in
  `UNKNOWN`, as when platform regions don't all match the crosswalk
  (W_DATA_UNKNOWN_GEO_SPEND).

Channels the world itself pauses before `complete.end` (in us_dtc, Pinterest
and TikTok) are declared under `channel_endings` with the warning they raise,
so an agent can tell a deliberate pause from missing rows.

`complete.end` follows the prepare-data skill's rule for real brands: it is
`SETTLE_DAYS` (3) days before the day the data is pulled, and the days after
it stay in the export as provisional rows that aren't loaded
(W_DATA_ROWS_OUTSIDE_COMPLETE). The pull is taken to be the day after the
world's last day, so the last `PROVISIONAL_DAYS` (2) days are provisional.
`caliper-sim export` simulates that many extra days, so the complete range is
exactly `--n-days` long.

`--end` moves the calendar so the last day is that date (e.g. yesterday, as
if pulled today), for a demo that doesn't look stale; by default the world
keeps its dates.

World version 2 (funnels, D182): every funnel stage is written to
`kpi_daily` under its own `kpi_name` (counts as whole numbers), and `--kpi`
picks the one the manifest models (default: the world's `kpi_name`). A count
KPI gets `is_revenue: false` and `revenue_per_kpi` from the funnel (rates
down to revenue times revenue per paying unit). Days a stage isn't measured
are unobserved, never zero (D111): a tracking gap (`kpi_gaps`) sends no row,
and days that haven't settled yet (a stage's `report_lag_days`, e.g. revenue
that bills late) are sent with `observed: false` and no value. The deliberate
KPI gap wart applies to the modelled KPI only.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import yaml

from caliper_sim.brands.presets import Brand
from caliper_sim.geo import split_geo_id
from caliper_sim.worlds import NATIONAL_GEO_ID, World

UNKNOWN = "UNKNOWN"
UNKNOWN_SHARE = 0.04
GAP_MISSING_DAYS, GAP_ZERO_DAYS = 4, 3
#: prepare-data section 4: complete.end is this many days before the pull date.
SETTLE_DAYS = 3
#: The world's last day is the day before the pull, so this many days come after complete.end.
PROVISIONAL_DAYS = SETTLE_DAYS - 1


def _stage_units(cfg: Any) -> dict[str, Any]:
    """Stage -> unit, plus `_settling`: date -> stages whose unsettled days are sent
    as unobserved rows (the rest of the unobserved rows are tracking gaps)."""
    stages = cfg.funnel.stages if cfg.funnel else []
    units: dict[str, Any] = {s.name: s.unit for s in stages} or {
        cfg.kpi_name: "currency" if cfg.kpi_is_revenue else "count"
    }
    settling: dict[date, set[str]] = {}
    for s in stages:
        for i in range(min(s.report_lag_days, cfg.n_days)):
            settling.setdefault(cfg.start_date + timedelta(days=cfg.n_days - 1 - i), set()).add(
                s.name
            )
    units["_settling"] = settling
    return units


def _kpi_value(v: float, unit: str) -> float:
    return float(np.rint(v)) if unit == "count" else round(float(v), 2)


def _kpi_definition(cfg: Any, name: str) -> dict[str, Any]:
    from caliper_sim.worlds.business import value_per_unit

    if cfg.funnel is None:
        out = {"name": name, "is_revenue": cfg.kpi_is_revenue}
    else:
        stage = next(s for s in cfg.funnel.stages if s.name == name)
        out = {"name": name, "is_revenue": stage.unit == "currency"}
        if stage.unit == "count" and (v := value_per_unit(cfg, name)) is not None:
            out["revenue_per_kpi"] = round(v, 4)
    out["description"] = "Simulated: the world's KPI as reported"
    return out


def _channel_endings(
    media_rows: list[dict[str, Any]], channel_ids: list[str], complete_end: date
) -> dict[str, dict[str, Any]]:
    """Channels the world pauses before `complete.end`: deliberate, not missing rows.

    The validator flags these (W_DATA_CHANNEL_WENT_DARK past 7 dark days,
    W_DATA_CHANNEL_ENDS_EARLY for an always-on channel within 7); declaring
    them here tells an agent the warning is expected."""
    last_spend: dict[str, date] = {}
    for r in media_rows:
        if r["spend"] > 0 and r["date"] <= complete_end:
            c = r["channel_id"]
            last_spend[c] = max(last_spend.get(c, r["date"]), r["date"])
    out: dict[str, dict[str, Any]] = {}
    for c in channel_ids:
        if c not in last_spend or last_spend[c] >= complete_end:
            continue
        dark = (complete_end - last_spend[c]).days
        out[c] = {
            "last_spend": last_spend[c].isoformat(),
            "dark_days": dark,
            "expected_warning": (
                "W_DATA_CHANNEL_WENT_DARK" if dark > 7 else "W_DATA_CHANNEL_ENDS_EARLY"
            ),
            "why": "paused in the simulated world on purpose; not missing rows",
        }
    return out


def export_world(
    brand: Brand,
    world: World,
    out: Path,
    *,
    fmt: str = "parquet",
    warts: bool = True,
    end: date | None = None,
    kpi: str | None = None,
    promo_control: bool = False,
    messy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the dataset; returns what was written and where the warts are.

    With `promo_control`, the brand's own promotion calendar goes into `controls_daily`
    as a `promo` flag (1 on the days a promotion runs in the region, else 0): the
    controls a brand is asked for include promotions (brief section 4), and an MMM that isn't
    told about them credits their lift to the media that follows demand (D382).

    With `messy` (the notes from `caliper_sim.messy.messy_world`, for a world simulated
    with its interventions), the tables are broken the way exports break before they're
    written (`caliper_sim.messy.apply`, D650) and every mess is listed under `messes`.

    The world's last `PROVISIONAL_DAYS` days are written but left out of
    `complete`, so the complete range is `n_days - PROVISIONAL_DAYS` long."""
    cfg = world.config
    out.mkdir(parents=True, exist_ok=True)
    shift = timedelta(days=0)
    last = cfg.start_date + timedelta(days=cfg.n_days - 1)
    if end is not None:
        shift = end - last
    start, last = cfg.start_date + shift, last + shift
    geo_ids = [g.geo_id for g in cfg.geos]

    media = world.media.to_pydict()
    rows: dict[tuple, list[float]] = {}
    for d, g, c, s, im, cl in zip(
        media["date"],
        media["geo_id"],
        media["channel_id"],
        media["spend"],
        media["impressions"],
        media["clicks"],
        strict=True,
    ):
        rows[(d + shift, g, c)] = [float(s), float(im), float(cl)]
    notes: dict[str, Any] = {}
    unplaced = next((ch.channel_id for ch in cfg.channels if ch.has_geo), None)
    if warts and unplaced is not None:
        moved: dict[date, list[float]] = {}
        for (d, g, c), v in rows.items():
            if c == unplaced and g != NATIONAL_GEO_ID:
                part = [x * UNKNOWN_SHARE for x in v]
                acc = moved.setdefault(d, [0.0, 0.0, 0.0])
                for i in range(3):
                    acc[i] += part[i]
                    v[i] -= part[i]
        for d, v in moved.items():
            rows[(d, UNKNOWN, unplaced)] = v
        notes["unknown_geo_spend"] = {"channel_id": unplaced, "share": UNKNOWN_SHARE}
    media_rows = []
    for (d, g, c), (s, im, cl) in sorted(rows.items()):
        s, im, cl = round(s, 2), float(np.rint(im)), float(np.rint(cl))
        if s <= 0 and im <= 0:
            continue  # platforms drop zero rows: absent media is zero spend
        media_rows.append(
            {
                "date": d,
                "geo_id": g,
                "channel_id": c,
                "spend": s,
                "impressions": im,
                "clicks": min(cl, im),
            }
        )

    kpi_name = kpi or cfg.kpi_name
    gap_geo = geo_ids[1] if len(geo_ids) > 1 else geo_ids[0]
    gap_start = start + timedelta(days=int(cfg.n_days * 0.6))
    missing = {gap_start + timedelta(days=i) for i in range(GAP_MISSING_DAYS)}
    zeroed = {gap_start + timedelta(days=GAP_MISSING_DAYS + i) for i in range(GAP_ZERO_DAYS)}
    kpi_rows = []
    if world.stages.num_rows:
        st = world.stages.to_pydict()
        units = _stage_units(cfg)
        if kpi_name not in units:
            raise ValueError(f"--kpi {kpi_name!r} is not a stage of this world: {sorted(units)}")
        for d, g, name, v, obs in zip(
            st["date"], st["geo_id"], st["stage"], st["value"], st["observed"], strict=True
        ):
            if not obs and name not in units["_settling"].get(d, ()):
                continue  # a tracking gap: nothing arrived
            d = d + shift
            row = {"date": d, "geo_id": g, "kpi_name": name}
            if not obs:
                row.update(value=None, observed=False)  # not settled yet: unobserved
            else:
                row.update(value=_kpi_value(v, units[name]), observed=True)
            if warts and name == kpi_name and g == gap_geo:
                if d in missing:
                    continue
                if d in zeroed:
                    row.update(value=0.0, observed=False)
            kpi_rows.append(row)
        kpi_rows.sort(key=lambda r: (r["kpi_name"], r["date"], r["geo_id"]))
    else:
        if kpi_name != cfg.kpi_name:
            raise ValueError(f"--kpi {kpi_name!r}: this world only has {cfg.kpi_name!r}")
        kpi_t = world.kpi.to_pydict()
        acc: dict[tuple[date, str], float] = {}
        for d, g, v in zip(kpi_t["date"], kpi_t["geo_id"], kpi_t["value"], strict=True):
            acc[(d + shift, g)] = acc.get((d + shift, g), 0.0) + float(v)
        for (d, g), v in sorted(acc.items()):
            row = {"date": d, "geo_id": g, "kpi_name": cfg.kpi_name, "value": round(v, 2)}
            if warts and g == gap_geo and d in missing:
                continue  # tracking broke: nothing arrived
            if warts and g == gap_geo and d in zeroed:
                row.update(value=0.0, observed=False)  # zeros arrived, known to be wrong
            else:
                row["observed"] = True
            kpi_rows.append(row)
    if warts:
        notes["kpi_gap"] = {
            "geo_id": gap_geo,
            "start": gap_start.isoformat(),
            "missing_days": GAP_MISSING_DAYS,
            "unobserved_zero_days": GAP_ZERO_DAYS,
        }

    complete_end = last - timedelta(days=PROVISIONAL_DAYS)
    endings = _channel_endings(media_rows, [c.channel_id for c in cfg.channels], complete_end)
    if endings:
        notes["channel_endings"] = endings

    geos = [
        {
            "geo_id": g.geo_id,
            "name": g.name,
            "population": int(g.population),
            "country": split_geo_id(g.geo_id)[0],
        }
        for g in cfg.geos
    ]
    channels = [
        {
            "channel_id": c.channel_id,
            "platform": None if c.platform == "offline" else c.platform,
            "has_geo": c.has_geo,
            "name": c.channel_id.replace("_", " ").title(),
        }
        for c in cfg.channels
    ]
    tables: dict[str, list[dict[str, Any]]] = {
        "media_daily": media_rows,
        "kpi_daily": kpi_rows,
        "geos": geos,
        "channels": channels,
    }
    if world.controls.num_rows:
        ctl = world.controls.to_pydict()
        tables["controls_daily"] = [
            {"date": d + shift, "geo_id": g, "control_name": n, "value": float(v)}
            for d, g, n, v in zip(
                ctl["date"], ctl["geo_id"], ctl["control_name"], ctl["value"], strict=True
            )
        ]
    if promo_control and cfg.promos:
        on = {g: set() for g in geo_ids}
        for p in cfg.promos:
            # None is every region; an empty list is none, as the simulator applies it
            for g in geo_ids if p.geo_ids is None else p.geo_ids:
                on[g].update(range(p.start_day, min(cfg.n_days, p.start_day + p.days)))
        tables.setdefault("controls_daily", []).extend(
            {
                "date": cfg.start_date + timedelta(days=t) + shift,
                "geo_id": g,
                "control_name": "promo",
                "value": 1.0 if t in on[g] else 0.0,
            }
            for g in geo_ids
            for t in range(cfg.n_days)
        )
    messes: dict[str, Any] = {}
    if messy is not None:
        from caliper_sim.messy import apply

        messes = apply(
            tables,
            start=start,
            n_days=cfg.n_days,
            channel_ids=[c.channel_id for c in cfg.channels],
            geo_ids=geo_ids,
            kpi_name=kpi_name,
            world_notes=messy,
        )
    schemas = {
        "media_daily": pa.schema(
            [
                ("date", pa.date32()),
                ("geo_id", pa.string()),
                ("channel_id", pa.string()),
                ("spend", pa.float64()),
                ("impressions", pa.float64()),
                ("clicks", pa.float64()),
            ]
        ),
        "kpi_daily": pa.schema(
            [
                ("date", pa.date32()),
                ("geo_id", pa.string()),
                ("kpi_name", pa.string()),
                ("value", pa.float64()),
                ("observed", pa.bool_()),
            ]
        ),
        "geos": pa.schema(
            [
                ("geo_id", pa.string()),
                ("name", pa.string()),
                ("population", pa.int64()),
                ("country", pa.string()),
            ]
        ),
        "channels": pa.schema(
            [
                ("channel_id", pa.string()),
                ("platform", pa.string()),
                ("has_geo", pa.bool_()),
                ("name", pa.string()),
            ]
        ),
        "controls_daily": pa.schema(
            [
                ("date", pa.date32()),
                ("geo_id", pa.string()),
                ("control_name", pa.string()),
                ("value", pa.float64()),
            ]
        ),
    }
    for name in ("media_daily", "kpi_daily", "geos", "channels", "controls_daily"):
        for suffix in (".parquet", ".csv"):
            (out / f"{name}{suffix}").unlink(missing_ok=True)
    for name, data in tables.items():
        t = pa.Table.from_pylist(data, schema=schemas[name])
        if fmt == "csv":
            import pyarrow.csv as pcsv

            pcsv.write_csv(t, out / f"{name}.csv")
        else:
            import pyarrow.parquet as pq

            pq.write_table(t, out / f"{name}.parquet")
    manifest = {
        "contract_version": "1",
        "brand": brand.name,
        "reporting_currency": cfg.currency,
        "timezone": brand.timezone,
        "kpi": _kpi_definition(cfg, kpi_name),
        "geo_unit": "country" if all(g.endswith("-ALL") for g in geo_ids) else "region",
        "complete": {
            "start": start.isoformat(),
            "end": complete_end.isoformat(),
        },
        "notes": f"Simulated by caliper-sim from world {cfg.world_id} (seed {cfg.seed})."
        + (
            " Warts on purpose: " + yaml.safe_dump(notes, default_flow_style=True).strip()
            if notes
            else ""
        )
        + (
            " Messes on purpose (D650): " + yaml.safe_dump(messes, default_flow_style=True).strip()
            if messes
            else ""
        ),
    }
    (out / "dataset.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    return {
        "out": str(out),
        "format": fmt,
        "rows": {k: len(v) for k, v in tables.items()},
        "complete": manifest["complete"],
        "provisional": {
            "start": (last - timedelta(days=PROVISIONAL_DAYS - 1)).isoformat(),
            "end": last.isoformat(),
        },
        "warts": notes,
        **({"messes": messes} if messes else {}),
    }

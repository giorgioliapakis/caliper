"""Messy agency spreadsheets for offline media (what the `prepare-data` skill, section 5, maps).

Real post-buy reports arrive as XLSX or CSV with title rows, a two-row merged
header, weekly flights, GRPs, a mix of date formats, notes and subtotal rows
in the middle of the data, currency strings, and the odd typo in a channel
name. `write_offline_media` writes such a sheet from a world's offline
channels and returns the truth (flights and the channel-name mapping) so the
mapping skill and its validator can be tested against it.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font

from caliper_sim.chaos import unit_hash
from caliper_sim.delivery import Cube, to_cents
from caliper_sim.env import SimEnv

#: How the agency labels each channel. The second label is a typo that shows
#: up in some rows, as it does in real sheets.
LABELS = {"tv": ("Television", "Televsion"), "ooh": ("Out of Home", "Out-of-home")}
NATIONAL = "National"


@dataclass(frozen=True)
class Flight:
    channel_id: str
    geo_id: str | None  # None: national
    start: date
    end: date  # inclusive
    cents: int
    grps: float | None


@dataclass
class OfflineSheet:
    path: Path
    flights: list[Flight]
    channel_labels: dict[str, str]  # every label used in the sheet -> channel_id
    market_labels: dict[str, str | None]  # market label -> geo_id (None = national)
    header_rows: int
    notes: list[str] = field(default_factory=list)


def flights_from_world(env: SimEnv, channels: list[str] | None = None) -> list[Flight]:
    """Weekly (Monday-start) flights per offline channel and market."""
    cfg = env.config
    cube: Cube = env.cube()
    offline = [c for c in cfg.channels if c.platform == "offline"]
    if channels is not None:
        offline = [c for c in offline if c.channel_id in channels]
    out: list[Flight] = []
    weekday0 = cfg.start_date.weekday()
    for ch in offline:
        k = cube.channel_ids.index(ch.channel_id)
        spend = cube.spend[:, :, k]
        markets: list[tuple[str | None, np.ndarray]] = (
            [(None, cube.total(ch.channel_id))]
            if not ch.has_geo
            else [(g, spend[:, i]) for i, g in enumerate(cube.geo_ids)]
        )
        for geo_id, series in markets:
            d = 0
            while d < cube.n_days:
                end = min(cube.n_days, d + (7 - (weekday0 + d) % 7))
                cents = int(to_cents(series[d:end].sum()))
                if cents > 0:
                    grps = round(cents / 100 / (ch.cpm * 10), 1) if ch.channel_id == "tv" else None
                    out.append(
                        Flight(ch.channel_id, geo_id, cube.day(d), cube.day(end - 1), cents, grps)
                    )
                d = end
    return out


def _fmt_date(d: date, style: int) -> object:
    return [d, d.strftime("%d/%m/%Y"), d.isoformat(), d.strftime("%d %b %Y")][style % 4]


def _fmt_money(cents: int, style: int) -> object:
    return cents / 100 if style % 3 else f"${cents / 100:,.2f}"


def write_offline_media(
    env: SimEnv,
    directory: Path,
    fmt: Literal["xlsx", "csv"] = "xlsx",
    channels: list[str] | None = None,
) -> OfflineSheet:
    directory.mkdir(parents=True, exist_ok=True)
    flights = flights_from_world(env, channels)
    names = {g.geo_id: g.name for g in env.config.geos}
    seed = env.config.seed
    title = [
        [f"{env.brand.name.upper()} - OFFLINE MEDIA POST-BUY REPORT"],
        ["Prepared by Sim Media Agency. All figures net of agency commission."],
        [],
    ]
    header = [
        ["Medium", "Market", "Flight", None, "Investment", None, "Comments"],
        [None, None, "Start", "End", f"Net Cost ({env.config.currency})", "GRPs", None],
    ]
    rows: list[list[object]] = []
    used: dict[str, str] = {}
    notes: list[str] = []
    ordered = sorted(flights, key=lambda f: (f.channel_id, f.geo_id or "", f.start))
    # ~8% of rows carry the typo, and every channel with 3+ rows has at least one
    first_typo: dict[str, int] = {}
    for i, f in enumerate(ordered):
        best = first_typo.get(f.channel_id)
        if best is None or unit_hash(seed, "typo", i) < unit_hash(seed, "typo", best):
            first_typo[f.channel_id] = i
    counts = {c: sum(f.channel_id == c for f in ordered) for c in first_typo}
    for i, f in enumerate(ordered):
        typo = unit_hash(seed, "typo", i) < 0.08 or (
            counts[f.channel_id] >= 3 and first_typo[f.channel_id] == i
        )
        label = LABELS.get(f.channel_id, (f.channel_id.upper(), f.channel_id.upper()))[int(typo)]
        used[label] = f.channel_id
        style = int(unit_hash(seed, "style", i) * 12)
        market = names[f.geo_id] if f.geo_id else NATIONAL
        rows.append(
            [
                label,
                market,
                _fmt_date(f.start, style),
                _fmt_date(f.end, style + 1),
                _fmt_money(f.cents, style),
                f.grps,
                "make-good spots included" if unit_hash(seed, "mg", i) < 0.05 else None,
            ]
        )
        if unit_hash(seed, "note", i) < 0.04:
            note = f"Note: {market} week of {f.start:%d %b} re-cut after client feedback"
            notes.append(note)
            rows.append([note])
    # subtotal rows after each channel block, which a parser must skip
    out_rows: list[list[object]] = []
    current = None
    total = 0
    for r in rows:
        ch = used.get(r[0]) if isinstance(r[0], str) else None
        if ch and current and ch != current:
            out_rows.append([f"Subtotal {current.upper()}", None, None, None, total / 100])
            total = 0
        if ch:
            current = ch
            total += _cents_of(r[4])
        out_rows.append(r)
    if current:
        out_rows.append([f"Subtotal {current.upper()}", None, None, None, total / 100])
    out_rows.append([])
    out_rows.append(["Source: agency billing system export. Figures may be restated next month."])

    path = directory / f"{env.brand.brand_id}_offline_media.{fmt}"
    if fmt == "xlsx":
        wb = Workbook()
        ws = wb.active
        ws.title = "Post-buy"
        for r in title + header + out_rows:
            ws.append(r)
        ws["A1"].font = Font(bold=True, size=14)
        h = len(title) + 1
        ws.merge_cells(start_row=h, start_column=3, end_row=h, end_column=4)  # Flight
        ws.merge_cells(start_row=h, start_column=5, end_row=h, end_column=6)  # Investment
        ws.merge_cells(start_row=h, start_column=1, end_row=h + 1, end_column=1)
        ws.merge_cells(start_row=h, start_column=2, end_row=h + 1, end_column=2)
        for row in ws.iter_rows(min_row=h + 2):
            for cell in row[2:4]:
                if isinstance(cell.value, date):
                    cell.number_format = "DD-MMM-YY"
        wb.save(path)
    else:
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            for r in title + header + out_rows:
                w.writerow([v.isoformat() if isinstance(v, date) else v for v in r])
    market_labels: dict[str, str | None] = {NATIONAL: None} | {
        names[f.geo_id]: f.geo_id for f in flights if f.geo_id
    }
    return OfflineSheet(path, flights, used, market_labels, len(title) + len(header), notes)


def _cents_of(v: object) -> int:
    if isinstance(v, str):
        return round(float(v.replace("$", "").replace(",", "")) * 100)
    return round(float(v) * 100)  # type: ignore[arg-type]


def spread_daily(f: Flight) -> list[tuple[date, int]]:
    """Even flight-to-daily spreading in cents (the default method in 6.1)."""
    n = (f.end - f.start).days + 1
    base, rem = divmod(f.cents, n)
    return [(f.start + timedelta(days=i), base + (1 if i < rem else 0)) for i in range(n)]

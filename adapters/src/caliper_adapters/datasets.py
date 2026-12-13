"""Public datasets as MMMDataset.

`meridian_sample()` is Google's simulated geo dataset that ships with Meridian
(`meridian/data/simulated_data/csv/geo_all_channels.csv`): 40 geos x 156 weeks,
5 paid channels with impressions and spend, 2 controls, a promo and an organic
channel. The CSV is pinned to one upstream commit and checked by hash, then
cached under data/cache/datasets/.
"""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np

from caliper.engines import MMMDataset
from caliper_adapters import cache

MERIDIAN_COMMIT = "4229a279581b11ee09ad6f616324f90778480a25"
MERIDIAN_SAMPLE_PATH = "meridian/data/simulated_data/csv/geo_all_channels.csv"
MERIDIAN_SAMPLE_URL = (
    f"https://raw.githubusercontent.com/google/meridian/{MERIDIAN_COMMIT}/{MERIDIAN_SAMPLE_PATH}"
)
MERIDIAN_SAMPLE_SHA256 = "d9ee016f7cd21f5c90b50da10a794af91a372b69f881d3caa266edd41fdafbf6"

CHANNELS = [f"channel{i}" for i in range(5)]
# Promo (a non-media treatment) and the organic channel are passed as controls:
# MMMDataset has no slot for them, and leaving them out would bias paid media.
CONTROL_COLUMNS = {
    "competitor_sales_control": "competitor_sales_control",
    "sentiment_score_control": "sentiment_score_control",
    "promo": "Promo",
    "organic_channel0_impression": "Organic_channel0_impression",
}


def _download(url: str, sha256: str, dest: Path) -> bytes:
    if dest.is_file():
        data = dest.read_bytes()
        if hashlib.sha256(data).hexdigest() == sha256:
            return data
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - pinned https URL
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ValueError(f"{url}: sha256 {got} != expected {sha256}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return data


def parse_meridian_csv(text: str) -> MMMDataset:
    rows = list(csv.DictReader(io.StringIO(text)))
    geos = list(dict.fromkeys(r["geo"] for r in rows))
    dates = sorted({r["time"] for r in rows})
    g_ix = {g: i for i, g in enumerate(geos)}
    t_ix = {t: i for i, t in enumerate(dates)}
    G, T, C, K = len(geos), len(dates), len(CHANNELS), len(CONTROL_COLUMNS)
    kpi = np.full((G, T), np.nan)
    spend = np.full((G, T, C), np.nan)
    exposure = np.full((G, T, C), np.nan)
    controls = np.full((G, T, K), np.nan)
    population = np.full(G, np.nan)
    for r in rows:
        g, t = g_ix[r["geo"]], t_ix[r["time"]]
        kpi[g, t] = float(r["conversions"]) * float(r["revenue_per_conversion"])
        for c in range(C):
            spend[g, t, c] = float(r[f"Channel{c}_spend"])
            exposure[g, t, c] = float(r[f"Channel{c}_impression"])
        for k, col in enumerate(CONTROL_COLUMNS.values()):
            controls[g, t, k] = float(r[col])
        population[g] = float(r["population"])
    for name, arr in [
        ("kpi", kpi),
        ("spend", spend),
        ("exposure", exposure),
        ("controls", controls),
    ]:
        if np.isnan(arr).any():
            raise ValueError(f"meridian sample: {name} has missing geo x time cells")
    return MMMDataset(
        dates=[date.fromisoformat(d) for d in dates],
        geos=geos,
        channels=CHANNELS,
        kpi=kpi,
        spend=spend,
        population=population,
        exposure=exposure,
        controls=controls,
        control_names=list(CONTROL_COLUMNS),
        revenue_per_kpi=None,
        snapshot_id=f"meridian-sample@{MERIDIAN_COMMIT[:12]}",
    )


def subset(data: MMMDataset, n_geos: int | None = None, n_periods: int | None = None) -> MMMDataset:
    """The first n_geos geos (file order) and first n_periods weeks."""
    g = slice(0, n_geos)
    t = slice(0, n_periods)
    out = MMMDataset(
        dates=data.dates[t],
        geos=data.geos[g],
        channels=data.channels,
        kpi=data.kpi[g, t],
        spend=data.spend[g, t],
        population=data.population[g],
        exposure=None if data.exposure is None else data.exposure[g, t],
        controls=None if data.controls is None else data.controls[g, t],
        control_names=data.control_names,
        revenue_per_kpi=data.revenue_per_kpi,
        snapshot_id=data.snapshot_id,
    )
    if n_geos is not None or n_periods is not None:
        out.snapshot_id = f"{data.snapshot_id}:{len(out.geos)}x{len(out.dates)}"
    return out


def meridian_sample(n_geos: int | None = None, n_periods: int | None = None) -> MMMDataset:
    """Meridian's simulated geo sample, optionally cut to the first n geos and weeks.

    KPI is revenue (conversions x revenue_per_conversion), since revenue per
    conversion varies by geo and week and MMMDataset carries a single value.
    """
    dest = cache.cache_root() / "datasets" / f"meridian_geo_all_channels_{MERIDIAN_COMMIT[:12]}.csv"
    text = _download(MERIDIAN_SAMPLE_URL, MERIDIAN_SAMPLE_SHA256, dest).decode()
    return subset(parse_meridian_csv(text), n_geos, n_periods)

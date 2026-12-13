"""Geo panels for the oracles: meridian-geox's example data and Caliper worlds.

A geo panel here is a long data frame with columns `date`, `location`,
`conversions` and either `spend` or `spend_cell_<k>`, the layout
meridian-geox reads.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from caliper.contracts import Intervention, WorldConfig

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "oracles" / "geo"

#: google/matched_markets commit whose example CSVs the classic-TBR oracle uses.
MATCHED_MARKETS_COMMIT = "5e3cd95"


def meridian_geox_example(name: str) -> pd.DataFrame:
    """One of the CSVs shipped in `meridian_geox/data`, read as its e2e tests do."""
    import meridian_geox

    path = Path(meridian_geox.__file__).parent / "data" / name
    df = pd.read_csv(path, sep=None, engine="python")
    df["date"] = pd.to_datetime(df["date"])
    df["location"] = df["location"].astype(str)
    return df


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matched_markets_csv(name: str) -> Path:
    """Fetch an example CSV from matched_markets at the pinned commit (cached)."""
    path = CACHE / "matched_markets" / MATCHED_MARKETS_COMMIT / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://raw.githubusercontent.com/google/matched_markets/"
            f"{MATCHED_MARKETS_COMMIT}/matched_markets/csv/{name}"
        )
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (pinned GitHub URL)
            path.write_bytes(r.read())
    return path


def world_frame(
    config: WorldConfig,
    interventions: list[Intervention],
    channels: list[str],
) -> pd.DataFrame:
    """A world's reported KPI per geo and day, with the named channels' spend.

    One channel gives a `spend` column; several give `spend_cell_1`,
    `spend_cell_2`, ... in that order (one per test cell).
    """
    from caliper_sim.worlds import simulate

    world = simulate(config, interventions)
    kpi = world.kpi.to_pandas()
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(kpi["date"]),
            "location": kpi["geo_id"].astype(str),
            "conversions": kpi["value"].to_numpy(),
        }
    )
    media = world.media.to_pandas()
    cols = (
        ["spend"] if len(channels) == 1 else [f"spend_cell_{i + 1}" for i in range(len(channels))]
    )
    for col, ch in zip(cols, channels, strict=True):
        m = media[media["channel_id"] == ch]
        s = pd.Series(
            m["spend"].to_numpy(),
            index=pd.MultiIndex.from_arrays([pd.to_datetime(m["date"]), m["geo_id"].astype(str)]),
        )
        idx = pd.MultiIndex.from_arrays([df["date"], df["location"]])
        df[col] = s.reindex(idx).fillna(0.0).to_numpy()
    return df


def true_effect(
    config: WorldConfig,
    with_test: list[Intervention],
    without_test: list[Intervention],
    geos: set[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float:
    """Total reported KPI in `geos` over [start, end] with the test minus without.

    The generator uses common random numbers, so this difference is exactly
    the test's causal effect on the observed data.
    """
    from caliper_sim.worlds import simulate

    def total(ivs: list[Intervention]) -> float:
        k = simulate(config, ivs).kpi.to_pandas()
        d = pd.to_datetime(k["date"])
        sel = k["geo_id"].astype(str).isin(geos) & (d >= start) & (d <= end)
        return float(np.sum(k.loc[sel, "value"].to_numpy()))

    return total(with_test) - total(without_test)


def design_frame(case: str) -> pd.DataFrame:
    """The raw meridian-format frame each design fixture was generated from.

    Shared by the fixture generator and the data-preparation oracle, so the
    service's quality checks and pivoting run on exactly the reference's input.
    """
    if case in ("design_single_holdback", "design_single_random"):
        return meridian_geox_example("example_design_data_single_cell.csv")
    if case == "design_single_outliers":
        # A geo with spend and no conversions, and a spiked date.
        bad = meridian_geox_example("example_design_data_single_cell.csv")
        bad.loc[bad["location"] == "10", "conversions"] = 0.0
        bad.loc[bad["location"] == "10", "spend"] = 100.0
        bad.loc[bad["date"] == pd.to_datetime("2020-01-15"), "conversions"] *= 99999.0
        return bad
    if case == "design_multi_go_dark_heavy_up":
        return meridian_geox_example("example_design_data_multi_cell_go_dark_heavy_up.csv")
    if case == "design_world_go_dark":
        from caliper_sim.worlds.presets import us_dtc

        config = us_dtc(seed=11, n_days=150)
        pre = world_frame(config, [], ["meta"])
        return pre[pre["date"] < pd.Timestamp(config.start_date) + pd.Timedelta(days=120)]
    raise KeyError(case)

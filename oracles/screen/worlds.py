"""Caliper-generated worlds for the screening oracles and the truth check.

A preset world goes through the same path as a company's data: `caliper-sim
export` (the data contract files, without the deliberate warts), the
validator and the loader's array builder, then `caliper.screen.data.weekly`.
No database is needed: `caliper.data.load.to_dataset` reads the validated
files directly.
"""

from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import numpy as np

from caliper.engines import MMMDataset
from caliper.screen.data import Weekly, weekly
from oracles.screen.reference import enc

#: Preset name -> (brand preset, country for Robyn's holidays).
WORLDS = {"world_us_dtc": ("us_dtc", "US"), "world_au_brand": ("au_brand", "AU")}
N_DAYS = 3 * 364
#: Controls are renamed so a control called "holiday" can't clash with
#: Robyn's Prophet holiday column.
CTL = "ctl_"
START = date(2022, 1, 3)  # a Monday


def world_dataset(preset: str, n_days: int = N_DAYS, seed: int = 0, *, full: bool = False):
    """(MMMDataset, WorldTruth) of a preset world, through export and load
    (with `full`, also the brand and the simulated world)."""
    from caliper.data.load import to_dataset
    from caliper.data.validate import validate
    from caliper_sim.brands.presets import preset as brand_preset
    from caliper_sim.export import export_world
    from caliper_sim.worlds import simulate

    # A fixed calendar that ends in the past, so the files are "complete".
    brand = brand_preset(preset, n_days=n_days, seed=seed, start=START)
    world = simulate(brand.world)
    with tempfile.TemporaryDirectory() as tmp:
        export_world(brand, world, Path(tmp), warts=False)
        report, src = validate(tmp)
        if not report.ok:
            raise RuntimeError(f"exported world {preset} does not validate: {report.errors}")
        ds: MMMDataset = to_dataset(src, report.manifest)
    if full:
        return ds, world.truth, brand, world
    return ds, world.truth


def robyn_frame(w: Weekly) -> dict[str, dict]:
    """A Weekly as robyn_ref.R's column format: DATE, revenue, spends, controls."""
    cols: dict[str, dict] = {"DATE": {"type": "date", "values": [d.isoformat() for d in w.dates]}}
    cols["revenue"] = {"type": "f64", "b64": enc(w.kpi)}
    for k, c in enumerate(w.channels):
        cols[c] = {"type": "f64", "b64": enc(w.spend[:, k])}
    for k, c in enumerate(w.control_names):
        cols[CTL + c] = {"type": "f64", "b64": enc(w.controls[:, k])}
    return cols


def bounds(channels: list[str], adstock: str = "geometric") -> dict[str, list[float]]:
    b: dict[str, list[float]] = {}
    for c in channels:
        b[f"{c}_alphas"] = [0.5, 3.0]
        b[f"{c}_gammas"] = [0.3, 1.0]
        if adstock == "geometric":
            b[f"{c}_thetas"] = [0.0, 0.8]
        else:
            b[f"{c}_shapes"] = [0.0001, 2.0]
            b[f"{c}_scales"] = [0.0, 0.1]
    b["train_size"] = [0.5, 0.8]
    return b


def robyn_config(name: str, w: Weekly, adstock: str = "geometric") -> dict:
    _, country = WORLDS[name]
    return {
        "data": robyn_frame(w),
        "date_var": "DATE",
        "dep_var": "revenue",
        "dep_var_type": "revenue" if w.revenue_per_kpi is None else "conversion",
        "prophet_vars": ["trend", "season", "holiday"],
        "prophet_country": country,
        "use_robyn_holidays": True,
        "context_vars": [CTL + c for c in w.control_names] or None,
        "paid_media_spends": list(w.channels),
        "paid_media_vars": list(w.channels),
        "organic_vars": None,
        "window_start": w.dates[0].isoformat(),
        "window_end": w.dates[-1].isoformat(),
        "adstock": adstock,
        "hyperparameters": bounds(w.channels, adstock),
        "intercept": True,
        "intercept_sign": "non_negative",
        "rssd_zero_penalty": True,
        "ts_validation": False,
    }


def world_case(name: str, n_sets: int = 8, seed: int = 21) -> dict:
    preset, _ = WORLDS[name]
    ds, _truth = world_dataset(preset)
    w = weekly(ds)
    cfg = robyn_config(name, w)
    rng = np.random.default_rng(seed)
    b = cfg["hyperparameters"]
    keys = [k for k in b if k != "train_size"]
    sets = []
    for _ in range(n_sets):
        s = {k: float(rng.uniform(*b[k])) for k in keys}
        s["lambda_hp"] = float(rng.uniform(0, 1))
        s["train_size"] = 1.0
        sets.append(s)
    return {"config": cfg, "hyper_sets": sets}

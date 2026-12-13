"""Run the Rust port on a GeoLift fixture's own inputs (oracles/test_geolift.py and
bench/geolift/speed.py).

Panels are rebuilt from the data the R side read back (`outputs["data"]`), with the
geos in augsynth's unit order (`outputs["units"]`), so unit-indexed outputs (weights,
treatment flags) line up one to one.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

import _caliper_engine as engine
from oracles.geolift.reference import dec


def panel(data: dict, units: list[str] | None = None) -> tuple[np.ndarray, list[str], list[int]]:
    """A long panel (location, time, Y) as a `(period, geo)` array, its geo names and
    its times. Geos follow `units` when given, else C-locale order."""
    loc = [str(g).lower() for g in data["location"]]  # GeoLift lower-cases locations
    tim = [int(t) for t in data["time"]]
    y = dec(data["Y"])
    names = [str(g).lower() for g in units] if units is not None else sorted(set(loc))
    times = sorted(set(tim))
    gi = {g: i for i, g in enumerate(names)}
    ti = {t: j for j, t in enumerate(times)}
    out = np.full((len(times), len(names)), np.nan)
    for g, t, v in zip(loc, tim, y, strict=True):
        out[ti[t], gi[g]] = v
    return out, names, times


def geolift_config(task: dict) -> dict[str, Any]:
    perm = (
        {"type": "block"}
        if task.get("conformal_type", "iid") == "block"
        else {"type": "iid", "ns": int(task.get("ns", 1000))}
    )
    return {
        "ascm": {
            "progfunc": str(task.get("model", "None")).lower(),
            "fixed_effects": bool(task.get("fixed_effects", True)),
        },
        "alpha": float(task.get("alpha", 0.1)),
        "stat_test": str(task.get("stat_test", "Total")).lower(),
        "permutation": perm,
        "confidence_intervals": True,
        "interval_method": "jackknife+" if task.get("method") == "jackknife+" else "conformal",
        "grid_size": 250,
        "pointwise": True,
        "pointwise_grid_size": 50,
        "seed": int(task.get("seed", 0)),
    }


def loads(s: str) -> Any:
    def fix(v: Any) -> Any:
        if isinstance(v, str) and v in ("nan", "inf", "-inf"):
            return float(v)
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        return v

    return fix(json.loads(s))


def readout_inputs(fx: dict) -> tuple[np.ndarray, np.ndarray, int, list[int]]:
    """(panel, treated flags, t0, times) for a geolift fixture, panel trimmed to the
    treatment end as GeoLift trims it."""
    task, o = fx["inputs"], fx["outputs"]
    y, _, times = panel(o["data"], o["units"])
    keep = [j for j, t in enumerate(times) if t <= int(task["end"])]
    y = y[keep]
    times = [times[j] for j in keep]
    t0 = sum(t < int(task["start"]) for t in times)
    return y, np.asarray(o["trt"], dtype=np.uint8), t0, times


def run_geolift(fx: dict, **over: Any) -> dict:
    y, trt, t0, _ = readout_inputs(fx)
    cfg = geolift_config(fx["inputs"])
    cfg.update(over)
    return loads(engine.geo_geolift(y, trt, t0, json.dumps(cfg)))


def pvalue(fx: dict, h0: float, task: dict | None = None) -> float:
    """augsynth's conformal p-value of `h0` on the whole panel (GeoLift's grid)."""
    task = task or fx["inputs"]
    y, trt, t0, _ = readout_inputs(fx)
    cfg = geolift_config(task)
    stat = cfg["stat_test"]
    ascm = dict(cfg["ascm"])
    if ascm["progfunc"] == "ridge":  # refits keep the lambda the pre-period fit chose
        fit = loads(engine.geo_synth_fit(np.ascontiguousarray(y[:t0]), trt, json.dumps(ascm)))
        ascm["lambda"] = fit["lambda"]
    return engine.geo_synth_pvalue(
        y,
        trt,
        y.shape[0] - t0,
        [float(h0)],
        json.dumps(ascm),
        json.dumps(cfg["permutation"]),
        json.dumps(stat),
    )

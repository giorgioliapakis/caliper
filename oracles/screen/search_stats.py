"""Summary statistics of a full search, computed the same way for Robyn's
recorded searches and for Caliper's, for the statistical oracle.

Per search (one seed, 2000 iterations x 5 trials), over the models in the
kept Pareto fronts: their number, the number on the first front, the 10%,
50% and 90% quantiles of NRMSE and DECOMP.RSSD (and MAPE.LIFT with lift
studies), the first front's medians, and each paid channel's median ROI.
"""

from __future__ import annotations

import json

import numpy as np

import _caliper_engine as engine
from oracles.harness import load_reference
from oracles.screen.compare import STOCK, config
from oracles.screen.convert import as_list, numbers, screen_data, studies

#: Robyn's recorded searches keep the models in the kept Pareto fronts only
#: (`robyn_outputs` drops the rest), so every statistic is over those.
COUNTS = ("pareto_n", "front1_n")
OBJECTIVES = (
    "nrmse_q10",
    "nrmse_median",
    "nrmse_q90",
    "rssd_q10",
    "rssd_median",
    "rssd_q90",
    "front1_nrmse_median",
    "front1_rssd_median",
)
CAL_OBJECTIVES = ("mape_q10", "mape_median", "mape_q90")
#: Robyn's demo paid channels (the order of the engine's `roi_total`).
PAID = ("tv_S", "ooh_S", "print_S", "facebook_S", "search_S")


def stats(search: dict, calibrated: bool) -> dict[str, float]:
    """Statistics of one search's models in the kept fronts (`front <= fronts`):
    counts, objective quantiles, and each paid channel's median ROI
    (`roi_<channel>`)."""
    nrmse, rssd, mape, front = (
        np.asarray(search[k], dtype=float) for k in ("nrmse", "rssd", "mape", "front")
    )
    sel = np.isfinite(front) & (front <= search["fronts"])
    f1 = front == 1
    q = lambda v, p: float(np.quantile(v[sel], p))  # noqa: E731
    out = {
        "pareto_n": float(sel.sum()),
        "front1_n": float(f1.sum()),
        "nrmse_q10": q(nrmse, 0.1),
        "nrmse_median": q(nrmse, 0.5),
        "nrmse_q90": q(nrmse, 0.9),
        "rssd_q10": q(rssd, 0.1),
        "rssd_median": q(rssd, 0.5),
        "rssd_q90": q(rssd, 0.9),
        "front1_nrmse_median": float(np.median(nrmse[f1])),
        "front1_rssd_median": float(np.median(rssd[f1])),
    }
    if calibrated:
        out |= {"mape_q10": q(mape, 0.1), "mape_median": q(mape, 0.5), "mape_q90": q(mape, 0.9)}
    for ch, v in search["roi"].items():
        out[f"roi_{ch}"] = float(np.median(np.asarray(v, dtype=float)))
    return out


def robyn_search(case: str) -> dict:
    """A recorded Robyn search (`fixtures/screen_search/<case>.json`) in the
    shape `stats` takes; ROI over the kept-front models, per channel."""
    from oracles.screen.reference import dec

    o = load_reference("screen_search", case)["outputs"]
    m = o["models"]
    r = o["pareto_roi"]
    roi, front = dec(r["roi_total"]), dec(r["front"])
    keep = np.isfinite(front) & (front <= o["pareto_fronts"])
    return {
        "nrmse": dec(m["nrmse"]),
        "rssd": dec(m["decomp_rssd"]),
        "mape": dec(m["mape"]),
        "front": dec(m["front"]),
        "fronts": o["pareto_fronts"],
        "roi": {ch: roi[keep & (np.array(r["rn"]) == ch)] for ch in PAID},
    }


def demo_problem(calibrated: bool) -> tuple[dict, dict, list, dict]:
    """Robyn's demo setup as the engine's inputs (from the recorded fixture)."""
    fx = load_reference("screen", "demo_geometric")
    cfg = fx["inputs"]["config"]
    inputs = fx["outputs"]["inputs"]
    media = as_list(inputs["all_media"])
    b = cfg["hyperparameters"]
    rng = lambda k: {"lo": b[k][0], "hi": b[k][1]}  # noqa: E731
    space = {
        "media": [
            {"theta": rng(f"{m}_thetas"), "alpha": rng(f"{m}_alphas"), "gamma": rng(f"{m}_gammas")}
            for m in media
        ]
    }
    st = studies(inputs, media) if calibrated else []
    return screen_data(inputs), config(cfg, STOCK), st, space


def caliper_search(
    calibrated: bool, seed: int, iterations: int = 2000, trials: int = 5, workers: int = 8
) -> dict:
    """Caliper's search on Robyn's demo, in the shape `stats` takes."""
    data, cfg, st, space = demo_problem(calibrated)
    sc = {
        "iterations": iterations,
        "trials": trials,
        "workers": workers,
        "seed": seed,
        "algo": "two_points_de",
    }
    out = numbers(
        json.loads(
            engine.screen_search(
                json.dumps(data),
                json.dumps(cfg),
                json.dumps(st),
                json.dumps(space),
                json.dumps(sc),
                "{}",
                False,
            )
        )
    )
    m = out["models"]
    front = np.array([np.nan if x["front"] is None else x["front"] for x in m], dtype=float)
    keep = np.isfinite(front) & (front <= out["fronts"])
    roi = np.array([x["roi_total"] for x in m], dtype=float)
    return {
        "nrmse": [x["nrmse"] for x in m],
        "rssd": [x["decomp_rssd"] for x in m],
        "mape": [x["mape"] for x in m],
        "front": front,
        "fronts": out["fronts"],
        "roi": {ch: roi[keep, i] for i, ch in enumerate(PAID)},
    }

"""Record Robyn 3.12.1 full searches for the statistical oracle
(`oracles/test_screen_search.py`) and the benchmark (`bench/screen`).

    uv run python -m oracles.screen.search_reference [--smoke]

Robyn's demo setup (`dt_simulated_weekly`, geometric adstock, the demo's
hyperparameter bounds), `robyn_run(iterations = 2000, trials = 5, cores = 8,
nevergrad_algo = "TwoPointsDE")` then `robyn_outputs(pareto_fronts = "auto",
clusters = TRUE)`, for several seeds, without and with the demo's lift
studies. Each seed runs on its own 8-CPU Modal container, in parallel.

Kept per seed (a selection of Robyn's output columns, nothing computed):
every model's NRMSE, DECOMP.RSSD, MAPE.LIFT and Pareto front; the
Pareto-front models' per-channel ROI (`xDecompAgg / total_spend`); the
number of clusters; and the timings (`robyn_run` seconds, per-trial minutes).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from oracles.harness import FIXTURES
from oracles.screen.generate_fixtures import demo_cases
from oracles.screen.reference import call, cols_to_dict, enc

OUT = FIXTURES / "screen_search"
#: Trial t of a search with seed s runs on seed s + t (Robyn and Caliper), so
#: seeds 10 apart give searches with disjoint trial streams: independent
#: replicates for the statistical oracle.
SEEDS = tuple(range(10, 150, 10))  # 14 searches
CAL_SEEDS = tuple(range(10, 110, 10))  # 10 searches
ITERATIONS, TRIALS, CORES = 2000, 5, 8


def payload(calibrated: bool, seed: int, iterations: int, trials: int) -> dict:
    cfg = dict(demo_cases()["demo_geometric"]["config"])
    if not calibrated:
        cfg.pop("calibration", None)
    return {
        "task": "search",
        "config": cfg,
        "iterations": iterations,
        "trials": trials,
        "cores": CORES,
        "seed": seed,
        "algo": "TwoPointsDE",
        "clusters": True,
    }


def keep(out: dict) -> dict:
    r = out["result"]
    res = cols_to_dict(r["result"])
    agg = cols_to_dict(r["agg"])
    paid = list(r["inputs"]["paid_media_selected"])
    rows = [i for i, rn in enumerate(agg["rn"]) if rn in paid]
    roi = {
        "sol_id": [str(agg["solID"][i]) for i in rows],
        "rn": [str(agg["rn"][i]) for i in rows],
        "roi_total": enc(np.array([agg["xDecompAgg"][i] / agg["total_spend"][i] for i in rows])),
        "front": enc(np.array([agg["robynPareto"][i] for i in rows], dtype=float)),
    }
    front = np.array(res["robynPareto"], dtype=float)
    return {
        "models": {
            "nrmse": enc(res["nrmse"]),
            "decomp_rssd": enc(res["decomp.rssd"]),
            "mape": enc(res["mape"]),
            "front": enc(front),
            "trial": enc(np.array(res["trial"], dtype=float)),
        },
        "pareto_roi": roi,
        "pareto_fronts": r["pareto_fronts"],
        "n_clusters": r["n_clusters"],
        "run_seconds": r["run_seconds"],
        "pareto_seconds": r["pareto_seconds"],
        "elapsed_min_trials": r["elapsed_min_trials"],
        "wall_seconds": out["wall_seconds"],
        "cpu_count": out.get("cpu_count"),
    }


def name(calibrated: bool, seed: int) -> str:
    return f"demo_{'calibrated' if calibrated else 'uncalibrated'}_seed{seed}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="one short search, not saved")
    args = ap.parse_args()
    if args.smoke:
        out = call([payload(False, 1, 160, 1)], search=True)[0]
        k = keep(out)
        print(
            json.dumps(
                {kk: v for kk, v in k.items() if kk not in ("models", "pareto_roi")}, indent=1
            )
        )
        return
    jobs = [(False, s) for s in SEEDS] + [(True, s) for s in CAL_SEEDS]
    # searches already recorded are kept (each costs about $0.11 on Modal)
    jobs = [j for j in jobs if not (OUT / f"{name(*j)}.json").exists()]
    outs = call([payload(c, s, ITERATIONS, TRIALS) for c, s in jobs], search=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for (cal, seed), out in zip(jobs, outs, strict=True):
        body = {
            "reference": {
                "name": "Robyn",
                "version": out["versions"]["Robyn"],
                "versions": out["versions"],
            },
            "inputs": payload(cal, seed, ITERATIONS, TRIALS),
            "outputs": keep(out),
        }
        (OUT / f"{name(cal, seed)}.json").write_text(json.dumps(body, separators=(",", ":")))
        print(name(cal, seed), f"{out['wall_seconds']:.0f} s", body["outputs"]["pareto_fronts"])


if __name__ == "__main__":
    main()

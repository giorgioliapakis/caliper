"""The brand-shaped calibration check: the lab's worlds, not the model's.

This is **not** SBC. Each world comes from the scenario lab's business-model generator
(its own carryover shapes, saturation curves, funnels, halos, confounding), so the
truth is not drawn from Caliper's prior and the data are not drawn from Caliper's
likelihood. What it does check is the question a brand cares about: on worlds like
its own, where does the true ROI fall within Caliper's posterior? If ranks of the
truth were uniform here as well, the posterior would be calibrated for such brands;
where they aren't, and exact SBC on the same designs passes, the gap comes from the
model not matching the world (misspecification), not from the sampler or the code.

Each world is loaded through the data contract and fitted exactly as the lab fits
it (`caliper_sim.lab.loop`), with the lab's frozen settings (4 chains x 1000 + 1000).
"""

from __future__ import annotations

import json
import platform
import time
import traceback
from typing import Any

import numpy as np

#: Posterior draws each truth is ranked among (ranks take N_POST + 1 values).
N_POST = 99
#: Default seeds: the dev range, past the lab's pilots (the frozen eval set is untouched).
SEED_BASE = 500


def thin(draws: np.ndarray, n_post: int) -> np.ndarray:
    n = draws.shape[0]
    return draws[[k * n // n_post for k in range(n_post)]]


def world(
    business_model: str, profile: str, seed: int, variant: str = "sampled", n_post: int = N_POST
) -> dict[str, Any]:
    """One world's record: per channel, the true ROI and mROI (the estimand the MMM
    targets, over the history), their ranks among thinned posterior draws, and the
    posterior's mean, sd and central intervals."""
    import _caliper_engine as eng
    from caliper_sim.lab.loop import DataRefusedError, _fit, _load, truth_for
    from caliper_sim.lab.settings import DEFAULT
    from caliper_sim.sbc.designs import lab_world

    t0 = time.perf_counter()
    rec: dict[str, Any] = {
        "kind": "brand",
        "task": {
            "business_model": business_model,
            "profile": profile,
            "variant": variant,
            "seed": seed,
        },
        "n_post": n_post,
        "platform": f"{platform.system()}-{platform.machine()}",
    }
    try:
        cfg, w = lab_world(business_model, profile, seed, variant)
        try:
            ds, _kpi_def, _fixes = _load(w)
        except DataRefusedError as exc:
            rec["status"] = "refused"
            rec["reason"] = f"data contract: {', '.join(exc.codes)}"
            return rec
        truth = truth_for(w, w, cfg.n_days, ds.revenue_per_kpi)["estimand"]
        fit = _fit(ds, DEFAULT, seed + 1)
        roi, mroi = fit.pop("_roi", None), fit.pop("_mroi", None)
        rec["fit"] = {k: v for k, v in fit.items() if not k.startswith("_")}
        if roi is None:
            rec["status"] = fit.get("status", "error")
            rec["reason"] = fit.get("reason")
            return rec
        chans = fit["channels"]
        rows = []
        for j, ch in enumerate(chans):
            if ch not in truth:
                continue
            t_roi, t_mroi = truth[ch]["roi"], truth[ch]["mroi"]
            row: dict[str, Any] = {"channel": ch, "spend": truth[ch]["spend"]}
            for what, tv, d in (("roi", t_roi, roi[:, j]), ("mroi", t_mroi, mroi[:, j])):
                if tv is None or not np.isfinite(tv):
                    continue
                th = thin(np.asarray(d, float), n_post)
                rank = eng.sbc_ranks(np.array([tv]), th[:, None], seed * 1000 + j)[0]
                q = np.quantile(d, [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975])
                row[what] = {
                    "truth": float(tv),
                    "rank": int(rank),
                    "mean": float(np.mean(d)),
                    "sd": float(np.std(d, ddof=1)),
                    "quantiles": [float(x) for x in q],
                }
            rows.append(row)
        rec["channels"] = rows
        rec["status"] = "ok"
    except Exception:  # noqa: BLE001 - recorded, so a batch never loses a world silently
        rec["status"] = "error"
        rec["reason"] = traceback.format_exc()[-1500:]
    finally:
        rec["seconds"] = time.perf_counter() - t0
    return rec


def tasks(
    cells: list[tuple[str, str, str]], per_cell: int, seed_base: int = SEED_BASE
) -> list[dict[str, Any]]:
    return [
        {"business_model": bm, "profile": pr, "variant": var, "seed": seed_base + i}
        for bm, pr, var in cells
        for i in range(per_cell)
    ]


def key(task: dict[str, Any]) -> str:
    return json.dumps(task, sort_keys=True)

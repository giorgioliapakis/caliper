"""Pre-registered v2 holdout benchmark: convergence (init_radius=0.5), off-simulator (pmx, sgw),
multiverse stacking, and bias-aware VOI (D715).

Runs 100% locally on CPU. Scores every arm on strictly proper scoring rules
(raw Winkler 90%, raw log-ROI CRPS, raw 90% coverage, median |log error|),
plus U4 convergence (R-hat <= 1.01, bulk ESS >= 400 on ROI) and strict convergence.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "bench" / "final-exam")]

import extgen  # noqa: E402

import _caliper_engine  # noqa: E402
from caliper.contracts import ChannelSpec, ModelSpec  # noqa: E402
from caliper.contracts.spec import SamplerSettings  # noqa: E402
from caliper.engines.caliper_rust import CaliperRustEngine  # noqa: E402
from caliper.multiverse import (  # noqa: E402
    default_multiverse_specs,
    evaluate_roi_posterior,
    rank_experiments_by_disagreement,
    run_multiverse,
)


def _u4_converged(fit) -> bool:
    """Exam U4 convergence rule: R-hat <= 1.01 and bulk ESS >= 400 on every channel's ROI."""
    roi = np.asarray(fit.draws["roi"], dtype=float)  # (chains, draws, M)
    if roi.ndim != 3:
        return False
    for m in range(roi.shape[2]):
        arr = np.ascontiguousarray(roi[:, :, m], dtype=np.float64)
        rh = float(_caliper_engine.rhat(arr))
        ess = float(_caliper_engine.ess_bulk(arr))
        if not (np.isfinite(rh) and np.isfinite(ess) and rh <= 1.01 and ess >= 400.0):
            return False
    return True


def _spec_for(
    ds, *, kpi_is_revenue: bool, seed: int, init_radius: float | None = None
) -> ModelSpec:
    knots = max(2, len(ds.dates) // 4)
    return ModelSpec(
        kpi="revenue" if kpi_is_revenue else "conversions",
        kpi_is_revenue=kpi_is_revenue,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in ds.channels],
        controls=list(ds.control_names),
        seasonality="knots",
        knots=knots,
        geo_scale="kpi",
        sampler=SamplerSettings(
            chains=4,
            warmup=1000,
            draws=1000,
            seed=seed,
            target_accept=0.9,
            init_radius=init_radius,
        ),
    )


def _roi_draws(spec: ModelSpec, fit) -> dict[str, np.ndarray]:
    roi = np.asarray(fit.draws["roi"], dtype=float)
    return {ch.name: roi[..., i].ravel() for i, ch in enumerate(spec.channels)}


def _summarise(scores) -> dict[str, float]:
    return {
        "n_channels": len(scores),
        "winkler_90": round(float(np.mean([s.winkler for s in scores])), 4),
        "crps": round(float(np.mean([s.crps for s in scores])), 4),
        "med_abs_log_err": round(float(np.median([s.abs_log_err for s in scores])), 4),
        "med_signed_log_err": round(float(np.median([s.signed_log_err for s in scores])), 4),
        "raw_cov_90": round(float(np.mean([s.covered for s in scores])), 4),
        "med_width_ratio": round(float(np.median([s.width_ratio for s in scores])), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    eng = CaliperRustEngine()

    offsim: dict[str, dict[str, list]] = {
        fam: {"base_r2": [], "init_r05": [], "geo_trend": [], "multiverse": []}
        for fam in ("pmx", "sgw")
    }
    conv = {
        "base_r2": {"u4": 0, "strict": 0, "divs": 0, "n": 0, "secs": []},
        "init_r05": {"u4": 0, "strict": 0, "divs": 0, "n": 0, "secs": []},
    }
    voi_hits = 0
    voi_total = 0

    for fam in ("pmx", "sgw"):
        for i in range(6):
            seed = 71500 + (0 if fam == "pmx" else 100) + i
            w = extgen.build(fam, seed)
            ds = extgen.weekly_dataset(w)
            tr_raw = w.truth()
            truth = {
                ch: float(v["roi"])
                for ch, v in tr_raw.items()
                if v.get("roi") is not None and float(v["roi"]) > 0
            }
            is_rev = ds.revenue_per_kpi is None

            sp_r2 = _spec_for(ds, kpi_is_revenue=is_rev, seed=715 + i, init_radius=None)
            sp_r05 = _spec_for(ds, kpi_is_revenue=is_rev, seed=715 + i, init_radius=0.5)
            sp_tr = sp_r05.model_copy(update={"geo_trend": True})

            t_a = time.perf_counter()
            fit_r2 = eng.fit(sp_r2, ds, log_lik=True)
            conv["base_r2"]["secs"].append(time.perf_counter() - t_a)
            conv["base_r2"]["u4"] += int(_u4_converged(fit_r2))
            conv["base_r2"]["strict"] += int(fit_r2.diagnostics.converged)
            conv["base_r2"]["divs"] += int(fit_r2.diagnostics.divergences)
            conv["base_r2"]["n"] += 1

            t_b = time.perf_counter()
            fit_r05 = eng.fit(sp_r05, ds, log_lik=True)
            conv["init_r05"]["secs"].append(time.perf_counter() - t_b)
            conv["init_r05"]["u4"] += int(_u4_converged(fit_r05))
            conv["init_r05"]["strict"] += int(fit_r05.diagnostics.converged)
            conv["init_r05"]["divs"] += int(fit_r05.diagnostics.divergences)
            conv["init_r05"]["n"] += 1

            fit_tr = eng.fit(sp_tr, ds, log_lik=True)

            s_r2 = evaluate_roi_posterior(_roi_draws(sp_r2, fit_r2), truth)
            s_r05 = evaluate_roi_posterior(_roi_draws(sp_r05, fit_r05), truth)
            s_tr = evaluate_roi_posterior(_roi_draws(sp_tr, fit_tr), truth)
            offsim[fam]["base_r2"].extend(s_r2)
            offsim[fam]["init_r05"].extend(s_r05)
            offsim[fam]["geo_trend"].extend(s_tr)

            mv_specs = default_multiverse_specs(
                sp_r05, n_weeks=len(ds.dates), include_sceptical=False
            )
            mv = run_multiverse(
                sp_r05,
                ds,
                specs=mv_specs,
                precomputed_fits={"baseline": fit_r05, "geo_trend": fit_tr},
                seed=715 + i,
                engine=eng,
            )
            s_mv = evaluate_roi_posterior(mv.stacked_roi_draws, truth)
            offsim[fam]["multiverse"].extend(s_mv)

            ranked = rank_experiments_by_disagreement(mv)
            err_map = {s.channel: s.abs_log_err for s in s_r05}
            if ranked and ranked[0].channel in err_map and len(err_map) >= 2:
                voi_total += 1
                if err_map[ranked[0].channel] >= float(np.median(list(err_map.values()))):
                    voi_hits += 1

            print(
                f"[{fam}/{i}] u4(r2={int(_u4_converged(fit_r2))},r05={int(_u4_converged(fit_r05))}) "
                f"winkler(r2={np.mean([s.winkler for s in s_r2]):.2f}, "
                f"r05={np.mean([s.winkler for s in s_r05]):.2f}, "
                f"tr={np.mean([s.winkler for s in s_tr]):.2f}, "
                f"mv={np.mean([s.winkler for s in s_mv]):.2f})",
                flush=True,
            )

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "convergence_offsim_12w": {
            k: {
                "u4": f"{v['u4']}/{v['n']}",
                "strict": f"{v['strict']}/{v['n']}",
                "total_divergences": v["divs"],
                "med_secs": round(float(np.median(v["secs"])), 2),
            }
            for k, v in conv.items()
        },
        "offsim": {
            fam: {m: _summarise(sc) for m, sc in methods.items()} for fam, methods in offsim.items()
        },
        "bias_aware_voi_offsim_above_median_err": f"{voi_hits}/{voi_total}",
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

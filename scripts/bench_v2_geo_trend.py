"""Controlled proper-scoring benchmark for v2 `geo_trend` and Causal Multiverse (D712).

Evaluates `baseline` (geo_trend=False), `geo_trend` (geo_trend=True), and `multiverse`
(PSIS-LOO stacked over baseline + geo_trend + long_carryover + smoother_baseline) on:
- Normal worlds (7 business models, fresh seeds, no-harm check)
- Sparring `RT` worlds (differential regional growth -20% to +30%/yr)
- Sparring `CE` worlds (regional competitor entry)

Scores every arm on strictly proper scoring rules (raw Winkler 90%, raw log-ROI CRPS),
raw 90% coverage, median |log error|, signed log bias, and convergence rate.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(ROOT / "bench" / "sparring"),
    str(ROOT / "bench" / "exam-dev"),
    str(ROOT / "bench" / "final-exam"),
    str(ROOT / "bench" / "offsim-accuracy"),
]

import exam_world as xw  # noqa: E402
import exam_worlds as ew  # noqa: E402
import sparring  # noqa: E402

from caliper.contracts import ChannelSpec, ModelSpec  # noqa: E402
from caliper.contracts.spec import SamplerSettings  # noqa: E402
from caliper.engines import MMMDataset  # noqa: E402
from caliper.engines.caliper_rust import CaliperRustEngine  # noqa: E402
from caliper.multiverse import (  # noqa: E402
    default_multiverse_specs,
    evaluate_roi_posterior,
    rank_experiments_by_disagreement,
    run_multiverse,
)
from caliper.spikein import run_spikein  # noqa: E402
from caliper_sim.worlds import NATIONAL_GEO_ID, simulate  # noqa: E402


def _simulate_weekly_and_truth(cfg):
    """Build weekly MMMDataset and finite-window counterfactual truth ROI from a WorldConfig."""
    base = simulate(cfg)
    n_weeks = cfg.n_days // 7
    days = 7 * n_weeks
    geos = [g.geo_id for g in cfg.geos]
    pop = np.array([float(g.population) for g in cfg.geos])
    share = pop / pop.sum()
    gi = {g: i for i, g in enumerate(geos)}

    m_cols = base.media.to_pydict()
    chans_tot: dict[str, float] = {}
    for d_val, c_val, s_val in zip(
        m_cols["date"], m_cols["channel_id"], m_cols["spend"], strict=True
    ):
        w_idx = (d_val - cfg.start_date).days // 7
        if 0 <= w_idx < n_weeks:
            chans_tot[c_val] = chans_tot.get(c_val, 0.0) + float(s_val)
    chans = sorted(c for c, tot in chans_tot.items() if tot > 0)
    ci = {c: j for j, c in enumerate(chans)}
    spend = np.zeros((len(geos), n_weeks, len(chans)))
    for d_val, g_val, c_val, s_val in zip(
        m_cols["date"], m_cols["geo_id"], m_cols["channel_id"], m_cols["spend"], strict=True
    ):
        w_idx = (d_val - cfg.start_date).days // 7
        if not (0 <= w_idx < n_weeks) or c_val not in ci:
            continue
        if g_val == NATIONAL_GEO_ID:
            spend[:, w_idx, ci[c_val]] += float(s_val) * share
        elif g_val in gi:
            spend[gi[g_val], w_idx, ci[c_val]] += float(s_val)

    k_cols = base.kpi.to_pydict()
    kpi = np.zeros((len(geos), n_weeks))
    for d_val, g_val, v_val in zip(k_cols["date"], k_cols["geo_id"], k_cols["value"], strict=True):
        w_idx = (d_val - cfg.start_date).days // 7
        if 0 <= w_idx < n_weeks and g_val in gi:
            kpi[gi[g_val], w_idx] += float(v_val)

    c_cols = base.controls.to_pydict()
    names: list[str] = []
    ctl = None
    if c_cols.get("date"):
        names = sorted(set(c_cols["control_name"]))
        ctl = np.zeros((len(geos), n_weeks, len(names)))
        cnt = np.zeros((len(geos), n_weeks, len(names)))
        ni = {n: j for j, n in enumerate(names)}
        for d_val, g_val, n_val, v_val in zip(
            c_cols["date"],
            c_cols["geo_id"],
            c_cols["control_name"],
            c_cols["value"],
            strict=True,
        ):
            w_idx = (d_val - cfg.start_date).days // 7
            if not (0 <= w_idx < n_weeks):
                continue
            j = ni[n_val]
            if g_val in gi:
                ctl[gi[g_val], w_idx, j] += float(v_val)
                cnt[gi[g_val], w_idx, j] += 1.0
            else:
                ctl[:, w_idx, j] += float(v_val)
                cnt[:, w_idx, j] += 1.0
        ctl = np.where(cnt > 0, ctl / np.maximum(cnt, 1.0), 0.0)

    rpk = xw.revenue_per_kpi(cfg)
    ds = MMMDataset(
        dates=[cfg.start_date + timedelta(days=7 * x) for x in range(n_weeks)],
        geos=geos,
        channels=chans,
        kpi=kpi,
        spend=spend,
        population=pop,
        controls=ctl,
        control_names=names,
        revenue_per_kpi=rpk,
        kpi_observed=np.ones((len(geos), n_weeks), dtype=bool),
    )
    # Finite-window counterfactual truth ROI: zero each channel over [0, days) with CRN.
    from caliper.contracts import Intervention

    f = 1.0 if rpk is None else float(rpk)
    y0_total = float(
        sum(
            float(v)
            for d_val, v in zip(k_cols["date"], k_cols["value"], strict=True)
            if 0 <= (d_val - cfg.start_date).days < days
        )
    )
    truth: dict[str, float] = {}
    for ch in chans:
        sp_ch = chans_tot.get(ch, 0.0)
        if sp_ch <= 0:
            continue
        iv = Intervention(
            channel_id=ch,
            geo_ids=geos,
            start_day=0,
            end_day=days,
            spend_multiplier=0.0,
        )
        cf = simulate(cfg, interventions=[iv])
        cf_cols = cf.kpi.to_pydict()
        y_cf_total = float(
            sum(
                float(v)
                for d_val, v in zip(cf_cols["date"], cf_cols["value"], strict=True)
                if 0 <= (d_val - cfg.start_date).days < days
            )
        )
        roi_val = ((y0_total - y_cf_total) * f) / sp_ch
        if roi_val > 0:
            truth[ch] = roi_val
    return ds, truth, rpk is None


def _base_spec(wk: MMMDataset, *, kpi_is_revenue: bool, seed: int = 1) -> ModelSpec:
    knots = max(2, len(wk.dates) // 4)
    return ModelSpec(
        kpi="revenue" if kpi_is_revenue else "conversions",
        kpi_is_revenue=kpi_is_revenue,
        time_grain="week",
        geo_level="region",
        channels=[ChannelSpec(name=c, spend_column=c) for c in wk.channels],
        controls=list(wk.control_names),
        seasonality="knots",
        knots=knots,
        geo_scale="kpi",
        sampler=SamplerSettings(
            chains=4,
            warmup=500,
            draws=500,
            seed=seed,
            target_accept=0.9,
        ),
    )


def _roi_draws_dict(spec: ModelSpec, fit) -> dict[str, np.ndarray]:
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
    models = ("dtc", "omnichannel", "saas", "mobile_app", "b2b")
    arms = ("N", "RT", "CE")

    results: dict[str, dict[str, list]] = {
        arm: {"baseline": [], "geo_trend": [], "multiverse": []} for arm in arms
    }
    conv = {arm: {"baseline": 0, "geo_trend": 0, "n": 0} for arm in arms}
    voi_hits = 0
    voi_total = 0

    first_dtc = None

    for bm_idx, bm in enumerate(models):
        w = ew.ExamWorld(
            part="core",
            family="caliper-sim",
            business_model=bm,
            profile="typical",
            variant="sampled",
            case=None,
            index=bm_idx,
            seed=71200 + bm_idx,
            draw=0,
        )
        base_cfg = w.config()
        for arm in arms:
            cfg = sparring.apply(base_cfg, arm)
            wk, truth, is_rev = _simulate_weekly_and_truth(cfg)
            spec_base = _base_spec(wk, kpi_is_revenue=is_rev, seed=712 + bm_idx)
            spec_trend = spec_base.model_copy(update={"geo_trend": True})

            fit_base = eng.fit(spec_base, wk, log_lik=True)
            fit_trend = eng.fit(spec_trend, wk, log_lik=True)

            if bm == "dtc" and arm == "N":
                first_dtc = (spec_base, wk, fit_base)

            s_base = evaluate_roi_posterior(_roi_draws_dict(spec_base, fit_base), truth)
            s_trend = evaluate_roi_posterior(_roi_draws_dict(spec_trend, fit_trend), truth)
            results[arm]["baseline"].extend(s_base)
            results[arm]["geo_trend"].extend(s_trend)
            conv[arm]["baseline"] += int(fit_base.diagnostics.converged)
            conv[arm]["geo_trend"] += int(fit_trend.diagnostics.converged)
            conv[arm]["n"] += 1

            if arm in ("N", "RT"):
                mv_specs = default_multiverse_specs(
                    spec_base, n_weeks=len(wk.dates), include_sceptical=False
                )
                mv = run_multiverse(
                    spec_base,
                    wk,
                    specs=mv_specs,
                    precomputed_fits={"baseline": fit_base, "geo_trend": fit_trend},
                    seed=712 + bm_idx,
                    engine=eng,
                )
                s_mv = evaluate_roi_posterior(mv.stacked_roi_draws, truth)
                results[arm]["multiverse"].extend(s_mv)

                ranked = rank_experiments_by_disagreement(mv)
                err_map = {s.channel: s.abs_log_err for s in s_base}
                if ranked and ranked[0].channel in err_map and len(err_map) >= 2:
                    voi_total += 1
                    if err_map[ranked[0].channel] >= float(np.median(list(err_map.values()))):
                        voi_hits += 1

            print(
                f"[{bm}/{arm}] base_winkler={np.mean([s.winkler for s in s_base]):.2f} "
                f"trend_winkler={np.mean([s.winkler for s in s_trend]):.2f} "
                f"base_err={np.median([s.abs_log_err for s in s_base]):.2f} "
                f"trend_err={np.median([s.abs_log_err for s in s_trend]):.2f}",
                flush=True,
            )

    assert first_dtc is not None
    dtc_spec, dtc_wk, dtc_fit = first_dtc
    base_medians = {
        ch.name: float(np.median(np.asarray(dtc_fit.draws["roi"], float)[..., i]))
        for i, ch in enumerate(dtc_spec.channels)
    }
    spike = run_spikein(
        dtc_spec, dtc_wk, baseline_roi_medians=base_medians, true_roi=2.0, seed=712, engine=eng
    )

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "arms": {
            arm: {method: _summarise(scores) for method, scores in methods.items() if scores}
            for arm, methods in results.items()
        },
        "convergence": conv,
        "bias_aware_voi_top_above_median_err": f"{voi_hits}/{voi_total}",
        "spikein_dtc": spike.to_dict(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

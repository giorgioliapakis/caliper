"""Reference fits of Google Meridian 2.1 on Modal, for Caliper's core-model oracles.

Reference-engine fits never run locally (AGENTS.md). This script fits Meridian
(google-meridian==2.1.0, Apache-2.0) on Modal for each dataset in
`oracles.core.datasets` and writes fixtures under `oracles/fixtures/core/`:

- `meridian_<name>.json`: reference metadata (version, backend, dtype, sampler
  settings, wall times) and Meridian's preprocessing scalars;
- `meridian_<name>.npz`: Meridian's preprocessed tensors (scaled KPI, media,
  controls, knot weights), full posterior draws of ROI, mROI, incremental
  outcome and the adstock/Hill parameters, thinned draws of every latent
  parameter, and Meridian's joint log density at those thinned draws.

Usage (from the repo root, as a module so `oracles` imports):

    modal run -m oracles.core.modal_meridian_reference --names syn_small --smoke
    modal run -m oracles.core.modal_meridian_reference           # all parity datasets
    modal run -m oracles.core.modal_meridian_reference --bench   # benchmark timings (CPU)
    modal run -m oracles.core.modal_meridian_reference --bench --gpu   # on a T4

Smoke runs write nothing. Spend is logged by hand in PROGRESS.md ("Spend").
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIXTURES = ROOT / "oracles" / "fixtures" / "core"

MERIDIAN_VERSION = "2.1.0"
N_CHAINS = 4
N_ADAPT = 1000
N_BURNIN = 500
N_KEEP = 1000
THIN = 8  # thinning for the full latent-parameter draws
CPU = 8.0

LATENTS = (
    "knot_values",
    "sigma",
    "tau_g_excl_baseline",
    "alpha_m",
    "ec_m",
    "eta_m",
    "slope_m",
    "beta_gm_dev",
    "roi_m",
    "gamma_c",
    "xi_c",
    "gamma_gc_dev",
)
DERIVED = ("beta_m", "beta_gm", "tau_g", "mu_t", "gamma_gc")


def _image(gpu: bool) -> modal.Image:
    pkg = (
        f"google-meridian[and-cuda]=={MERIDIAN_VERSION}"
        if gpu
        else f"google-meridian=={MERIDIAN_VERSION}"
    )
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(pkg)
        .env({"MERIDIAN_BACKEND": "jax"})
        .add_local_python_source("oracles")
        .add_local_file(FIXTURES / "geo_media.csv", "/root/oracles/fixtures/core/geo_media.csv")
    )


app = modal.App("caliper-core-meridian-reference")
cpu_image = _image(gpu=False)
gpu_image = _image(gpu=True)


def _build(d):
    """Meridian InputData + Meridian model for a Caliper oracle dataset."""
    import numpy as np
    import pandas as pd
    from meridian.data import nd_array_input_data_builder as ndb
    from meridian.model import model, spec

    g, t, m, c = d.shape
    times = pd.date_range("2021-01-04", periods=t, freq="7D").strftime("%Y-%m-%d").tolist()
    rpk = d.revenue_per_kpi is not None
    b = ndb.NDArrayInputDataBuilder(kpi_type="non_revenue" if rpk else "revenue")
    b.time_coords = times
    b.media_time_coords = times
    b.geos = [f"geo{i}" for i in range(g)]
    b = b.with_kpi(np.asarray(d.kpi)).with_population(np.asarray(d.population))
    if c:
        b = b.with_controls(np.asarray(d.controls), control_names=[f"control{i}" for i in range(c)])
    if rpk:
        b = b.with_revenue_per_kpi(np.asarray(d.revenue_per_kpi))
    b = b.with_media(
        np.asarray(d.media), np.asarray(d.spend), media_channels=[f"ch{i}" for i in range(m)]
    )
    data = b.build()
    kwargs = dict(d.meridian)
    if d.roi_prior is not None:
        from meridian import backend, constants
        from meridian.model import prior_distribution

        mu = np.array([p[0] for p in d.roi_prior])
        sigma = np.array([p[1] for p in d.roi_prior])
        kwargs["prior"] = prior_distribution.PriorDistribution(
            roi_m=backend.tfd.LogNormal(mu, sigma, name=constants.ROI_M)
        )
    if d.roi_calibration_period is not None:
        kwargs["roi_calibration_period"] = np.asarray(d.roi_calibration_period, dtype=bool)
    mmm = model.Meridian(input_data=data, model_spec=spec.ModelSpec(**kwargs))
    return mmm


def _np(x):
    import numpy as np

    return None if x is None else np.asarray(x)


def _fit(name: str, smoke: bool, bench: bool, device: str) -> bytes:
    import jax
    import meridian
    import numpy as np
    from meridian.analysis import analyzer

    from oracles.core.datasets import any_by_name

    d = any_by_name(name)
    n_adapt, n_burnin, n_keep = (50, 20, 50) if smoke else (N_ADAPT, N_BURNIN, N_KEEP)
    out: dict = {}
    meta: dict = {
        "dataset": name,
        "shape": list(d.shape),
        "note": d.note,
        "meridian_spec": d.meridian,
        "roi_prior": d.roi_prior,
        "roi_calibration_period": None
        if d.roi_calibration_period is None
        else np.asarray(d.roi_calibration_period).astype(int).tolist(),
        "meridian_version": meridian.__version__,
        "jax_version": jax.__version__,
        "jax_x64": bool(jax.config.jax_enable_x64),
        "device": device,
        "jax_devices": [str(x) for x in jax.devices()],
        "sampler": {
            "n_chains": N_CHAINS,
            "n_adapt": n_adapt,
            "n_burnin": n_burnin,
            "n_keep": n_keep,
            "seed": 1,
        },
    }

    t0 = time.perf_counter()
    mmm = _build(d)
    meta["build_seconds"] = time.perf_counter() - t0
    ctx = mmm.model_context
    meta["dtype"] = str(np.asarray(ctx.kpi_scaled).dtype)

    t0 = time.perf_counter()
    mmm.sample_posterior(
        n_chains=N_CHAINS, n_adapt=n_adapt, n_burnin=n_burnin, n_keep=n_keep, seed=1
    )
    meta["sample_seconds"] = time.perf_counter() - t0
    post = mmm.inference_data.posterior

    ss = mmm.inference_data.sample_stats
    for k in ("diverging", "tree_depth", "n_steps", "step_size", "target_log_prob"):
        if k in ss:
            out[f"stats_{k}"] = np.asarray(ss[k])

    t0 = time.perf_counter()
    an = analyzer.Analyzer(mmm)
    out["roi"] = np.asarray(an.roi())
    out["mroi"] = np.asarray(an.marginal_roi(incremental_increase=0.01))
    out["incremental_outcome"] = np.asarray(an.incremental_outcome())
    meta["analyze_seconds"] = time.perf_counter() - t0
    for k in ("alpha_m", "ec_m", "eta_m", "roi_m", "beta_m"):
        out[k] = np.asarray(post[k])

    if bench:
        try:
            import arviz as az

            s = az.summary(mmm.inference_data, var_names=["roi_m", "alpha_m", "ec_m"])
            meta["ess_bulk_min"] = float(s["ess_bulk"].min())
            meta["rhat_max"] = float(s["r_hat"].max())
        except Exception as e:  # noqa: BLE001
            meta["summary_error"] = repr(e)
    else:
        # Preprocessing (to check Caliper's transformers exactly).
        out["kpi_scaled"] = _np(ctx.kpi_scaled)
        out["media_scaled"] = _np(ctx.media_tensors.media_scaled)
        out["controls_scaled"] = _np(ctx.controls_scaled)
        out["knot_weights"] = _np(ctx.knot_info.weights)
        out["knot_locations"] = _np(ctx.knot_info.knot_locations)
        out["total_outcome"] = _np(ctx.total_outcome)
        out["prior_denominator"] = _np(ctx.media_tensors.prior_denominator)
        kt = ctx.kpi_transformer
        meta["baseline_geo_idx"] = int(ctx.baseline_geo_idx)
        meta["kpi_population_scaled_mean"] = float(np.asarray(kt.population_scaled_mean))
        meta["kpi_population_scaled_stdev"] = float(np.asarray(kt.population_scaled_stdev))
        mt = ctx.media_tensors.media_transformer
        out["media_population_scaled_median"] = _np(mt.population_scaled_median_m)

        # Thinned latent and derived draws.
        meta["posterior_vars"] = sorted(post.data_vars)
        for k in LATENTS + DERIVED:
            if k in post:
                out[f"draw_{k}"] = np.asarray(post[k])[:, ::THIN]
        # Meridian does not save the non-centred deviations or
        # tau_g_excl_baseline (constants.UNSAVED_PARAMETERS); recover them
        # from the saved deterministics they define.
        if "draw_tau_g_excl_baseline" not in out and "draw_tau_g" in out:
            out["draw_tau_g_excl_baseline"] = np.delete(
                out["draw_tau_g"], meta["baseline_geo_idx"], axis=-1
            )
        if "draw_beta_gm_dev" not in out and "draw_beta_gm" in out:
            eta = out["draw_eta_m"][:, :, None, :]
            bm = out["draw_beta_m"][:, :, None, :]
            if d.meridian.get("media_effects_dist", "log_normal") == "log_normal":
                out["draw_beta_gm_dev"] = (np.log(out["draw_beta_gm"]) - bm) / eta
            else:
                out["draw_beta_gm_dev"] = (out["draw_beta_gm"] - bm) / eta
        if "draw_gamma_gc_dev" not in out and "draw_gamma_gc" in out:
            out["draw_gamma_gc_dev"] = (
                out["draw_gamma_gc"] - out["draw_gamma_c"][:, :, None, :]
            ) / out["draw_xi_c"][:, :, None, :]
        meta["reconstructed"] = ["tau_g_excl_baseline", "beta_gm_dev", "gamma_gc_dev"]

        # Meridian's joint log density at the thinned draws: the sampling
        # graph pinned to y (stochastic nodes only, no Jacobian).
        try:
            jd = mmm.posterior_sampler_callable._get_joint_dist_sampling()
            n_ch, n_dr = out["draw_alpha_m"].shape[:2]
            present = [k for k in LATENTS if f"draw_{k}" in out]
            meta["log_prob_params"] = present
            meta["joint_dist_names"] = list(jd.distribution._flat_resolve_names())

            def one(par):
                return jd.log_prob(par)

            try:
                f = jax.jit(one)
            except Exception:  # noqa: BLE001
                f = one
            lp = np.full((n_ch, n_dr), np.nan)
            for i in range(n_ch):
                for j in range(n_dr):
                    par = {k: out[f"draw_{k}"][i, j] for k in present}
                    if "slope_m" not in par:
                        par["slope_m"] = np.ones(d.shape[2])
                    lp[i, j] = float(np.asarray(f(par)))
            out["log_prob"] = lp
        except Exception as e:  # noqa: BLE001
            import traceback

            meta["log_prob_error"] = repr(e) + "\n" + traceback.format_exc()[-3000:]

    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: v for k, v in out.items() if v is not None})
    return json.dumps(meta).encode() + b"\n<<NPZ>>\n" + buf.getvalue()


@app.function(image=cpu_image, cpu=CPU, memory=16384, timeout=3 * 3600)
def fit_cpu(name: str, smoke: bool = False, bench: bool = False) -> bytes:
    return _fit(name, smoke, bench, "cpu")


@app.function(image=gpu_image, gpu="T4", cpu=4.0, memory=16384, timeout=3 * 3600)
def fit_t4(name: str, smoke: bool = False, bench: bool = False) -> bytes:
    return _fit(name, smoke, bench, "t4")


def _split(blob: bytes) -> tuple[dict, bytes]:
    head, npz = blob.split(b"\n<<NPZ>>\n", 1)
    return json.loads(head), npz


@app.local_entrypoint()
def main(
    names: str = "",
    smoke: bool = False,
    bench: bool = False,
    gpu: bool = False,
    calibration: bool = False,
):
    from oracles.core.datasets import bench_datasets, calibration_datasets, parity_datasets

    pool = (
        bench_datasets() if bench else calibration_datasets() if calibration else parity_datasets()
    )
    chosen = names.split(",") if names else [d.name for d in pool]
    fn = fit_t4 if gpu else fit_cpu
    FIXTURES.mkdir(parents=True, exist_ok=True)
    bench_log = FIXTURES / "meridian_bench.json"
    timings = json.loads(bench_log.read_text()) if bench_log.exists() else {}
    for name, blob in zip(
        chosen, fn.map(chosen, kwargs={"smoke": smoke, "bench": bench}), strict=True
    ):
        meta, npz = _split(blob)
        print(
            json.dumps(
                {
                    k: meta[k]
                    for k in meta
                    if k.endswith("seconds")
                    or k.endswith("error")
                    or k
                    in (
                        "dtype",
                        "jax_x64",
                        "device",
                        "ess_bulk_min",
                        "rhat_max",
                        "posterior_vars",
                        "joint_dist_names",
                    )
                }
            )
        )
        if smoke:
            continue
        if bench:
            timings[f"{name}:{meta['device']}"] = meta
            bench_log.write_text(json.dumps(timings, indent=1, sort_keys=True))
            continue
        ref = {
            "reference": {"name": "google-meridian", "version": meta["meridian_version"]},
            "inputs": {"dataset": name, "shape": meta["shape"], "sampler": meta["sampler"]},
            "outputs": meta,
        }
        (FIXTURES / f"meridian_{name}.json").write_text(json.dumps(ref, indent=1))
        (FIXTURES / f"meridian_{name}.npz").write_bytes(npz)
        print(f"wrote meridian_{name}.json/.npz")

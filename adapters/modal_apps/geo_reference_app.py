"""Modal app: meridian-geox 1.0.1 (JAX, CPU) design + readout on given panels.

Used by `oracles/geo/coverage_reference.py` to measure the reference's own
interval coverage on simulated A/A worlds (DECISIONS D98). The worlds are
simulated locally (they need the Caliper engine); each call gets one world's
design-period and full panels in meridian-geox's layout and returns the
readout's lift estimate and interval.

Ephemeral (`app.run()`), like the other reference apps. The image pins the
versions the local oracle environment uses.
"""

from __future__ import annotations

import modal

app = modal.App("caliper-geo-reference")

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "meridian-geox==1.0.1",
    "jax==0.11.2",
    "jaxlib==0.11.2",
    "numpy==2.4.6",
    "pandas==3.0.6",
    "scipy==1.18.1",
    "jaxkd==0.1.2",
    "tslearn==0.9.0",
    "pyarrow==26.0.0",
)


def run_aa(pre_parquet: bytes, full_parquet: bytes, params: dict) -> dict:
    """Design on `pre`, read out `full` over the test window (A/A: truth 0)."""
    import datetime as dt
    import io
    import logging
    import warnings

    import jax
    import pandas as pd

    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    jax.config.update("jax_enable_x64", bool(params.get("x64", False)))
    from meridian_geox import analysis, api, design

    pre = pd.read_parquet(io.BytesIO(pre_parquet))
    full = pd.read_parquet(io.BytesIO(full_parquet))
    cfg = api.DesignConfig(
        experiment_duration=dt.timedelta(days=params["test_days"]),
        experiment_types=api.ExperimentType.HOLDBACK,
        cost_per_incremental_conversion=1.0,
        n_candidates=params["n_candidates"],
        design_output_count=params["design_rank"],
        min_r2=params["min_r2"],
        seed=params["seed"],
    )
    cons = api.Constraints(max_conversions_percent=0.3)
    ds = design.run_design(pre, cfg, cons)
    ids = list(dict.fromkeys(ds.design_metrics["design_id"].astype(str)))
    if len(ids) < params["design_rank"]:
        return {"seed": params["seed"], "ok": False}
    best = ds.designs[ids[params["design_rank"] - 1]]
    acfg = api.AnalysisConfig(
        design=best,
        analysis_start_date=pd.Timestamp(params["start"]),
        analysis_end_date=pd.Timestamp(params["end"]),
        n_placebo_candidates=params["n_placebo_candidates"],
    )
    res = analysis.analyze(full, acfg)
    lift = res.results["cell_1"].lift
    return {
        "seed": params["seed"],
        "ok": True,
        "estimate": float(lift.point_estimate),
        "ci_low": float(lift.lower_bound),
        "ci_high": float(lift.upper_bound),
    }


@app.function(image=image, cpu=2, memory=4096, timeout=900)
def aa_trial(pre_parquet: bytes, full_parquet: bytes, params: dict) -> dict:
    return run_aa(pre_parquet, full_parquet, params)

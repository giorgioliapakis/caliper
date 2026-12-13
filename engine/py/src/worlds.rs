//! `caliper_worlds` bindings. Columns cross as numpy arrays that take ownership
//! of the Rust buffers (no copy); `caliper_sim.worlds` wraps them as Arrow.

use caliper_worlds::blocks::{Adstock, Saturation};
use caliper_worlds::config::{WorldAdstock, WorldSaturation};
use caliper_worlds::{Intervention, WorldConfig, sha256_hex, simulate_with_hash};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{Dict, F64In, f64_array, value_error};

/// Generate a world from `WorldConfig` JSON and a JSON list of interventions.
///
/// Pass `WorldConfig.canonical_json()`: `truth.world_hash` is the sha256 of the
/// exact config string, which then equals `WorldConfig.world_hash()`.
/// Returns `{tables: {name: {column: ndarray}}, geo_ids, media_geo_ids,
/// channel_ids, control_names, stage_names, start_epoch_day, truth_json,
/// warnings}`. `stages` and `platform` are empty for world version 1.
/// Day and id columns are int32/uint32 codes into the id lists.
#[pyfunction]
pub fn simulate_world<'py>(
    py: Python<'py>,
    config_json: &str,
    interventions_json: &str,
) -> PyResult<Dict<'py>> {
    let config: WorldConfig = serde_json::from_str(config_json).map_err(value_error)?;
    let interventions: Vec<Intervention> =
        serde_json::from_str(interventions_json).map_err(value_error)?;
    let hash = sha256_hex(config_json);
    let out = py
        .detach(|| simulate_with_hash(&config, &interventions, hash))
        .map_err(value_error)?;

    let i32s = |v: Vec<i32>| -> Bound<'py, PyArray1<i32>> { v.into_pyarray(py) };
    let u32s = |v: Vec<u32>| -> Bound<'py, PyArray1<u32>> { v.into_pyarray(py) };

    let media = PyDict::new(py);
    media.set_item("day", i32s(out.media.day))?;
    media.set_item("geo", u32s(out.media.geo))?;
    media.set_item("channel", u32s(out.media.channel))?;
    media.set_item("spend", f64_array(py, out.media.spend))?;
    media.set_item("impressions", f64_array(py, out.media.impressions))?;
    media.set_item("clicks", f64_array(py, out.media.clicks))?;

    let kpi = PyDict::new(py);
    kpi.set_item("day", i32s(out.kpi.day))?;
    kpi.set_item("geo", u32s(out.kpi.geo))?;
    kpi.set_item("value", f64_array(py, out.kpi.value))?;
    kpi.set_item("true_value", f64_array(py, out.kpi.true_value))?;
    kpi.set_item("baseline", f64_array(py, out.kpi.baseline))?;

    let contributions = PyDict::new(py);
    contributions.set_item("day", i32s(out.contributions.day))?;
    contributions.set_item("geo", u32s(out.contributions.geo))?;
    contributions.set_item("channel", u32s(out.contributions.channel))?;
    contributions.set_item("value", f64_array(py, out.contributions.value))?;

    let controls = PyDict::new(py);
    controls.set_item("day", i32s(out.controls.day))?;
    controls.set_item("geo", u32s(out.controls.geo))?;
    controls.set_item("control", u32s(out.controls.control))?;
    controls.set_item("value", f64_array(py, out.controls.value))?;

    let stages = PyDict::new(py);
    stages.set_item("day", i32s(out.stages.day))?;
    stages.set_item("geo", u32s(out.stages.geo))?;
    stages.set_item("stage", u32s(out.stages.stage))?;
    stages.set_item("value", f64_array(py, out.stages.value))?;
    stages.set_item("true_value", f64_array(py, out.stages.true_value))?;
    stages.set_item("baseline", f64_array(py, out.stages.baseline))?;
    let observed: Vec<u8> = out.stages.observed.iter().map(|b| u8::from(*b)).collect();
    stages.set_item("observed", observed.into_pyarray(py))?;

    let platform = PyDict::new(py);
    platform.set_item("day", i32s(out.platform.day))?;
    platform.set_item("geo", u32s(out.platform.geo))?;
    platform.set_item("channel", u32s(out.platform.channel))?;
    platform.set_item("reported", f64_array(py, out.platform.reported))?;
    platform.set_item(
        "true_incremental",
        f64_array(py, out.platform.true_incremental),
    )?;

    let tables = PyDict::new(py);
    tables.set_item("media", media)?;
    tables.set_item("kpi", kpi)?;
    tables.set_item("contributions", contributions)?;
    tables.set_item("controls", controls)?;
    tables.set_item("stages", stages)?;
    tables.set_item("platform", platform)?;

    let result = PyDict::new(py);
    result.set_item("tables", tables)?;
    result.set_item("geo_ids", out.geo_ids)?;
    result.set_item("media_geo_ids", out.media_geo_ids)?;
    result.set_item("channel_ids", out.channel_ids)?;
    result.set_item("control_names", out.control_names)?;
    result.set_item("stage_names", out.stage_names)?;
    result.set_item("start_epoch_day", out.start_epoch_day)?;
    result.set_item(
        "truth_json",
        serde_json::to_string(&out.truth).map_err(value_error)?,
    )?;
    result.set_item("warnings", out.warnings)?;
    Ok(result)
}

/// Apply a `WorldAdstock` (JSON) to a series. Weights are normalised.
#[pyfunction]
pub fn world_adstock<'py>(
    py: Python<'py>,
    x: F64In<'py>,
    adstock_json: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cfg: WorldAdstock = serde_json::from_str(adstock_json).map_err(value_error)?;
    let ad = Adstock::from_config(&cfg).map_err(value_error)?;
    let x = x.as_slice().map_err(value_error)?;
    Ok(f64_array(py, ad.transform(x)))
}

/// Apply a `WorldSaturation` (JSON) to adstocked exposure `a` the way the
/// generator does: `xi * f(a / xi)`. `xi` defaults to the mean of `a`; pass
/// `xi=1` to read curve parameters in absolute units.
#[pyfunction]
#[pyo3(signature = (a, saturation_json, xi=None))]
pub fn world_saturation<'py>(
    py: Python<'py>,
    a: F64In<'py>,
    saturation_json: &str,
    xi: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cfg: WorldSaturation = serde_json::from_str(saturation_json).map_err(value_error)?;
    let sat = Saturation::from_config(&cfg).map_err(value_error)?;
    let a = a.as_slice().map_err(value_error)?;
    let xi = xi.unwrap_or_else(|| a.iter().sum::<f64>() / a.len().max(1) as f64);
    if xi.is_nan() || xi <= 0.0 {
        return Err(value_error("xi must be > 0"));
    }
    let rel: Vec<f64> = a.iter().map(|v| v / xi).collect();
    let curve = sat.resolve(&rel);
    Ok(f64_array(
        py,
        rel.iter().map(|r| xi * curve.eval(*r)).collect(),
    ))
}

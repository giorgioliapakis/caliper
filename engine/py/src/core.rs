//! Python bindings for `caliper-core` (the Meridian-equivalent MMM).
//!
//! Arrays follow Meridian's shapes: `kpi` (G, T), `population` (G,),
//! `media` and `spend` (G, T, M), `controls` (G, T, C), `revenue_per_kpi`
//! (G, T) and `holdout` (G, T, non-zero = held out). `config_json` is a
//! `caliper_core::ModelConfig`; `spec_json` for `fit_mmm` is
//! `{"model": ModelConfig, "sampler": SamplerConfig}`. Heavy work runs
//! without the GIL.

use caliper_core::{
    CoreError, MeridianModel, MmmInput, ModelConfig, SamplerConfig, fit, generated_quantities,
};
use numpy::{AllowTypeChange, PyArray1, PyArrayLikeDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::Deserialize;

type Arr<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;

fn to_err(e: CoreError) -> PyErr {
    match e {
        CoreError::Unsupported(m) => PyNotImplementedError::new_err(m),
        CoreError::Invalid(m) => PyValueError::new_err(m),
        CoreError::Sampler(m) => PyRuntimeError::new_err(m),
    }
}

fn flat(x: &Arr<'_>) -> Vec<f64> {
    let v = x.as_array();
    match v.as_slice() {
        Some(s) => s.to_vec(),
        None => v.iter().copied().collect(),
    }
}

fn shape_err(name: &str, got: &[usize], want: &str) -> PyErr {
    PyValueError::new_err(format!("{name} has shape {got:?}, expected {want}"))
}

#[allow(clippy::too_many_arguments)]
fn build_input(
    kpi: &Arr<'_>,
    population: &Arr<'_>,
    media: &Arr<'_>,
    spend: &Arr<'_>,
    controls: Option<&Arr<'_>>,
    revenue_per_kpi: Option<&Arr<'_>>,
    holdout: Option<&Arr<'_>>,
    kpi_observed: Option<&Arr<'_>>,
) -> PyResult<MmmInput> {
    let ks = kpi.shape();
    if ks.len() != 2 {
        return Err(shape_err("kpi", ks, "(G, T)"));
    }
    let (g, t) = (ks[0], ks[1]);
    let ms = media.shape();
    if ms.len() != 3 || ms[0] != g || ms[1] != t {
        return Err(shape_err("media", ms, "(G, T, M)"));
    }
    let m = ms[2];
    if spend.shape() != ms {
        return Err(shape_err("spend", spend.shape(), "the shape of media"));
    }
    if population.shape() != [g] {
        return Err(shape_err("population", population.shape(), "(G,)"));
    }
    let (c, controls) = match controls {
        Some(x) => {
            let cs = x.shape();
            if cs.len() != 3 || cs[0] != g || cs[1] != t {
                return Err(shape_err("controls", cs, "(G, T, C)"));
            }
            (cs[2], flat(x))
        }
        None => (0, Vec::new()),
    };
    let gt = |name: &str, x: &Arr<'_>| -> PyResult<Vec<f64>> {
        if x.shape() != [g, t] {
            return Err(shape_err(name, x.shape(), "(G, T)"));
        }
        Ok(flat(x))
    };
    let revenue_per_kpi = revenue_per_kpi
        .map(|x| gt("revenue_per_kpi", x))
        .transpose()?;
    let holdout = holdout
        .map(|x| gt("holdout", x).map(|v| v.iter().map(|&h| h != 0.0).collect()))
        .transpose()?;
    let kpi_observed = kpi_observed
        .map(|x| gt("kpi_observed", x).map(|v| v.iter().map(|&k| k != 0.0).collect()))
        .transpose()?;
    Ok(MmmInput {
        n_geos: g,
        n_times: t,
        n_channels: m,
        n_controls: c,
        kpi: flat(kpi),
        population: flat(population),
        media: flat(media),
        spend: flat(spend),
        controls,
        revenue_per_kpi,
        holdout,
        kpi_observed,
    })
}

fn parse_config(config_json: &str) -> PyResult<ModelConfig> {
    ModelConfig::from_json(config_json)
        .map_err(|e| PyValueError::new_err(format!("bad model config: {e}")))
}

fn arr<'py>(py: Python<'py>, v: Vec<f64>, shape: Vec<usize>) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape(shape)?.into_any())
}

fn mask(v: &[bool]) -> Vec<f64> {
    v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()
}

/// Rows of a 2-D (N, dim) array.
fn rows(x: &Arr<'_>, dim: usize, name: &str) -> PyResult<(Vec<f64>, usize)> {
    let s = x.shape();
    if s.len() != 2 || s[1] != dim {
        return Err(shape_err(name, s, &format!("(N, {dim})")));
    }
    Ok((flat(x), s[0]))
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct FitSpec {
    model: ModelConfig,
    sampler: SamplerConfig,
    /// Also return each draw's pointwise log-likelihood (chain, draw, G, T).
    log_lik: bool,
}

/// Fit the model with NUTS. Returns a dict of numpy arrays shaped (chain, draw, ...).
/// With `"log_lik": true` in the spec it also returns `log_lik` (chain, draw,
/// G, T; NaN where the KPI is unobserved), `log_lik_observed` (G, T; 1 where
/// the cell is in the likelihood) and `kpi_known` (G, T).
#[pyfunction]
#[pyo3(signature = (spec_json, kpi, population, media, spend, controls=None, revenue_per_kpi=None, holdout=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn fit_mmm<'py>(
    py: Python<'py>,
    spec_json: &str,
    kpi: Arr<'py>,
    population: Arr<'py>,
    media: Arr<'py>,
    spend: Arr<'py>,
    controls: Option<Arr<'py>>,
    revenue_per_kpi: Option<Arr<'py>>,
    holdout: Option<Arr<'py>>,
    kpi_observed: Option<Arr<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let spec: FitSpec = serde_json::from_str(spec_json)
        .map_err(|e| PyValueError::new_err(format!("bad fit spec: {e}")))?;
    let input = build_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        holdout.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let model = MeridianModel::new(&input, spec.model).map_err(to_err)?;
    let sampler = spec.sampler;
    let want_ll = spec.log_lik;
    let (res, ll) = py
        .detach(|| {
            let res = fit(&model, &sampler)?;
            let ll =
                want_ll.then(|| model.pointwise_log_lik_draws(&res.params, res.chains * res.draws));
            Ok::<_, CoreError>((res, ll))
        })
        .map_err(to_err)?;

    let (ch, dr) = (res.chains, res.draws);
    let (g, m) = (input.n_geos, input.n_channels);
    let dim = res.param_names.len();
    let out = PyDict::new(py);
    if let Some(ll) = ll {
        let t = input.n_times;
        out.set_item("log_lik", arr(py, ll, vec![ch, dr, g, t])?)?;
        let d = &*model.data;
        out.set_item("log_lik_observed", arr(py, mask(&d.observed), vec![g, t])?)?;
        out.set_item("kpi_known", arr(py, mask(&d.kpi_known), vec![g, t])?)?;
    }
    out.set_item("param_names", res.param_names.clone())?;
    out.set_item("params", arr(py, res.params, vec![ch, dr, dim])?)?;
    if !res.unconstrained.is_empty() {
        out.set_item(
            "unconstrained",
            arr(py, res.unconstrained, vec![ch, dr, dim])?,
        )?;
    }
    if !res.divergence_chains.is_empty() {
        let nd = res.divergence_chains.len();
        out.set_item(
            "divergence_points",
            arr(py, res.divergence_points.clone(), vec![nd, dim])?,
        )?;
        out.set_item("divergence_chains", res.divergence_chains.clone())?;
    }
    let q = &res.quantities;
    let gather = |f: &dyn Fn(&caliper_core::DrawQuantities) -> &Vec<f64>| -> Vec<f64> {
        q.iter().flat_map(|d| f(d).iter().copied()).collect()
    };
    out.set_item("roi", arr(py, gather(&|d| &d.roi), vec![ch, dr, m])?)?;
    out.set_item("mroi", arr(py, gather(&|d| &d.mroi), vec![ch, dr, m])?)?;
    out.set_item(
        "incremental_outcome",
        arr(py, gather(&|d| &d.incremental_outcome), vec![ch, dr, m])?,
    )?;
    out.set_item("beta_m", arr(py, gather(&|d| &d.beta_m), vec![ch, dr, m])?)?;
    out.set_item(
        "beta_gm",
        arr(py, gather(&|d| &d.beta_gm), vec![ch, dr, g, m])?,
    )?;
    out.set_item("tau_g", arr(py, gather(&|d| &d.tau_g), vec![ch, dr, g])?)?;
    out.set_item(
        "cp_latest_mult",
        arr(py, gather(&|d| &d.cp_latest_mult), vec![ch, dr, m])?,
    )?;
    let st = res.stats;
    let to_f = |v: &[u64]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
    out.set_item(
        "diverging",
        PyArray1::from_vec(py, st.diverging).reshape(vec![ch, dr])?,
    )?;
    out.set_item("depth", arr(py, to_f(&st.depth), vec![ch, dr])?)?;
    out.set_item("n_steps", arr(py, to_f(&st.n_steps), vec![ch, dr])?)?;
    out.set_item("energy", arr(py, st.energy, vec![ch, dr])?)?;
    out.set_item("lp", arr(py, st.logp, vec![ch, dr])?)?;
    out.set_item("step_size", arr(py, st.step_size, vec![ch, dr])?)?;
    out.set_item("n_gradients", res.n_gradients)?;
    out.set_item("chain_seconds", res.chain_seconds)?;
    out.set_item("wall_seconds", res.wall_seconds)?;
    Ok(out)
}

/// The prepared (scaled) data and parameter layout, for oracles.
#[pyfunction]
#[pyo3(signature = (config_json, kpi, population, media, spend, controls=None, revenue_per_kpi=None, holdout=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn prepare<'py>(
    py: Python<'py>,
    config_json: &str,
    kpi: Arr<'py>,
    population: Arr<'py>,
    media: Arr<'py>,
    spend: Arr<'py>,
    controls: Option<Arr<'py>>,
    revenue_per_kpi: Option<Arr<'py>>,
    holdout: Option<Arr<'py>>,
    kpi_observed: Option<Arr<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let input = build_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        holdout.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let model = MeridianModel::new(&input, parse_config(config_json)?).map_err(to_err)?;
    let d = &*model.data;
    let (g, t, m, c) = (d.n_geos, d.n_times, d.n_channels, d.n_controls);
    let out = PyDict::new(py);
    out.set_item("n_geos", g)?;
    out.set_item("n_times", t)?;
    out.set_item("n_channels", m)?;
    out.set_item("n_controls", c)?;
    out.set_item("kpi_scaled", arr(py, d.kpi_scaled.clone(), vec![g, t])?)?;
    out.set_item("kpi_pop_mean", d.kpi_pop_mean)?;
    out.set_item("kpi_pop_std", d.kpi_pop_std)?;
    out.set_item("outcome_scale", arr(py, d.outcome_scale.clone(), vec![g])?)?;
    out.set_item(
        "media_scaled",
        arr(py, d.media_scaled.clone(), vec![g, m, t])?,
    )?;
    out.set_item("media_median", arr(py, d.media_median.clone(), vec![m])?)?;
    out.set_item(
        "controls_scaled",
        arr(py, d.controls_scaled.clone(), vec![g, c, t])?,
    )?;
    out.set_item(
        "revenue_per_kpi",
        arr(py, d.revenue_per_kpi.clone(), vec![g, t])?,
    )?;
    out.set_item("spend_total", arr(py, d.spend_total.clone(), vec![m])?)?;
    out.set_item(
        "roi_denominator",
        arr(py, d.roi_denominator.clone(), vec![m])?,
    )?;
    out.set_item("calibrated", d.calibrated.clone())?;
    // (G, M, T) media with each channel's calibration period zeroed (media itself
    // for a channel with no calibration period).
    let cf = if d.media_scaled_cf.is_empty() {
        vec![0.0; g * m * t]
    } else {
        d.media_scaled_cf.clone()
    };
    out.set_item("media_scaled_cf", arr(py, cf, vec![g, m, t])?)?;
    out.set_item("total_outcome", d.total_outcome)?;
    // Count likelihoods: the raw counts (zeros where unobserved); empty otherwise.
    let counts = if d.kpi_count.is_empty() {
        vec![0.0; g * t]
    } else {
        d.kpi_count.clone()
    };
    out.set_item("kpi_count", arr(py, counts, vec![g, t])?)?;
    out.set_item("population", arr(py, d.population.clone(), vec![g])?)?;
    out.set_item("observed", arr(py, mask(&d.observed), vec![g, t])?)?;
    out.set_item("kpi_observed", arr(py, mask(&d.kpi_known), vec![g, t])?)?;
    out.set_item("n_knots", d.knots.n_knots)?;
    out.set_item("knot_locations", d.knots.locations.clone())?;
    out.set_item(
        "knot_weights",
        arr(py, d.knots.dense_weights(), vec![d.knots.n_knots, t])?,
    )?;
    out.set_item("baseline_geo", d.baseline_geo)?;
    out.set_item("window", d.window)?;
    out.set_item("slope", (*model.slope).clone())?;
    out.set_item("dim", model.dim())?;
    out.set_item("param_names", model.layout.names.clone())?;
    Ok(out)
}

/// Log density and gradient at each row of unconstrained `theta` (N, dim).
#[pyfunction]
#[pyo3(signature = (config_json, theta, kpi, population, media, spend, controls=None, revenue_per_kpi=None, holdout=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn logp_grad<'py>(
    py: Python<'py>,
    config_json: &str,
    theta: Arr<'py>,
    kpi: Arr<'py>,
    population: Arr<'py>,
    media: Arr<'py>,
    spend: Arr<'py>,
    controls: Option<Arr<'py>>,
    revenue_per_kpi: Option<Arr<'py>>,
    holdout: Option<Arr<'py>>,
    kpi_observed: Option<Arr<'py>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let input = build_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        holdout.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let mut model = MeridianModel::new(&input, parse_config(config_json)?).map_err(to_err)?;
    let dim = model.dim();
    let (th, n) = rows(&theta, dim, "theta")?;
    let (lp, gr) = py.detach(|| {
        let mut lp = Vec::with_capacity(n);
        let mut gr = vec![0.0; n * dim];
        for i in 0..n {
            lp.push(model.logp_grad(&th[i * dim..(i + 1) * dim], &mut gr[i * dim..(i + 1) * dim]));
        }
        (lp, gr)
    });
    Ok((arr(py, lp, vec![n])?, arr(py, gr, vec![n, dim])?))
}

/// Constrained-space log density (no Jacobian) at each row of constrained `x` (N, dim).
#[pyfunction]
#[pyo3(signature = (config_json, x, kpi, population, media, spend, controls=None, revenue_per_kpi=None, holdout=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn logp_constrained<'py>(
    py: Python<'py>,
    config_json: &str,
    x: Arr<'py>,
    kpi: Arr<'py>,
    population: Arr<'py>,
    media: Arr<'py>,
    spend: Arr<'py>,
    controls: Option<Arr<'py>>,
    revenue_per_kpi: Option<Arr<'py>>,
    holdout: Option<Arr<'py>>,
    kpi_observed: Option<Arr<'py>>,
) -> PyResult<Bound<'py, PyAny>> {
    let input = build_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        holdout.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let mut model = MeridianModel::new(&input, parse_config(config_json)?).map_err(to_err)?;
    let dim = model.dim();
    let (xs, n) = rows(&x, dim, "x")?;
    let lp: Vec<f64> = py.detach(|| {
        (0..n)
            .map(|i| model.logp_constrained(&xs[i * dim..(i + 1) * dim]))
            .collect()
    });
    arr(py, lp, vec![n])
}

/// ROI, mROI and incremental outcome at each row of constrained `x` (N, dim).
#[pyfunction]
#[pyo3(signature = (config_json, x, kpi, population, media, spend, controls=None, revenue_per_kpi=None, holdout=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn quantities<'py>(
    py: Python<'py>,
    config_json: &str,
    x: Arr<'py>,
    kpi: Arr<'py>,
    population: Arr<'py>,
    media: Arr<'py>,
    spend: Arr<'py>,
    controls: Option<Arr<'py>>,
    revenue_per_kpi: Option<Arr<'py>>,
    holdout: Option<Arr<'py>>,
    kpi_observed: Option<Arr<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let input = build_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        holdout.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let model = MeridianModel::new(&input, parse_config(config_json)?).map_err(to_err)?;
    let dim = model.dim();
    let (xs, n) = rows(&x, dim, "x")?;
    let q: Vec<_> = py.detach(|| {
        (0..n)
            .map(|i| generated_quantities(&model, &xs[i * dim..(i + 1) * dim]))
            .collect()
    });
    let m = input.n_channels;
    let out = PyDict::new(py);
    let col = |f: &dyn Fn(&caliper_core::DrawQuantities) -> &Vec<f64>| -> Vec<f64> {
        q.iter().flat_map(|d| f(d).iter().copied()).collect()
    };
    out.set_item("roi", arr(py, col(&|d| &d.roi), vec![n, m])?)?;
    out.set_item("mroi", arr(py, col(&|d| &d.mroi), vec![n, m])?)?;
    out.set_item(
        "incremental_outcome",
        arr(py, col(&|d| &d.incremental_outcome), vec![n, m])?,
    )?;
    out.set_item("beta_m", arr(py, col(&|d| &d.beta_m), vec![n, m])?)?;
    out.set_item(
        "beta_gm",
        arr(py, col(&|d| &d.beta_gm), vec![n, input.n_geos, m])?,
    )?;
    out.set_item(
        "cp_latest_mult",
        arr(py, col(&|d| &d.cp_latest_mult), vec![n, m])?,
    )?;
    Ok(out)
}

/// Pointwise log-likelihood (N, G, T) at each row of constrained `x` (N, dim),
/// on the KPI's own scale; NaN where the KPI is unobserved.
#[pyfunction]
#[pyo3(signature = (config_json, x, kpi, population, media, spend, controls=None, revenue_per_kpi=None, holdout=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn pointwise_log_lik<'py>(
    py: Python<'py>,
    config_json: &str,
    x: Arr<'py>,
    kpi: Arr<'py>,
    population: Arr<'py>,
    media: Arr<'py>,
    spend: Arr<'py>,
    controls: Option<Arr<'py>>,
    revenue_per_kpi: Option<Arr<'py>>,
    holdout: Option<Arr<'py>>,
    kpi_observed: Option<Arr<'py>>,
) -> PyResult<Bound<'py, PyAny>> {
    let input = build_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        holdout.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let model = MeridianModel::new(&input, parse_config(config_json)?).map_err(to_err)?;
    let dim = model.dim();
    let (xs, n) = rows(&x, dim, "x")?;
    let ll = py.detach(|| model.pointwise_log_lik_draws(&xs, n));
    arr(py, ll, vec![n, input.n_geos, input.n_times])
}

/// The expected KPI (N, G, T) at each row of constrained `x` (N, dim), on the
/// KPI's own scale: the Normal likelihood's mean, the count likelihoods' rate.
/// Defined in held-out and unobserved cells too (forecasts, D502). With
/// `carry_from = t0`, periods from `t0` on keep period `t0 - 1`'s baseline.
#[pyfunction]
#[pyo3(signature = (config_json, x, kpi, population, media, spend, controls=None, revenue_per_kpi=None, holdout=None, kpi_observed=None, carry_from=None))]
#[allow(clippy::too_many_arguments)]
fn expected_kpi<'py>(
    py: Python<'py>,
    config_json: &str,
    x: Arr<'py>,
    kpi: Arr<'py>,
    population: Arr<'py>,
    media: Arr<'py>,
    spend: Arr<'py>,
    controls: Option<Arr<'py>>,
    revenue_per_kpi: Option<Arr<'py>>,
    holdout: Option<Arr<'py>>,
    kpi_observed: Option<Arr<'py>>,
    carry_from: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let input = build_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        holdout.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let model = MeridianModel::new(&input, parse_config(config_json)?).map_err(to_err)?;
    let dim = model.dim();
    let (xs, n) = rows(&x, dim, "x")?;
    let mu = py.detach(|| model.expected_kpi_draws(&xs, n, carry_from));
    arr(py, mu, vec![n, input.n_geos, input.n_times])
}

/// Meridian options Caliper does not support yet.
#[pyfunction]
fn unsupported_options() -> Vec<&'static str> {
    caliper_core::UNSUPPORTED.to_vec()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_mmm, m)?)?;
    m.add_function(wrap_pyfunction!(prepare, m)?)?;
    m.add_function(wrap_pyfunction!(logp_grad, m)?)?;
    m.add_function(wrap_pyfunction!(logp_constrained, m)?)?;
    m.add_function(wrap_pyfunction!(quantities, m)?)?;
    m.add_function(wrap_pyfunction!(pointwise_log_lik, m)?)?;
    m.add_function(wrap_pyfunction!(expected_kpi, m)?)?;
    m.add_function(wrap_pyfunction!(unsupported_options, m)?)?;
    m.add("core_version", caliper_core::version())?;
    Ok(())
}

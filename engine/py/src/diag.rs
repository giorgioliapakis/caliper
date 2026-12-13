//! Python bindings for `caliper-diag` (MCMC diagnostics).
//!
//! Every function takes draws shaped `(chain, draw, *param_shape)`, like the
//! posterior arrays in arviz. A 2-D input gives a float; extra trailing
//! dimensions give a numpy array of shape `param_shape`. Inputs are converted
//! to float64 (ints and bools are accepted). Work runs without the GIL, in
//! parallel across parameters.

use caliper_diag as diag;
use numpy::{AllowTypeChange, PyArray1, PyArrayLikeDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Draws copied into a row-major `(chain, draw, param)` buffer.
struct Batch {
    data: Vec<f64>,
    n_chains: usize,
    n_draws: usize,
    n_params: usize,
    param_shape: Vec<usize>,
}

fn batch(x: &PyArrayLikeDyn<'_, f64, AllowTypeChange>) -> PyResult<Batch> {
    let shape = x.shape().to_vec();
    if shape.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "draws must have shape (chain, draw, ...), got {shape:?}"
        )));
    }
    let view = x.as_array();
    let data: Vec<f64> = match view.as_slice() {
        Some(s) => s.to_vec(),
        None => view.iter().copied().collect(), // logical (row-major) order
    };
    let param_shape = shape[2..].to_vec();
    Ok(Batch {
        data,
        n_chains: shape[0],
        n_draws: shape[1],
        n_params: param_shape.iter().product(),
        param_shape,
    })
}

fn err(e: diag::DiagError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Run `f` on every parameter; float for 2-D input, else an array.
fn map<F>(py: Python<'_>, x: PyArrayLikeDyn<'_, f64, AllowTypeChange>, f: F) -> PyResult<Py<PyAny>>
where
    F: Fn(diag::Draws<'_>) -> f64 + Sync + Send,
{
    let b = batch(&x)?;
    let out = py
        .detach(|| diag::per_param(&b.data, b.n_chains, b.n_draws, b.n_params, f))
        .map_err(err)?;
    if b.param_shape.is_empty() {
        return Ok(out[0].into_pyobject(py)?.into_any().unbind());
    }
    let arr = PyArray1::from_vec(py, out).reshape(b.param_shape)?;
    Ok(arr.into_any().unbind())
}

fn check_prob(p: f64) -> PyResult<f64> {
    if (0.0..=1.0).contains(&p) {
        Ok(p)
    } else {
        Err(PyValueError::new_err(format!("prob {p} is outside [0, 1]")))
    }
}

/// Rank-normalised split R-hat. `method`: "rank" (max of bulk and tail,
/// the default), "bulk", "tail" or "split" (classic split R-hat).
#[pyfunction]
#[pyo3(signature = (draws, method = "rank"))]
fn rhat(
    py: Python<'_>,
    draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    method: &str,
) -> PyResult<Py<PyAny>> {
    let f: fn(diag::Draws<'_>) -> f64 = match method {
        "rank" => diag::rhat,
        "bulk" | "z_scale" => diag::rhat_bulk,
        "tail" | "folded" => diag::rhat_tail,
        "split" => diag::rhat_split,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown rhat method {other:?}"
            )));
        }
    };
    map(py, draws, f)
}

/// Bulk effective sample size.
#[pyfunction]
fn ess_bulk(
    py: Python<'_>,
    draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
) -> PyResult<Py<PyAny>> {
    map(py, draws, diag::ess_bulk)
}

/// Tail effective sample size: min of the quantile ESS at `prob[0]` and `prob[1]`.
#[pyfunction]
#[pyo3(signature = (draws, prob = (0.05, 0.95)))]
fn ess_tail(
    py: Python<'_>,
    draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    prob: (f64, f64),
) -> PyResult<Py<PyAny>> {
    let p = (check_prob(prob.0)?, check_prob(prob.1)?);
    map(py, draws, move |d| diag::ess_tail(d, p))
}

/// Basic ESS of the split chains (arviz `ess(method="mean")`).
#[pyfunction]
fn ess_mean(
    py: Python<'_>,
    draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
) -> PyResult<Py<PyAny>> {
    map(py, draws, diag::ess_mean)
}

/// ESS for the quantile at `prob`.
#[pyfunction]
fn ess_quantile(
    py: Python<'_>,
    draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    prob: f64,
) -> PyResult<Py<PyAny>> {
    let p = check_prob(prob)?;
    map(py, draws, move |d| diag::ess_quantile(d, p))
}

/// Monte Carlo standard error of the mean.
#[pyfunction]
fn mcse_mean(
    py: Python<'_>,
    draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
) -> PyResult<Py<PyAny>> {
    map(py, draws, diag::mcse_mean)
}

/// Monte Carlo standard error of the standard deviation.
#[pyfunction]
fn mcse_sd(py: Python<'_>, draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>) -> PyResult<Py<PyAny>> {
    map(py, draws, diag::mcse_sd)
}

/// Monte Carlo standard error of the quantile at `prob`.
#[pyfunction]
fn mcse_quantile(
    py: Python<'_>,
    draws: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    prob: f64,
) -> PyResult<Py<PyAny>> {
    let p = check_prob(prob)?;
    map(py, draws, move |d| diag::mcse_quantile(d, p))
}

/// E-BFMI per chain from the sampler energy, shape (chain, draw).
#[pyfunction]
fn bfmi<'py>(
    py: Python<'py>,
    energy: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let b = batch(&energy)?;
    if !b.param_shape.is_empty() {
        return Err(PyValueError::new_err(
            "energy must have shape (chain, draw)",
        ));
    }
    let d = diag::Draws::new(&b.data, b.n_chains, b.n_draws).map_err(err)?;
    Ok(PyArray1::from_vec(py, diag::bfmi(d)))
}

/// Number of divergent transitions in a boolean array of any shape.
#[pyfunction]
fn count_divergences(flags: PyArrayLikeDyn<'_, bool, AllowTypeChange>) -> usize {
    flags.as_array().iter().filter(|&&f| f).count()
}

/// arviz-style summary. Returns a dict of column name -> 1-D float array over
/// parameters (trailing dimensions flattened in C order). Columns: mean, sd,
/// ci_lower, ci_upper, ess_bulk, ess_tail, r_hat, mcse_mean, mcse_sd.
#[pyfunction]
#[pyo3(signature = (draws, ci_prob = 0.9, ci_kind = "eti", tail_prob = (0.05, 0.95)))]
fn summary<'py>(
    py: Python<'py>,
    draws: PyArrayLikeDyn<'py, f64, AllowTypeChange>,
    ci_prob: f64,
    ci_kind: &str,
    tail_prob: (f64, f64),
) -> PyResult<Bound<'py, PyDict>> {
    let ci_kind = match ci_kind {
        "eti" => diag::CiKind::Eti,
        "hdi" => diag::CiKind::Hdi,
        other => {
            return Err(PyValueError::new_err(format!(
                "ci_kind must be 'eti' or 'hdi', got {other:?}"
            )));
        }
    };
    let opts = diag::SummaryOptions {
        ci_prob,
        ci_kind,
        tail_probs: tail_prob,
    };
    let b = batch(&draws)?;
    let rows = py
        .detach(|| diag::summary_many(&b.data, b.n_chains, b.n_draws, b.n_params, &opts))
        .map_err(err)?;
    let out = PyDict::new(py);
    type Column = (&'static str, fn(&diag::Summary) -> f64);
    let cols: [Column; 9] = [
        ("mean", |s| s.mean),
        ("sd", |s| s.sd),
        ("ci_lower", |s| s.ci_lower),
        ("ci_upper", |s| s.ci_upper),
        ("ess_bulk", |s| s.ess_bulk),
        ("ess_tail", |s| s.ess_tail),
        ("r_hat", |s| s.r_hat),
        ("mcse_mean", |s| s.mcse_mean),
        ("mcse_sd", |s| s.mcse_sd),
    ];
    for (name, get) in cols {
        out.set_item(name, PyArray1::from_vec(py, rows.iter().map(get).collect()))?;
    }
    Ok(out)
}

/// Register the diagnostics functions on the extension module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rhat, m)?)?;
    m.add_function(wrap_pyfunction!(ess_bulk, m)?)?;
    m.add_function(wrap_pyfunction!(ess_tail, m)?)?;
    m.add_function(wrap_pyfunction!(ess_mean, m)?)?;
    m.add_function(wrap_pyfunction!(ess_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(mcse_mean, m)?)?;
    m.add_function(wrap_pyfunction!(mcse_sd, m)?)?;
    m.add_function(wrap_pyfunction!(mcse_quantile, m)?)?;
    m.add_function(wrap_pyfunction!(bfmi, m)?)?;
    m.add_function(wrap_pyfunction!(count_divergences, m)?)?;
    m.add_function(wrap_pyfunction!(summary, m)?)?;
    Ok(())
}

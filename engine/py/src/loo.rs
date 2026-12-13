//! Python bindings for `caliper-loo` (PSIS-LOO, comparison, model weights).
//!
//! Log-likelihoods are shaped `(chain, draw, *obs_shape)` like arviz's
//! `log_likelihood` group; pointwise outputs come back shaped `obs_shape`.
//! Inputs are converted to float64. Work runs without the GIL.

use caliper_loo as cl;
use numpy::{AllowTypeChange, PyArray1, PyArrayLikeDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Arr<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;

fn err(e: cl::LooError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn flat(x: &Arr<'_>) -> Vec<f64> {
    let v = x.as_array();
    match v.as_slice() {
        Some(s) => s.to_vec(),
        None => v.iter().copied().collect(),
    }
}

fn arr<'py>(py: Python<'py>, v: Vec<f64>, shape: Vec<usize>) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape(shape)?.into_any())
}

fn tail_rule(tail: &str) -> PyResult<cl::TailRule> {
    match tail {
        "paper" | "loo" => Ok(cl::TailRule::Paper),
        "arviz" => Ok(cl::TailRule::ArvizFloor),
        other => Err(PyValueError::new_err(format!(
            "unknown tail rule {other:?} (\"paper\" or \"arviz\")"
        ))),
    }
}

/// (chains, draws, n_obs, obs_shape) of a log-likelihood array.
fn ll_shape(x: &Arr<'_>) -> PyResult<(usize, usize, usize, Vec<usize>)> {
    let s = x.shape();
    if s.len() < 3 {
        return Err(PyValueError::new_err(format!(
            "log_lik must have shape (chain, draw, obs, ...), got {s:?}"
        )));
    }
    let obs = s[2..].to_vec();
    Ok((s[0], s[1], obs.iter().product(), obs))
}

fn r_eff_vec(r_eff: Option<&Bound<'_, PyAny>>, n_obs: usize) -> PyResult<Vec<f64>> {
    match r_eff {
        None => Ok(Vec::new()),
        Some(v) => {
            if let Ok(x) = v.extract::<f64>() {
                return Ok(vec![x]);
            }
            let a: Arr<'_> = v.extract()?;
            let out = flat(&a);
            if out.len() != 1 && out.len() != n_obs {
                return Err(PyValueError::new_err(format!(
                    "r_eff must be a float or have {n_obs} values, got {}",
                    out.len()
                )));
            }
            Ok(out)
        }
    }
}

/// PSIS-LOO. `r_eff`: None (1), a float, or one value per observation;
/// `tail`: "paper" (R loo, the default) or "arviz" (arviz-stats' tail length).
#[pyfunction]
#[pyo3(signature = (log_lik, r_eff=None, tail="paper"))]
fn loo<'py>(
    py: Python<'py>,
    log_lik: Arr<'py>,
    r_eff: Option<Bound<'py, PyAny>>,
    tail: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (c, d, n_obs, obs_shape) = ll_shape(&log_lik)?;
    let opts = cl::LooOptions {
        r_eff: r_eff_vec(r_eff.as_ref(), n_obs)?,
        tail: tail_rule(tail)?,
    };
    let data = flat(&log_lik);
    let r = py
        .detach(|| cl::loo(&data, c * d, n_obs, &opts))
        .map_err(err)?;
    let out = PyDict::new(py);
    out.set_item("n_samples", r.n_samples)?;
    out.set_item("n_obs", r.n_obs)?;
    out.set_item("elpd_loo", r.elpd_loo)?;
    out.set_item("se_elpd_loo", r.se_elpd_loo)?;
    out.set_item("p_loo", r.p_loo)?;
    out.set_item("se_p_loo", r.se_p_loo)?;
    out.set_item("looic", r.looic)?;
    out.set_item("se_looic", r.se_looic)?;
    out.set_item("lppd", r.lppd)?;
    out.set_item("khat_threshold", r.khat_threshold)?;
    let counts = PyDict::new(py);
    counts.set_item("good", r.khat_counts.good)?;
    counts.set_item("bad", r.khat_counts.bad)?;
    counts.set_item("very_bad", r.khat_counts.very_bad)?;
    out.set_item("khat_counts", counts)?;
    let pw = r.pointwise;
    out.set_item("elpd_loo_i", arr(py, pw.elpd_loo, obs_shape.clone())?)?;
    out.set_item("p_loo_i", arr(py, pw.p_loo, obs_shape.clone())?)?;
    out.set_item("lppd_i", arr(py, pw.lppd, obs_shape.clone())?)?;
    out.set_item("k_hat", arr(py, pw.k_hat, obs_shape.clone())?)?;
    out.set_item("n_eff", arr(py, pw.n_eff, obs_shape.clone())?)?;
    let tl: Vec<f64> = pw.tail_len.iter().map(|&t| t as f64).collect();
    out.set_item("tail_len", arr(py, tl, obs_shape)?)?;
    Ok(out)
}

/// PSIS log weights for log importance ratios shaped `(..., S)` (samples last).
/// Returns `(log_weights, k_hat, tail_len)`; `r_eff` is a float.
#[pyfunction]
#[pyo3(signature = (log_ratios, r_eff=1.0, tail="paper"))]
fn psislw<'py>(
    py: Python<'py>,
    log_ratios: Arr<'py>,
    r_eff: f64,
    tail: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let rule = tail_rule(tail)?;
    if !(r_eff > 0.0 && r_eff.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "r_eff must be positive, got {r_eff}"
        )));
    }
    let shape = log_ratios.shape().to_vec();
    if shape.is_empty() {
        return Err(PyValueError::new_err("log_ratios must have a sample axis"));
    }
    let s = shape[shape.len() - 1];
    let lead = shape[..shape.len() - 1].to_vec();
    let rows: usize = lead.iter().product();
    let data = flat(&log_ratios);
    if let Some(i) = data.iter().position(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "log_ratios must be finite; found {} at flat index {i}",
            data[i]
        )));
    }
    if s < 2 {
        return Err(PyValueError::new_err("need at least 2 samples"));
    }
    let res: Vec<cl::Psis> = py.detach(|| {
        use rayon::prelude::*;
        (0..rows)
            .into_par_iter()
            .map(|r| cl::psis(&data[r * s..(r + 1) * s], r_eff, rule))
            .collect()
    });
    let mut lw = Vec::with_capacity(rows * s);
    let mut k = Vec::with_capacity(rows);
    let mut tl = Vec::with_capacity(rows);
    for p in res {
        lw.extend(p.log_weights);
        k.push(p.k_hat);
        tl.push(p.tail_len as f64);
    }
    Ok((
        arr(py, lw, shape)?,
        arr(py, k, lead.clone())?,
        arr(py, tl, lead)?,
    ))
}

/// Relative efficiency per observation (ESS of exp(log_lik) / S), shaped `obs_shape`.
#[pyfunction]
fn relative_eff<'py>(py: Python<'py>, log_lik: Arr<'py>) -> PyResult<Bound<'py, PyAny>> {
    let (c, d, n_obs, obs_shape) = ll_shape(&log_lik)?;
    let data = flat(&log_lik);
    let r = py
        .detach(|| cl::relative_eff(&data, c, d, n_obs))
        .map_err(err)?;
    arr(py, r, obs_shape)
}

fn models_by_obs(x: &Arr<'_>, what: &str) -> PyResult<(Vec<f64>, usize, usize)> {
    let s = x.shape();
    if s.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "{what} must have shape (n_obs, n_models), got {s:?}"
        )));
    }
    Ok((flat(x), s[0], s[1]))
}

/// Rank models by elpd and difference each against the best. `elpd_i` is
/// (n_obs, n_models). Returns rows sorted best first.
#[pyfunction]
fn loo_compare<'py>(py: Python<'py>, elpd_i: Arr<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let (m, n, k) = models_by_obs(&elpd_i, "elpd_i")?;
    let cols: Vec<Vec<f64>> = (0..k)
        .map(|j| (0..n).map(|i| m[i * k + j]).collect())
        .collect();
    let refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
    let rows = cl::compare(&refs).map_err(err)?;
    rows.into_iter()
        .map(|r| {
            let d = PyDict::new(py);
            d.set_item("model", r.model)?;
            d.set_item("rank", r.rank)?;
            d.set_item("elpd", r.elpd)?;
            d.set_item("elpd_diff", r.elpd_diff)?;
            d.set_item("se_diff", r.se_diff)?;
            Ok(d)
        })
        .collect()
}

/// Stacking weights for pointwise elpd `lpd` (n_obs, n_models).
#[pyfunction]
#[pyo3(signature = (lpd, tol=1e-12, max_iters=500))]
fn stacking_weights<'py>(
    py: Python<'py>,
    lpd: Arr<'py>,
    tol: f64,
    max_iters: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (m, n, k) = models_by_obs(&lpd, "lpd")?;
    let opts = cl::StackingOptions {
        tol,
        max_iters,
        ..Default::default()
    };
    let r = py.detach(|| cl::stacking(&m, n, k, &opts)).map_err(err)?;
    let out = PyDict::new(py);
    out.set_item("weights", arr(py, r.weights, vec![k])?)?;
    out.set_item("log_score", r.log_score)?;
    out.set_item("kkt_residual", r.kkt_residual)?;
    out.set_item("iterations", r.iterations)?;
    out.set_item("converged", r.converged)?;
    Ok(out)
}

/// The stacking log score at weights `w`.
#[pyfunction]
fn stacking_log_score(lpd: Arr<'_>, w: Vec<f64>) -> PyResult<f64> {
    let (m, n, k) = models_by_obs(&lpd, "lpd")?;
    cl::stacking_objective(&m, n, k, &w).map_err(err)
}

/// Pseudo-BMA weights from total elpds (n_models,).
#[pyfunction]
fn pseudo_bma_weights<'py>(py: Python<'py>, elpd: Vec<f64>) -> PyResult<Bound<'py, PyAny>> {
    let k = elpd.len();
    arr(py, cl::pseudo_bma(&elpd).map_err(err)?, vec![k])
}

/// Pseudo-BMA+ (Bayesian bootstrap). Uses `bootstrap` (n_boot, n_obs) rows of
/// Dirichlet weights if given, else Caliper's own `n_boot` draws from `seed`.
#[pyfunction]
#[pyo3(signature = (lpd, n_boot=1000, seed=0, bootstrap=None))]
fn bb_pseudo_bma_weights<'py>(
    py: Python<'py>,
    lpd: Arr<'py>,
    n_boot: usize,
    seed: u64,
    bootstrap: Option<Arr<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (m, n, k) = models_by_obs(&lpd, "lpd")?;
    let r = match bootstrap {
        Some(b) => {
            let bs = b.shape();
            if bs.len() != 2 || bs[1] != n {
                return Err(PyValueError::new_err(format!(
                    "bootstrap must have shape (n_boot, {n}), got {bs:?}"
                )));
            }
            let bv = flat(&b);
            py.detach(|| cl::bb_pseudo_bma_with(&m, n, k, &bv))
        }
        None => py.detach(|| cl::bb_pseudo_bma(&m, n, k, n_boot, seed)),
    }
    .map_err(err)?;
    let out = PyDict::new(py);
    out.set_item("weights", arr(py, r.weights, vec![k])?)?;
    out.set_item("se", arr(py, r.se, vec![k])?)?;
    out.set_item("n_boot", r.n_boot)?;
    Ok(out)
}

/// Caliper's Bayesian-bootstrap draws: (n_boot, n) Dirichlet(1) rows.
#[pyfunction]
fn dirichlet_weights<'py>(
    py: Python<'py>,
    n_boot: usize,
    n: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    arr(py, cl::dirichlet_weights(n_boot, n, seed), vec![n_boot, n])
}

/// `min(1 - 1/log10(S), 0.7)`.
#[pyfunction]
fn khat_threshold(n_samples: usize) -> f64 {
    cl::khat_threshold(n_samples)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(loo, m)?)?;
    m.add_function(wrap_pyfunction!(psislw, m)?)?;
    m.add_function(wrap_pyfunction!(relative_eff, m)?)?;
    m.add_function(wrap_pyfunction!(loo_compare, m)?)?;
    m.add_function(wrap_pyfunction!(stacking_weights, m)?)?;
    m.add_function(wrap_pyfunction!(stacking_log_score, m)?)?;
    m.add_function(wrap_pyfunction!(pseudo_bma_weights, m)?)?;
    m.add_function(wrap_pyfunction!(bb_pseudo_bma_weights, m)?)?;
    m.add_function(wrap_pyfunction!(dirichlet_weights, m)?)?;
    m.add_function(wrap_pyfunction!(khat_threshold, m)?)?;
    Ok(())
}

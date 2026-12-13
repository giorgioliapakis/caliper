//! Python bindings for the synthetic control port (`caliper_geo::synth`, D430-D439).
//!
//! Panels are 2-D arrays shaped `(period, geo)`, as the other geo bindings take
//! them. Treated geos are a boolean (or 0/1) array over geos. Configs cross as
//! JSON (`AscmConfig`, `GeoLiftConfig`, `PowerConfig`, `MarketSelectionConfig`);
//! results come back as JSON text with non-finite floats as "inf", "-inf" or
//! "nan" (D159). Heavy work runs without the GIL.

use caliper_geo::GeoError;
use caliper_geo::synth::{
    self, Ascm, AscmConfig, GeoLiftConfig, MarketSelectionConfig, Markets, Permutation,
    PowerConfig, Statistic, inference, linalg, market,
};
use numpy::{AllowTypeChange, PyArrayLike1, PyArrayLike2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type F2<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
type F1<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type U1<'py> = PyArrayLike1<'py, u8, AllowTypeChange>;

fn err(e: GeoError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn json_err(e: serde_json::Error) -> PyErr {
    PyValueError::new_err(format!("bad config: {e}"))
}

/// A `(period, geo)` array as row-major `geo x period`, with its sizes.
fn units_by_periods(x: &F2<'_>) -> PyResult<(Vec<f64>, usize, usize)> {
    let shape = x.shape();
    let (t, n) = (shape[0], shape[1]);
    let v = x.as_array();
    let mut out = vec![0.0; n * t];
    for j in 0..t {
        for i in 0..n {
            out[i * t + j] = v[[j, i]];
        }
    }
    if let Some(k) = out.iter().position(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "the panel has a missing or infinite value at geo {}, period {}",
            k / t,
            k % t
        )));
    }
    Ok((out, n, t))
}

fn flags(x: &U1<'_>, n: usize) -> PyResult<Vec<bool>> {
    let v: Vec<bool> = x.as_array().iter().map(|&b| b != 0).collect();
    if v.len() != n {
        return Err(PyValueError::new_err(format!(
            "{} treatment flags for {n} geos",
            v.len()
        )));
    }
    Ok(v)
}

fn to_json<T: serde::Serialize>(v: &T) -> PyResult<String> {
    serde_json::to_string(v).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Fit the augmented synthetic control on the pre-period panel.
#[pyfunction]
fn geo_synth_fit(py: Python<'_>, pre: F2<'_>, treated: U1<'_>, config: &str) -> PyResult<String> {
    let (x, n, t) = units_by_periods(&pre)?;
    let tr = flags(&treated, n)?;
    let cfg: AscmConfig = serde_json::from_str(config).map_err(json_err)?;
    let fit = py.detach(|| Ascm::fit(&x, n, t, &tr, &cfg)).map_err(err)?;
    to_json(&fit)
}

/// The counterfactual of the treated mean and the ATT in every period of `comb`
/// for a fit (from `geo_synth_fit`'s JSON).
#[pyfunction]
fn geo_synth_predict(comb: F2<'_>, fit: &str) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let (x, n, t) = units_by_periods(&comb)?;
    let f: Ascm = serde_json::from_str(fit).map_err(json_err)?;
    if f.n != n {
        return Err(PyValueError::new_err(
            "the fit and the panel have different geos",
        ));
    }
    let n0 = f.treated.iter().filter(|&&b| !b).count();
    if t < f.t0
        || f.treated.len() != n
        || f.weights.len() != n0
        || f.means.len() != n
        || n0 == 0
        || n0 == n
    {
        return Err(PyValueError::new_err("the fit doesn't fit the panel"));
    }
    Ok((f.counterfactual(&x, t), f.att(&x, t)))
}

/// augsynth's conformal p-value of the null `h0` (one value, or one per post
/// period) on the last `post_len` periods of `comb`.
#[pyfunction]
#[pyo3(signature = (comb, treated, post_len, h0, config, permutation, statistic, seed = 0, tags = vec![]))]
#[allow(clippy::too_many_arguments)]
fn geo_synth_pvalue(
    py: Python<'_>,
    comb: F2<'_>,
    treated: U1<'_>,
    post_len: usize,
    h0: Vec<f64>,
    config: &str,
    permutation: &str,
    statistic: &str,
    seed: u64,
    tags: Vec<u64>,
) -> PyResult<f64> {
    let (x, n, t) = units_by_periods(&comb)?;
    let tr = flags(&treated, n)?;
    let cfg: AscmConfig = serde_json::from_str(config).map_err(json_err)?;
    let perm: Permutation = serde_json::from_str(permutation).map_err(json_err)?;
    let stat: Statistic = serde_json::from_str(statistic).map_err(json_err)?;
    if post_len == 0 || post_len >= t || !(h0.len() == 1 || h0.len() == post_len) {
        return Err(PyValueError::new_err(
            "post_len or h0 doesn't fit the panel",
        ));
    }
    let draws = inference::Draws { seed, tags };
    py.detach(|| inference::permute_pvalue(&x, n, t, &tr, post_len, &h0, &cfg, perm, stat, &draws))
        .map_err(err)
}

/// augsynth's time jackknife+ for a fit on the first `t0` periods of `comb`; with
/// `one_sided`, each bound at level `1 - alpha` rather than `1 - alpha / 2`.
#[pyfunction]
#[pyo3(signature = (comb, treated, t0, config, alpha, one_sided = false))]
fn geo_synth_jackknife(
    py: Python<'_>,
    comb: F2<'_>,
    treated: U1<'_>,
    t0: usize,
    config: &str,
    alpha: f64,
    one_sided: bool,
) -> PyResult<String> {
    let (x, n, t) = units_by_periods(&comb)?;
    let tr = flags(&treated, n)?;
    let cfg: AscmConfig = serde_json::from_str(config).map_err(json_err)?;
    if !(alpha.is_finite() && 0.0 < alpha && alpha < 1.0) {
        return Err(PyValueError::new_err("alpha must be between 0 and 1"));
    }
    if t0 < 3 || t0 >= t {
        return Err(PyValueError::new_err("t0 doesn't fit the panel"));
    }
    let out = py
        .detach(|| {
            let mut pre = vec![0.0; n * t0];
            for i in 0..n {
                pre[i * t0..(i + 1) * t0].copy_from_slice(&x[i * t..i * t + t0]);
            }
            let fit = Ascm::fit(&pre, n, t0, &tr, &cfg)?;
            if one_sided {
                inference::jackknife_plus_one_sided(&fit, &x, t, alpha)
            } else {
                inference::jackknife_plus(&fit, &x, t, alpha)
            }
        })
        .map_err(err)?;
    to_json(&out)
}

/// GeoLift's readout: units in `treated` treated from period `t0` (0-based) to the
/// panel's end.
#[pyfunction]
fn geo_geolift(
    py: Python<'_>,
    comb: F2<'_>,
    treated: U1<'_>,
    t0: usize,
    config: &str,
) -> PyResult<String> {
    let (x, n, t) = units_by_periods(&comb)?;
    let tr = flags(&treated, n)?;
    let cfg: GeoLiftConfig = serde_json::from_str(config).map_err(json_err)?;
    let out = py
        .detach(|| synth::geolift(&x, n, t, &tr, t0, &cfg))
        .map_err(err)?;
    to_json(&out)
}

fn indices_ok(ix: &[usize], n: usize, what: &str) -> PyResult<()> {
    if let Some(i) = ix.iter().find(|&&i| i >= n) {
        return Err(PyValueError::new_err(format!(
            "{what}: geo index {i} is out of range for {n} geos"
        )));
    }
    Ok(())
}

fn names_ok(names: &[String], n: usize) -> PyResult<()> {
    if names.len() != n {
        return Err(PyValueError::new_err(format!(
            "{} names for {n} geos",
            names.len()
        )));
    }
    Ok(())
}

/// GeoLift's `GeoLiftPower` for one set of test geos (indices).
#[pyfunction]
fn geo_geolift_power(
    py: Python<'_>,
    y: F2<'_>,
    names: Vec<String>,
    locations: Vec<usize>,
    config: &str,
) -> PyResult<String> {
    let (x, n, t) = units_by_periods(&y)?;
    names_ok(&names, n)?;
    indices_ok(&locations, n, "locations")?;
    let mut locations = locations;
    locations.sort_unstable();
    locations.dedup();
    if locations.is_empty() || locations.len() >= n {
        return Err(PyValueError::new_err(
            "the test needs at least one location and one control",
        ));
    }
    let cfg: PowerConfig = serde_json::from_str(config).map_err(json_err)?;
    let m = Markets {
        y: &x,
        n,
        t,
        names: &names,
    };
    let out = py
        .detach(|| synth::geolift_power(&m, &locations, &cfg))
        .map_err(err)?;
    to_json(&out)
}

/// GeoLift's `GeoLiftMarketSelection`.
#[pyfunction]
fn geo_market_selection(
    py: Python<'_>,
    y: F2<'_>,
    names: Vec<String>,
    config: &str,
) -> PyResult<String> {
    let (x, n, t) = units_by_periods(&y)?;
    names_ok(&names, n)?;
    let cfg: MarketSelectionConfig = serde_json::from_str(config).map_err(json_err)?;
    indices_ok(&cfg.include, n, "include")?;
    indices_ok(&cfg.exclude, n, "exclude")?;
    let m = Markets {
        y: &x,
        n,
        t,
        names: &names,
    };
    let out = py
        .detach(|| synth::market_selection(&m, &cfg))
        .map_err(err)?;
    to_json(&out)
}

/// GeoLift's `MarketSelection` similarity matrix (rows of geo indices).
#[pyfunction]
fn geo_market_similarity(
    y: F2<'_>,
    names: Vec<String>,
    exclude: Vec<usize>,
) -> PyResult<Vec<Vec<usize>>> {
    let (x, n, t) = units_by_periods(&y)?;
    names_ok(&names, n)?;
    indices_ok(&exclude, n, "exclude")?;
    let keep: Vec<bool> = (0..n).map(|i| !exclude.contains(&i)).collect();
    let m = Markets {
        y: &x,
        n,
        t,
        names: &names,
    };
    Ok(market::similarity_matrix(&m, &keep))
}

/// R's `round(x, digits)` (R >= 4), for the oracle.
#[pyfunction]
fn geo_r_round(x: F1<'_>, digits: i32) -> Vec<f64> {
    x.as_array()
        .iter()
        .map(|&v| linalg::r_round(v, digits))
        .collect()
}

/// R's `quantile(x, p, type = 7)` for each `p`, for the oracle.
#[pyfunction]
fn geo_r_quantile7(x: Vec<f64>, probs: Vec<f64>) -> PyResult<Vec<f64>> {
    if probs.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(PyValueError::new_err("probabilities must be in [0, 1]"));
    }
    Ok(probs.iter().map(|&p| linalg::quantile7(&x, p)).collect())
}

/// R's `seq(from, to, length.out = n)`, for the oracle.
#[pyfunction]
fn geo_r_seq(from: f64, to: f64, n: usize) -> Vec<f64> {
    inference::r_seq(from, to, n)
}

/// GeoLift's default test-group sizes for `n` locations.
#[pyfunction]
fn geo_market_default_sizes(n: usize) -> Vec<usize> {
    market::default_sizes(n)
}

/// Synthetic Difference-in-Differences readout (Arkhangelsky et al. 2021, D717).
/// `y` is shape `(n_units, t_total)` row-major; returns JSON string of `SdidReadout`.
#[pyfunction]
#[pyo3(signature = (y, treated_mask, t0, n_placebo=200, seed=0))]
fn geo_synthdid_readout(
    py: Python<'_>,
    y: numpy::PyReadonlyArray2<'_, f64>,
    treated_mask: Vec<bool>,
    t0: usize,
    n_placebo: usize,
    seed: u64,
) -> PyResult<String> {
    let arr = y.as_array();
    let (n_units, t_total) = (arr.nrows(), arr.ncols());
    let flat: Vec<f64> = arr.iter().copied().collect();
    let res = py
        .detach(|| {
            caliper_geo::synth::synthdid_readout(
                &flat,
                n_units,
                t_total,
                &treated_mask,
                t0,
                n_placebo,
                seed,
            )
        })
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geo_synth_fit, m)?)?;
    m.add_function(wrap_pyfunction!(geo_synth_predict, m)?)?;
    m.add_function(wrap_pyfunction!(geo_synth_pvalue, m)?)?;
    m.add_function(wrap_pyfunction!(geo_synth_jackknife, m)?)?;
    m.add_function(wrap_pyfunction!(geo_geolift, m)?)?;
    m.add_function(wrap_pyfunction!(geo_geolift_power, m)?)?;
    m.add_function(wrap_pyfunction!(geo_market_selection, m)?)?;
    m.add_function(wrap_pyfunction!(geo_market_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(geo_r_round, m)?)?;
    m.add_function(wrap_pyfunction!(geo_market_default_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(geo_r_quantile7, m)?)?;
    m.add_function(wrap_pyfunction!(geo_r_seq, m)?)?;
    m.add_function(wrap_pyfunction!(geo_synthdid_readout, m)?)?;
    Ok(())
}

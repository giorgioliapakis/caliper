//! Python bindings for `caliper-screen` (Robyn-style screening).
//!
//! Specs, data and results cross as JSON (serde's field names; floats
//! round-trip exactly, NaN becomes null). Heavy work runs without the GIL.

use caliper_screen::ScreenError;
use caliper_screen::calibration::LiftStudy;
use caliper_screen::model::{self, Hyper, ModelConfig, Prepared, ScreenData};
use caliper_screen::pareto::{self, ParetoConfig, Scores};
use caliper_screen::ridge::{self, Solver};
use caliper_screen::search::{self, SearchConfig, Space};
use caliper_screen::transform::{self, AdstockKind, Inflexion};
use numpy::{AllowTypeChange, PyArrayLike1, PyArrayLike2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type F1<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type F2<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;

fn err(e: ScreenError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn js<T: serde::de::DeserializeOwned>(what: &str, s: &str) -> PyResult<T> {
    serde_json::from_str(s).map_err(|e| PyValueError::new_err(format!("{what}: {e}")))
}

fn to_js<T: serde::Serialize>(v: &T) -> PyResult<String> {
    serde_json::to_string(v).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn vec1(x: &F1<'_>) -> Vec<f64> {
    x.as_array().iter().copied().collect()
}

fn prepared(data: &str, config: &str, studies: &str) -> PyResult<Prepared> {
    let d: ScreenData = js("data", data)?;
    let c: ModelConfig = js("config", config)?;
    let s: Vec<LiftStudy> = js("studies", studies)?;
    Prepared::new(d, c, s).map_err(err)
}

/// Robyn's lambda scaling for a screen: `{"lambda_max", "lambda_min",
/// "spend_share", "total_spend", "media", "paid"}` as JSON.
#[pyfunction]
fn screen_prepare(py: Python<'_>, data: &str, config: &str, studies: &str) -> PyResult<String> {
    let p = py.detach(|| prepared(data, config, studies))?;
    let out = serde_json::json!({
        "lambda_max": p.lambda_max,
        "lambda_min": p.lambda_min,
        "spend_share": p.spend_share,
        "total_spend": p.total_spend,
        "mean_spend": p.mean_spend,
        "media": p.media,
        "paid": p.paid,
    });
    Ok(out.to_string())
}

/// Fit each hyperparameter set; returns a JSON list of
/// `{"fit": Fit, "decomp": [rows x (1 + vars)] | null, "x": [...] | null,
///   "immediate": [...], "carryover": [...]}` (errors as `{"error": msg}`).
#[pyfunction]
#[pyo3(signature = (data, config, studies, hypers, details = false))]
fn screen_fit(
    py: Python<'_>,
    data: &str,
    config: &str,
    studies: &str,
    hypers: &str,
    details: bool,
) -> PyResult<String> {
    let prep = prepared(data, config, studies)?;
    let hs: Vec<Hyper> = js("hypers", hypers)?;
    let out: Vec<serde_json::Value> = py.detach(|| {
        use rayon::prelude::*;
        hs.par_iter()
            .map(|h| {
                let des = match model::design(&prep, h) {
                    Ok(d) => d,
                    Err(e) => return serde_json::json!({ "error": e.to_string() }),
                };
                let mut dec = Vec::new();
                match model::fit_design(&prep, h, &des, if details { Some(&mut dec) } else { None })
                {
                    Ok(f) if details => serde_json::json!({
                        "fit": f, "decomp": dec, "x": des.x,
                        "immediate": des.immediate, "carryover": des.carryover,
                    }),
                    Ok(f) => serde_json::json!({ "fit": f }),
                    Err(e) => serde_json::json!({ "error": e.to_string() }),
                }
            })
            .collect()
    });
    to_js(&out)
}

/// Ridge with limits (glmnet semantics). `x` is `(n, p)`. Returns
/// `(intercept, coefs, passes)`.
#[pyfunction]
#[pyo3(signature = (x, y, lam, lower, upper, intercept = true, solver = "{\"kind\":\"glmnet\",\"thresh\":1e-7,\"maxit\":100000}"))]
#[allow(clippy::too_many_arguments)]
fn screen_ridge(
    py: Python<'_>,
    x: F2<'_>,
    y: F1<'_>,
    lam: f64,
    lower: F1<'_>,
    upper: F1<'_>,
    intercept: bool,
    solver: &str,
) -> PyResult<(f64, Vec<f64>, usize)> {
    let shape = x.shape();
    let n = shape[0];
    let xv: Vec<f64> = x.as_array().iter().copied().collect();
    let (yv, lo, hi) = (vec1(&y), vec1(&lower), vec1(&upper));
    let s: Solver = js("solver", solver)?;
    let f = py
        .detach(|| ridge::fit(&xv, n, &yv, lam, &lo, &hi, intercept, s))
        .map_err(err)?;
    Ok((f.intercept, f.coefs, f.passes))
}

/// Robyn's `pareto_front` ranks of the points `(x, y)` (None: beyond
/// `max_fronts`, or not ranked).
#[pyfunction]
fn screen_pareto_fronts(x: F1<'_>, y: F1<'_>, max_fronts: usize) -> PyResult<Vec<Option<usize>>> {
    let (xv, yv) = (vec1(&x), vec1(&y));
    if xv.len() != yv.len() {
        return Err(PyValueError::new_err(format!(
            "x has {} points and y {}",
            xv.len(),
            yv.len()
        )));
    }
    Ok(pareto::pareto_fronts(&xv, &yv, max_fronts))
}

/// Robyn's `lambda_seq` on `x` `(n, p)` and `y`.
#[pyfunction]
fn screen_lambda_seq(x: F2<'_>, y: F1<'_>) -> PyResult<Vec<f64>> {
    let shape = x.shape();
    let (n, p) = (shape[0], shape[1]);
    let yv = vec1(&y);
    if n == 0 || p == 0 {
        return Err(PyValueError::new_err(
            "x needs at least one row and one column",
        ));
    }
    if yv.len() != n {
        return Err(PyValueError::new_err(format!(
            "x has {n} rows and y {}",
            yv.len()
        )));
    }
    let xv: Vec<f64> = x.as_array().iter().copied().collect();
    Ok(ridge::lambda_seq(
        &xv,
        n,
        p,
        &yv,
        100,
        model::LAMBDA_MIN_RATIO,
    ))
}

/// One transform, for the oracles: `kind` is geometric, weibull_cdf,
/// weibull_pdf, hill or hill_range_quantile.
#[pyfunction]
#[pyo3(signature = (kind, x, theta = 0.0, shape = 0.0, scale = 0.0, alpha = 1.0, gamma = 1.0, x_marginal = None))]
#[allow(clippy::too_many_arguments)]
fn screen_transform<'py>(
    py: Python<'py>,
    kind: &str,
    x: F1<'py>,
    theta: f64,
    shape: f64,
    scale: f64,
    alpha: f64,
    gamma: f64,
    x_marginal: Option<F1<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xv = vec1(&x);
    let d = PyDict::new(py);
    let adstocked = |a: transform::Adstocked| -> PyResult<()> {
        d.set_item("x_decayed", a.decayed)?;
        d.set_item("theta_vec_cum", a.theta_vec_cum)?;
        d.set_item("x_imme", a.immediate)?;
        d.set_item("inflation", a.inflation)?;
        Ok(())
    };
    match kind {
        "geometric" => adstocked(transform::geometric(&xv, theta))?,
        "weibull_cdf" => adstocked(transform::weibull(
            &xv,
            shape,
            scale,
            AdstockKind::WeibullCdf,
        ))?,
        "weibull_pdf" => adstocked(transform::weibull(
            &xv,
            shape,
            scale,
            AdstockKind::WeibullPdf,
        ))?,
        "hill" | "hill_range_quantile" => {
            let inf = if kind == "hill" {
                Inflexion::MaxTimesGamma
            } else {
                Inflexion::RangeQuantile
            };
            let m = x_marginal.map(|m| vec1(&m));
            let (s, i) = transform::hill(&xv, alpha, gamma, m.as_deref(), inf);
            d.set_item("x_saturated", s)?;
            d.set_item("inflexion", i)?;
        }
        o => return Err(PyValueError::new_err(format!("unknown transform {o:?}"))),
    }
    Ok(d)
}

/// Robyn's search and selection: `search` (trials x iterations of
/// ask, fit in parallel, tell), the candidate filter, Pareto fronts, error
/// scores and clustering of the selected models. Returns JSON
/// `{"names", "rounds", "failed", "fronts", "warnings", "models": [light
/// rows for every model], "selected": [{"sol_id", "fit"}], "clusters"}`.
#[pyfunction]
#[pyo3(signature = (data, config, studies, space, search_config, pareto_config = "{}", cluster = true))]
#[allow(clippy::too_many_arguments)]
fn screen_search(
    py: Python<'_>,
    data: &str,
    config: &str,
    studies: &str,
    space: &str,
    search_config: &str,
    pareto_config: &str,
    cluster: bool,
) -> PyResult<String> {
    let prep = prepared(data, config, studies)?;
    let sp: Space = js("space", space)?;
    let sc: SearchConfig = js("search_config", search_config)?;
    let mut pc: ParetoConfig = js("pareto_config", pareto_config)?;
    pc.ts_validation = prep.config.ts_validation;
    pc.calibrated = !prep.studies.is_empty();
    let out = py.detach(|| -> Result<serde_json::Value, ScreenError> {
        let res = search::search(&prep, &sp, &sc)?;
        let scores: Vec<Scores> = res
            .models
            .iter()
            .map(|m| Scores {
                nrmse: m.fit.nrmse,
                nrmse_train: m.fit.nrmse_train,
                nrmse_test: m.fit.nrmse_test,
                decomp_rssd: m.fit.decomp_rssd,
                mape: m.fit.mape,
            })
            .collect();
        let sel = pareto::select(&scores, &pc);
        let clusters = if cluster && sel.selected.len() >= 4 {
            // Every searched hyperparameter except lambda and train_size.
            let mut cols: Vec<Vec<f64>> = Vec::new();
            for k in 0..prep.media.len() {
                let pick = |f: &dyn Fn(&caliper_screen::model::MediaHyper) -> f64| -> Vec<f64> {
                    sel.selected.iter().map(|&i| f(&res.models[i].hyper.media[k])).collect()
                };
                match prep.config.adstock {
                    AdstockKind::Geometric => cols.push(pick(&|m| m.theta)),
                    _ => {
                        cols.push(pick(&|m| m.shape));
                        cols.push(pick(&|m| m.scale));
                    }
                }
                cols.push(pick(&|m| m.alpha));
                cols.push(pick(&|m| m.gamma));
            }
            let sub: Vec<Scores> = sel.selected.iter().map(|&i| scores[i].clone()).collect();
            let mut rng = search::stream(sc.seed, &[2]);
            pareto::cluster(&cols, &sub, &pc, &mut rng)
        } else {
            None
        };
        let nf = |v: f64| -> serde_json::Value {
            if v.is_finite() {
                serde_json::json!(v)
            } else if v.is_nan() {
                serde_json::json!("nan")
            } else if v > 0.0 {
                serde_json::json!("inf")
            } else {
                serde_json::json!("-inf")
            }
        };
        let models: Vec<serde_json::Value> = res
            .models
            .iter()
            .enumerate()
            .map(|(i, m)| {
                serde_json::json!({
                    "sol_id": m.sol_id, "trial": m.trial, "iter_ng": m.iter_ng, "iter_par": m.iter_par,
                    "hyper": m.hyper, "lambda_hp": nf(m.lambda_hp),
                    "nrmse": nf(m.fit.nrmse), "nrmse_train": nf(m.fit.nrmse_train),
                    "nrmse_val": nf(m.fit.nrmse_val), "nrmse_test": nf(m.fit.nrmse_test),
                    "rsq_train": nf(m.fit.rsq_train), "decomp_rssd": nf(m.fit.decomp_rssd),
                    "mape": nf(m.fit.mape), "candidate": sel.candidate[i], "front": sel.front[i],
                    "error_score": nf(sel.error_score[i]),
                    "roi_total": m.fit.roi_total.iter().map(|&v| nf(v)).collect::<Vec<_>>(),
                })
            })
            .collect();
        let selected: Vec<serde_json::Value> = sel
            .selected
            .iter()
            .map(|&i| serde_json::json!({"sol_id": res.models[i].sol_id, "fit": res.models[i].fit}))
            .collect();
        Ok(serde_json::json!({
            "names": res.names, "rounds": res.rounds, "failed": res.failed,
            "fronts": sel.fronts, "warnings": sel.warnings,
            "models": models, "selected": selected,
            "clusters": clusters.map(|c| serde_json::json!({
                "k": c.k,
                "sol_ids": sel.selected.iter().map(|&i| res.models[i].sol_id.clone()).collect::<Vec<_>>(),
                "cluster": c.cluster,
                "wss": c.wss,
                "top": c.top.iter().map(|&t| res.models[sel.selected[t]].sol_id.clone()).collect::<Vec<_>>(),
            })),
        }))
    });
    to_js(&out.map_err(err)?)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(screen_prepare, m)?)?;
    m.add_function(wrap_pyfunction!(screen_fit, m)?)?;
    m.add_function(wrap_pyfunction!(screen_ridge, m)?)?;
    m.add_function(wrap_pyfunction!(screen_lambda_seq, m)?)?;
    m.add_function(wrap_pyfunction!(screen_transform, m)?)?;
    m.add_function(wrap_pyfunction!(screen_search, m)?)?;
    m.add_function(wrap_pyfunction!(screen_pareto_fronts, m)?)?;
    Ok(())
}

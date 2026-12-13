//! Python bindings for `caliper-voi` (value of information of candidate tests).
//!
//! `VoiCurves` holds the posterior's response curves (arrays shaped as in
//! `caliper_voi::Curves`: coef (N, G, M), ec and alpha (N, M), slope (M),
//! media (G, M, T)). `voi_rank` runs the preposterior analysis of several
//! candidate measurements against one budget decision; `voi_decide` gives
//! the decision for given draw weights (after a real readout). Work runs
//! without the GIL.

use caliper_voi as cv;
use numpy::{AllowTypeChange, PyArray1, PyArrayLikeDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

type Arr<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;

fn err(e: cv::VoiError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn flat(x: &Arr<'_>) -> Vec<f64> {
    let v = x.as_array();
    match v.as_slice() {
        Some(s) => s.to_vec(),
        None => v.iter().copied().collect(),
    }
}

fn shape_of(x: &Arr<'_>, want: usize, what: &str) -> PyResult<Vec<usize>> {
    let s = x.shape().to_vec();
    if s.len() != want {
        return Err(PyValueError::new_err(format!(
            "{what} must have {want} dimensions, got shape {s:?}"
        )));
    }
    Ok(s)
}

fn arr<'py>(py: Python<'py>, v: Vec<f64>, shape: Vec<usize>) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape(shape)?.into_any())
}

#[pyclass(module = "_caliper_engine", name = "VoiCurves", frozen)]
pub struct VoiCurves {
    inner: cv::Curves,
}

#[pymethods]
impl VoiCurves {
    #[new]
    fn new(
        coef: Arr<'_>,
        ec: Arr<'_>,
        alpha: Arr<'_>,
        slope: Arr<'_>,
        media: Arr<'_>,
        window: usize,
    ) -> PyResult<Self> {
        let c = shape_of(&coef, 3, "coef")?;
        let md = shape_of(&media, 3, "media")?;
        let (n, g, m) = (c[0], c[1], c[2]);
        if md[0] != g || md[1] != m {
            return Err(PyValueError::new_err(format!(
                "media must be (geos, channels, weeks) = ({g}, {m}, T), got {md:?}"
            )));
        }
        let inner = cv::Curves::new(
            n,
            g,
            m,
            md[2],
            window,
            flat(&coef),
            flat(&ec),
            flat(&alpha),
            flat(&slope),
            flat(&media),
        )
        .map_err(err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn shape(&self) -> (usize, usize, usize, usize) {
        let c = &self.inner;
        (c.n_draws, c.n_geos, c.n_channels, c.n_weeks)
    }

    /// Revenue (N, M, K) over weeks [start, end + tail) with each channel at
    /// multiplier k of its plan in [start, end).
    fn decision_table<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        end: usize,
        tail: usize,
        multipliers: Vec<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.inner;
        let k = multipliers.len();
        let t = py
            .detach(|| c.decision_table(start, end, tail, &multipliers))
            .map_err(err)?;
        arr(py, t, vec![c.n_draws, c.n_channels, k])
    }

    /// `(signal, total)` per draw for `changes`, a list of (channel index,
    /// multipliers (G, T)), measured with `weights` (G, T).
    fn signal<'py>(
        &self,
        py: Python<'py>,
        changes: Vec<(usize, Arr<'py>)>,
        weights: Arr<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let c = &self.inner;
        let ch: Vec<cv::Perturbation> = changes
            .iter()
            .map(|(j, m)| cv::Perturbation {
                channel: *j,
                mult: flat(m),
            })
            .collect();
        let w = flat(&weights);
        let (s, t) = py.detach(|| c.signal(&ch, &w)).map_err(err)?;
        Ok((arr(py, s, vec![c.n_draws])?, arr(py, t, vec![c.n_draws])?))
    }

    /// Each draw's revenue from channel j over weeks [a, b) at its plan.
    fn channel_revenue<'py>(
        &self,
        py: Python<'py>,
        j: usize,
        a: usize,
        b: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.inner;
        if j >= c.n_channels {
            return Err(PyValueError::new_err(format!("no channel {j}")));
        }
        let n = c.n_draws;
        arr(py, c.channel_revenue(j, a, b), vec![n])
    }

    /// The same curves with coef[n, g, j] times factor[n, j] (the hook for a
    /// calibrated, wider posterior).
    fn with_channel_factors(&self, factor: Arr<'_>) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .with_channel_factors(&flat(&factor))
                .map_err(err)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn problem(
    table: &Arr<'_>,
    cost: &Arr<'_>,
    allowed: Vec<bool>,
    status_quo: Vec<usize>,
    cap: f64,
    units: usize,
) -> PyResult<(usize, cv::Problem, Vec<f64>)> {
    let t = shape_of(table, 3, "table")?;
    let c = shape_of(cost, 2, "cost")?;
    if c != vec![t[1], t[2]] {
        return Err(PyValueError::new_err(format!(
            "cost must be (channels, levels) = ({}, {}), got {c:?}",
            t[1], t[2]
        )));
    }
    let p =
        cv::Problem::new(t[1], t[2], flat(cost), allowed, status_quo, cap, units).map_err(err)?;
    Ok((t[0], p, flat(table)))
}

/// The decision maximising the weighted mean profit (weights over draws; None
/// is equal weights). Returns (choice, expected profit, per-draw profit).
#[pyfunction]
#[pyo3(signature = (table, cost, allowed, status_quo, cap, units = 500, weights = None))]
#[allow(clippy::too_many_arguments)]
fn voi_decide<'py>(
    py: Python<'py>,
    table: Arr<'py>,
    cost: Arr<'py>,
    allowed: Vec<bool>,
    status_quo: Vec<usize>,
    cap: f64,
    units: usize,
    weights: Option<Arr<'py>>,
) -> PyResult<(Vec<usize>, f64, Bound<'py, PyAny>)> {
    let (n, p, tab) = problem(&table, &cost, allowed, status_quo, cap, units)?;
    let w = match weights {
        Some(w) => {
            let mut v = flat(&w);
            if v.len() != n || v.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(PyValueError::new_err(
                    "weights need one non-negative value per draw",
                ));
            }
            let z: f64 = v.iter().sum();
            if z <= 0.0 {
                return Err(PyValueError::new_err("weights sum to zero"));
            }
            v.iter_mut().for_each(|x| *x /= z);
            v
        }
        None => vec![1.0 / n as f64; n],
    };
    let (choice, exp, per) = py
        .detach(|| -> cv::Result<_> {
            let u = cv::Utilities::new(&tab, &p)?;
            let v = u.mean_value(&w);
            let d = p.optimise(&v);
            let per: Vec<f64> = (0..n).map(|i| u.of(i, &d)).collect();
            Ok((d.clone(), p.profit(&v, &d), per))
        })
        .map_err(err)?;
    Ok((choice, exp, arr(py, per, vec![n])?))
}

fn measurement<'py>(d: &Bound<'py, PyDict>) -> PyResult<cv::Measurement> {
    let get = |k: &str| -> PyResult<Bound<'py, PyAny>> {
        d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("a measurement needs {k:?}")))
    };
    let signal: Arr<'py> = get("signal")?.extract()?;
    let carry: Vec<f64> = match d.get_item("carry")? {
        Some(c) if !c.is_none() => c.extract()?,
        _ => vec![1.0],
    };
    let channels: Vec<usize> = match d.get_item("channels")? {
        Some(c) if !c.is_none() => c.extract()?,
        _ => Vec::new(),
    };
    let m = cv::Measurement {
        signal: flat(&signal),
        se: get("se")?.extract()?,
        carry,
        channels,
        above_only: match d.get_item("above_only")? {
            Some(c) if !c.is_none() => c.extract()?,
            _ => false,
        },
        pool: match d.get_item("pool")? {
            Some(c) if !c.is_none() => c.extract()?,
            _ => 0.0,
        },
    };
    if m.signal.iter().any(|v| !v.is_finite())
        || m.carry.is_empty()
        || m.carry.iter().any(|v| !v.is_finite())
        || !(0.0..=1.0).contains(&m.pool)
    {
        return Err(PyValueError::new_err(
            "a measurement needs finite signals, at least one finite carry factor and a pool in [0, 1]",
        ));
    }
    Ok(m)
}

/// The decision after a real readout `y` of `measurement` (a dict with
/// `signal`, `se`, `carry`; `se` is the readout's own), by the same rule the
/// ranking assumed: reweighting, or the linear Gaussian update below `min_ess`
/// effective draws. Returns choice, expected profit, the posterior mean
/// revenue per option (M, K), the effective draws, the method and the weights
/// (None for the linear rule).
#[pyfunction]
#[pyo3(signature = (table, cost, allowed, status_quo, cap, measurement, y, units = 500, min_ess = 0.0))]
#[allow(clippy::too_many_arguments)]
fn voi_update<'py>(
    py: Python<'py>,
    table: Arr<'py>,
    cost: Arr<'py>,
    allowed: Vec<bool>,
    status_quo: Vec<usize>,
    cap: f64,
    measurement: Bound<'py, PyDict>,
    y: f64,
    units: usize,
    min_ess: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (n, p, tab) = problem(&table, &cost, allowed, status_quo, cap, units)?;
    let meas = self::measurement(&measurement)?;
    if meas.signal.len() != n
        || !(meas.se.is_finite() && meas.se > 0.0)
        || !y.is_finite()
        || meas.channels.iter().any(|&c| c >= p.n_channels)
    {
        return Err(PyValueError::new_err(
            "the measurement needs one signal per draw, a positive se, a finite readout \
             and channels in range",
        ));
    }
    let (m, k) = (p.n_channels, p.n_levels);
    let (d, up, exp) = py
        .detach(|| -> cv::Result<_> {
            let u = cv::Utilities::new(&tab, &p)?;
            let (d, up) = cv::decide_after(&u, &meas, y, min_ess);
            let exp = p.profit(&up.value, &d);
            Ok((d, up, exp))
        })
        .map_err(err)?;
    let out = PyDict::new(py);
    out.set_item("choice", d)?;
    out.set_item("expected_profit", exp)?;
    out.set_item("value", arr(py, up.value, vec![m, k])?)?;
    out.set_item("ess", up.ess)?;
    out.set_item(
        "method",
        if up.weights.is_some() {
            "reweight"
        } else {
            "linear"
        },
    )?;
    match up.weights {
        Some(w) => out.set_item("weights", arr(py, w, vec![n])?)?,
        None => out.set_item("weights", py.None())?,
    }
    Ok(out)
}

/// Preposterior ranking. `measurements`: a list of dicts with `signal` (N,),
/// `se` and `carry` (quantiles of the window factor). Returns today's decision,
/// the value of perfect information and one result dict per measurement.
#[pyfunction]
#[pyo3(signature = (table, cost, allowed, status_quo, cap, measurements, units = 500, n_outer = 512, seed = 0, change_threshold = 0.0, gain_threshold = 0.0, min_ess = 0.0))]
#[allow(clippy::too_many_arguments)]
fn voi_rank<'py>(
    py: Python<'py>,
    table: Arr<'py>,
    cost: Arr<'py>,
    allowed: Vec<bool>,
    status_quo: Vec<usize>,
    cap: f64,
    measurements: Bound<'py, PyList>,
    units: usize,
    n_outer: usize,
    seed: u64,
    change_threshold: f64,
    gain_threshold: f64,
    min_ess: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (n, p, tab) = problem(&table, &cost, allowed, status_quo, cap, units)?;
    let mut meas = Vec::new();
    for item in measurements.iter() {
        meas.push(measurement(item.cast::<PyDict>()?)?);
    }
    let opt = cv::Options {
        n_outer,
        seed,
        change_threshold,
        gain_threshold,
        min_ess,
    };
    let (d0, prior_profit, vpi, results) = py
        .detach(|| -> cv::Result<_> {
            let u = cv::Utilities::new(&tab, &p)?;
            let d0 = u.prior_decision();
            let w = vec![1.0 / n as f64; n];
            let prior_profit = p.profit(&u.mean_value(&w), &d0);
            let vpi = cv::evpi(&u, &d0);
            let mut out = Vec::new();
            for m in &meas {
                out.push(cv::evsi(&u, &d0, m, &opt)?);
            }
            Ok((d0, prior_profit, vpi, out))
        })
        .map_err(err)?;
    let out = PyDict::new(py);
    out.set_item("decision", d0)?;
    out.set_item("expected_profit", prior_profit)?;
    out.set_item("evpi", vpi.0)?;
    out.set_item("evpi_se", vpi.1)?;
    let list = PyList::empty(py);
    for r in results {
        let d = PyDict::new(py);
        // the realised gain is the value: it stays unbiased when the update
        // falls back to the product rule (not exact Bayes); the posterior gain
        // is kept as a check
        d.set_item("evsi", r.evsi)?;
        d.set_item("evsi_se", r.evsi_se)?;
        d.set_item("evsi_posterior", r.evsi_posterior)?;
        d.set_item("evsi_posterior_se", r.evsi_posterior_se)?;
        d.set_item("p_change", r.p_change)?;
        d.set_item("p_change_se", r.p_change_se)?;
        d.set_item("mean_shift", r.mean_shift)?;
        d.set_item("p_up", r.p_up)?;
        d.set_item("p_down", r.p_down)?;
        d.set_item("ess_median", r.ess_median)?;
        d.set_item("ess_p10", r.ess_p10)?;
        d.set_item("p_linear", r.p_linear)?;
        d.set_item("n_outer", r.n_outer)?;
        list.append(d)?;
    }
    out.set_item("results", list)?;
    Ok(out)
}

/// The flighting readout (staggered flighting between groups A and B).
#[pyfunction]
#[pyo3(signature = (a, b, signs, n_pre, pretest_len, level = 0.9, min_placebos = 2))]
#[allow(clippy::too_many_arguments)]
fn voi_contrast_readout<'py>(
    py: Python<'py>,
    a: Vec<f64>,
    b: Vec<f64>,
    signs: Vec<f64>,
    n_pre: usize,
    pretest_len: usize,
    level: f64,
    min_placebos: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let r = cv::contrast_readout(&a, &b, &signs, n_pre, pretest_len, level, min_placebos)
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("estimate", r.estimate)?;
    d.set_item("ratio", r.ratio)?;
    d.set_item("scale", r.scale)?;
    d.set_item("df", r.df)?;
    d.set_item("lower", r.lower)?;
    d.set_item("upper", r.upper)?;
    d.set_item("n_placebos", r.n_placebos)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VoiCurves>()?;
    m.add_function(wrap_pyfunction!(voi_decide, m)?)?;
    m.add_function(wrap_pyfunction!(voi_rank, m)?)?;
    m.add_function(wrap_pyfunction!(voi_update, m)?)?;
    m.add_function(wrap_pyfunction!(voi_contrast_readout, m)?)?;
    m.add("VOI_ENGINE_VERSION", cv::VOI_ENGINE_VERSION)?;
    Ok(())
}

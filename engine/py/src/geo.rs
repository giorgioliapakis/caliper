//! Python bindings for `caliper-geo` (geo experiment design and readout).
//!
//! Panels are 2-D arrays shaped `(date, geo)` like meridian-geox's, geos in
//! the order the caller sorted them (the service sorts by name). Masks are
//! `(design, geo)` integer arrays: 0 control, k for cell k. Configs cross as
//! JSON (`caliper_geo::design::DesignConfig`, `analysis::AnalysisConfig`).
//! Heavy work runs without the GIL, in parallel.

use caliper_geo::analysis::{self, AnalysisConfig, ReadoutData};
use caliper_geo::design::{self, DesignConfig, DesignData, DesignResult};
use caliper_geo::{
    Estimate, ExperimentType, GeoError, Masks, Panel, TestType, candidates, classic, cluster,
    quality, ratio, sobol, tbr, trimmed_match,
};
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1, PyArrayLike2, PyArrayMethods,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

type F2<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
type U2<'py> = PyArrayLike2<'py, u32, AllowTypeChange>;
type F1<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type U1<'py> = PyArrayLike1<'py, u32, AllowTypeChange>;

type CandidatesOut<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyArray1<u32>>>);

fn err(e: GeoError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn panel(x: &F2<'_>) -> PyResult<Panel> {
    let shape = x.shape();
    let view = x.as_array();
    let data: Vec<f64> = view.iter().copied().collect(); // logical (row-major) order
    finite("panel", &data, shape[1])?;
    Panel::from_time_major(&data, shape[0], shape[1]).map_err(err)
}

/// Reject NaN and infinite values, naming the first (row, column).
fn finite(what: &str, data: &[f64], cols: usize) -> PyResult<()> {
    if let Some(i) = data.iter().position(|v| !v.is_finite()) {
        let (r, c) = i.checked_div(cols).map_or((i, 0), |r| (r, i % cols));
        return Err(PyValueError::new_err(format!(
            "{what} has a missing or infinite value at row {r}, column {c} ({})",
            data[i]
        )));
    }
    Ok(())
}

fn masks(x: &U2<'_>) -> PyResult<Masks> {
    let shape = x.shape();
    let data: Vec<u32> = x.as_array().iter().copied().collect();
    if shape[1] == 0 {
        return Err(PyValueError::new_err("masks need at least one geo"));
    }
    Masks::new(data, shape[1]).map_err(err)
}

fn vec1<T: Copy + numpy::Element>(x: &PyArrayLike1<'_, T, AllowTypeChange>) -> Vec<T> {
    x.as_array().iter().copied().collect()
}

fn test_type(s: &str) -> PyResult<TestType> {
    match s {
        "two_sided" => Ok(TestType::TwoSided),
        "one_sided" => Ok(TestType::OneSided),
        o => Err(PyValueError::new_err(format!("unknown test_type {o:?}"))),
    }
}

fn experiment_type(s: &str) -> PyResult<ExperimentType> {
    match s {
        "holdback" => Ok(ExperimentType::Holdback),
        "go_dark" => Ok(ExperimentType::GoDark),
        "heavy_up" => Ok(ExperimentType::HeavyUp),
        o => Err(PyValueError::new_err(format!(
            "unknown experiment_type {o:?}"
        ))),
    }
}

fn arr2<'py>(
    py: Python<'py>,
    v: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape([rows, cols])?.into_any())
}

fn arr2u<'py>(
    py: Python<'py>,
    v: Vec<u32>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape([rows, cols])?.into_any())
}

fn estimate<'py>(py: Python<'py>, e: &Estimate) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("point_estimate", e.point_estimate)?;
    d.set_item("lower_bound", e.lower_bound)?;
    d.set_item("upper_bound", e.upper_bound)?;
    d.set_item("standard_deviation", e.standard_deviation)?;
    d.set_item("p_value", e.p_value)?;
    Ok(d)
}

fn rows3<'py>(py: Python<'py>, r: &[[f64; 3]]) -> PyResult<Bound<'py, PyAny>> {
    arr2(py, r.iter().flatten().copied().collect(), r.len(), 3)
}

fn tbr_dict<'py>(py: Python<'py>, a: &tbr::TbrAnalysis) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("lift", estimate(py, &a.lift)?)?;
    d.set_item("percent_lift", estimate(py, &a.percent_lift)?)?;
    match &a.icpd {
        Some(e) => d.set_item("icpd", estimate(py, e)?)?,
        None => d.set_item("icpd", py.None())?,
    }
    d.set_item("cumulative_lift", rows3(py, &a.cumulative_lift)?)?;
    match &a.cumulative_icpd {
        Some(r) => d.set_item("cumulative_icpd", rows3(py, r)?)?,
        None => d.set_item("cumulative_icpd", py.None())?,
    }
    let cf: Vec<f64> = a.counterfactual.iter().flatten().copied().collect();
    d.set_item("counterfactual", arr2(py, cf, a.counterfactual.len(), 4)?)?;
    d.set_item("pointwise", rows3(py, &a.pointwise)?)?;
    match &a.counterfactual_spend {
        Some(v) => d.set_item("counterfactual_spend", v.clone().into_pyarray(py))?,
        None => d.set_item("counterfactual_spend", py.None())?,
    }
    d.set_item("rmse", a.rmse)?;
    d.set_item("n_placebos", a.n_placebos)?;
    d.set_item("n_treatment_geos", a.n_treatment_geos)?;
    Ok(d)
}

/// Out-of-sample R², shape `(design, cell)`: fit on `pre`, score on `val`.
#[pyfunction]
#[pyo3(signature = (pre, val, masks_, cells = vec![1]))]
fn geo_r2<'py>(
    py: Python<'py>,
    pre: F2<'py>,
    val: F2<'py>,
    masks_: U2<'py>,
    cells: Vec<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let (p, v, m) = (panel(&pre)?, panel(&val)?, masks(&masks_)?);
    let n = m.len();
    let out = py
        .detach(|| tbr::r2_scores(&p, &v, &m, &cells))
        .map_err(err)?;
    arr2(py, out, n, cells.len())
}

/// Design-aware placebo MDE (`tbr.get_mde`).
#[pyfunction]
#[pyo3(signature = (pre, val, masks_, z_score_sum, cells = vec![1], test_type_ = "two_sided"))]
fn geo_mde<'py>(
    py: Python<'py>,
    pre: F2<'py>,
    val: F2<'py>,
    masks_: U2<'py>,
    z_score_sum: f64,
    cells: Vec<u32>,
    test_type_: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (p, v, m) = (panel(&pre)?, panel(&val)?, masks(&masks_)?);
    let tt = test_type(test_type_)?;
    let r = py
        .detach(|| tbr::mde(&p, &v, &m, z_score_sum, &cells, tt))
        .map_err(err)?;
    let d = PyDict::new(py);
    let (n, k, t) = (r.n_designs, r.n_cells, r.n_time);
    d.set_item("mde_abs", arr2(py, r.mde_abs, n, k)?)?;
    d.set_item("mde_pct", arr2(py, r.mde_pct, n, k)?)?;
    d.set_item("p_value", arr2(py, r.p_value, n, k)?)?;
    d.set_item(
        "observed",
        PyArray1::from_vec(py, r.observed).reshape([n, k, t])?,
    )?;
    d.set_item(
        "counterfactual",
        PyArray1::from_vec(py, r.counterfactual).reshape([n, k, t])?,
    )?;
    Ok(d)
}

/// Slope-similarity filter (`tbr.check_slope_similarity`).
#[pyfunction]
fn geo_slope_similarity<'py>(
    py: Python<'py>,
    masks_: U2<'py>,
    conversions: F2<'py>,
    spend: F2<'py>,
    tolerance: f64,
    cell: u32,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let (m, c, s) = (masks(&masks_)?, panel(&conversions)?, panel(&spend)?);
    let out = py
        .detach(|| tbr::slope_similarity(&m, &c, &s, tolerance, cell))
        .map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// TBR readout of one cell with given placebos (`tbr.analyze`).
#[pyfunction]
#[pyo3(signature = (pretest, n_val, test, treatment_mask, placebo_masks, alpha, experiment_type_, test_type_ = "two_sided", cell = 1, pretest_spend = None, test_spend = None))]
#[allow(clippy::too_many_arguments)]
fn geo_tbr_analyze<'py>(
    py: Python<'py>,
    pretest: F2<'py>,
    n_val: usize,
    test: F2<'py>,
    treatment_mask: U1<'py>,
    placebo_masks: U2<'py>,
    alpha: f64,
    experiment_type_: &str,
    test_type_: &str,
    cell: u32,
    pretest_spend: Option<F2<'py>>,
    test_spend: Option<F2<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let pre = panel(&pretest)?;
    let tst = panel(&test)?;
    let mask = vec1(&treatment_mask);
    let pl = masks(&placebo_masks)?;
    let ps = pretest_spend.as_ref().map(panel).transpose()?;
    let ts = test_spend.as_ref().map(panel).transpose()?;
    let et = experiment_type(experiment_type_)?;
    let tt = test_type(test_type_)?;
    let a = py
        .detach(|| {
            tbr::analyze(&tbr::AnalyzeInput {
                pretest: &pre,
                n_val,
                test: &tst,
                treatment_mask: &mask,
                placebo_masks: &pl,
                alpha,
                experiment_type: et,
                test_type: tt,
                cell,
                pretest_spend: ps.as_ref(),
                test_spend: ts.as_ref(),
            })
        })
        .map_err(err)?;
    tbr_dict(py, &a)
}

/// Classic TBR on group totals (matched_markets `TBR.summary(report='all')`).
#[pyfunction]
#[pyo3(signature = (pre_treatment, pre_control, test_treatment, test_control, level = 0.9, tails = 1, threshold = 0.0))]
#[allow(clippy::too_many_arguments)]
fn geo_classic_tbr<'py>(
    py: Python<'py>,
    pre_treatment: F1<'py>,
    pre_control: F1<'py>,
    test_treatment: F1<'py>,
    test_control: F1<'py>,
    level: f64,
    tails: u8,
    threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let r = classic::classic_tbr(
        &vec1(&pre_treatment),
        &vec1(&pre_control),
        &vec1(&test_treatment),
        &vec1(&test_control),
        level,
        tails,
        threshold,
    )
    .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("intercept", r.intercept)?;
    d.set_item("slope", r.slope)?;
    d.set_item("sigma2", r.sigma2)?;
    d.set_item("df", r.df)?;
    for (name, f) in [
        (
            "estimate",
            (|x: &classic::ClassicTbrRow| x.estimate) as fn(&classic::ClassicTbrRow) -> f64,
        ),
        ("precision", |x| x.precision),
        ("lower", |x| x.lower),
        ("upper", |x| x.upper),
        ("scale", |x| x.scale),
        ("probability", |x| x.probability),
    ] {
        d.set_item(
            name,
            r.rows.iter().map(f).collect::<Vec<f64>>().into_pyarray(py),
        )?;
    }
    Ok(d)
}

/// The ratio readout on group totals (pre-test then test; D276).
#[pyfunction]
#[pyo3(signature = (treatment, control, n_pre, pretest_len, level = 0.9, tails = 2, min_placebos = 2))]
#[allow(clippy::too_many_arguments)]
fn geo_ratio_readout<'py>(
    py: Python<'py>,
    treatment: F1<'py>,
    control: F1<'py>,
    n_pre: usize,
    pretest_len: usize,
    level: f64,
    tails: u8,
    min_placebos: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let r = ratio::ratio_readout(
        &vec1(&treatment),
        &vec1(&control),
        n_pre,
        pretest_len,
        level,
        tails,
        min_placebos,
    )
    .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("ratio", r.ratio)?;
    d.set_item("pretest_len", r.pretest_len)?;
    for (name, f) in [
        (
            "estimate",
            (|x: &ratio::RatioRow| x.estimate) as fn(&ratio::RatioRow) -> f64,
        ),
        ("counterfactual", |x| x.counterfactual),
        ("lower", |x| x.lower),
        ("upper", |x| x.upper),
        ("scale", |x| x.scale),
        ("df", |x| x.df),
        ("p_value", |x| x.p_value),
        ("n_placebos", |x| x.n_placebos as f64),
    ] {
        d.set_item(
            name,
            r.rows.iter().map(f).collect::<Vec<f64>>().into_pyarray(py),
        )?;
    }
    Ok(d)
}

/// The counterfactual total of a spend series by the ratio readout's rule.
#[pyfunction]
fn geo_ratio_counterfactual(
    treatment: Vec<f64>,
    control: Vec<f64>,
    n_pre: usize,
    pretest_len: usize,
) -> PyResult<f64> {
    ratio::ratio_counterfactual(&treatment, &control, n_pre, pretest_len).map_err(err)
}

/// The first `n` points of a 1-D scrambled Sobol' sequence from scipy's
/// scramble draws (`shift_bits` length `bits`, `ltm` `bits x bits`).
#[pyfunction]
#[pyo3(signature = (n, shift_bits, ltm, bits = 30))]
fn geo_sobol<'py>(
    py: Python<'py>,
    n: usize,
    shift_bits: Vec<u8>,
    ltm: Vec<u8>,
    bits: u32,
) -> PyResult<Bound<'py, PyDict>> {
    if shift_bits.len() != bits as usize || ltm.len() != (bits * bits) as usize {
        return Err(PyValueError::new_err("shift_bits/ltm don't match bits"));
    }
    let s = sobol::Sobol1d::from_scramble(bits, &shift_bits, &ltm);
    let d = PyDict::new(py);
    let (sv, shift) = s.parts();
    d.set_item("sv", sv.to_vec().into_pyarray(py))?;
    d.set_item("shift", shift)?;
    d.set_item("points", s.first(n).into_pyarray(py))?;
    Ok(d)
}

/// Stratum positions for a candidate (`get_minimal_discrepancy_stratum_labels`).
#[pyfunction]
fn geo_stratum_sequence<'py>(
    py: Python<'py>,
    offset: usize,
    stratum_counts: Vec<usize>,
    sobol_seq: F1<'py>,
    seq_length: usize,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let s = vec1(&sobol_seq);
    if offset + seq_length > s.len() {
        return Err(PyValueError::new_err(
            "offset + seq_length exceeds the sequence",
        ));
    }
    Ok(candidates::stratum_sequence(offset, &stratum_counts, &s, seq_length).into_pyarray(py))
}

/// `get_stratified_geo_sequence` then `compute_mask_maximizing_conversions`.
#[pyfunction]
fn geo_stratified_mask<'py>(
    py: Python<'py>,
    stratum_seq: U1<'py>,
    permutation: Vec<usize>,
    geo_strata: U1<'py>,
    geo_conversions: F1<'py>,
    max_conversions_per_cell: f64,
    num_cells: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let seq = vec1(&stratum_seq);
    let strata = vec1(&geo_strata);
    let conv = vec1(&geo_conversions);
    let n = strata.len();
    if seq.len() != n
        || permutation.len() != n
        || conv.len() != n
        || permutation.iter().any(|&g| g >= n)
    {
        return Err(PyValueError::new_err(
            "inputs must all have one entry per geo",
        ));
    }
    let geos = candidates::stratified_geo_sequence(&seq, &permutation, &strata);
    let g_strata: Vec<u32> = geos.iter().map(|&g| strata[g]).collect();
    let mask = candidates::mask_maximizing_conversions(
        &geos,
        &g_strata,
        &conv,
        max_conversions_per_cell,
        num_cells,
    );
    let d = PyDict::new(py);
    d.set_item("geos", geos.into_pyarray(py))?;
    d.set_item("mask", mask.into_pyarray(py))?;
    Ok(d)
}

/// Clustering features, shape `(geo, 5)` (`cluster_geos`, before standardising).
#[pyfunction]
fn geo_cluster_features<'py>(py: Python<'py>, train: F2<'py>) -> PyResult<Bound<'py, PyAny>> {
    let p = panel(&train)?;
    let n = p.n_geo();
    arr2(py, cluster::geo_features(&p), n, cluster::N_FEATURES)
}

/// `jax.nn.standardize(x, axis=0)`.
#[pyfunction]
fn geo_standardize<'py>(py: Python<'py>, x: F2<'py>) -> PyResult<Bound<'py, PyAny>> {
    let shape = x.shape().to_vec();
    let v: Vec<f64> = x.as_array().iter().copied().collect();
    arr2(py, cluster::standardize(&v, shape[1]), shape[0], shape[1])
}

/// Lloyd steps from given means (`jaxkd.extras.k_means_optimize`).
#[pyfunction]
fn geo_kmeans_optimize<'py>(
    py: Python<'py>,
    points: F2<'py>,
    initial_means: F2<'py>,
    steps: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray1<u32>>)> {
    let ps = points.shape().to_vec();
    let ms = initial_means.shape().to_vec();
    if ps[1] != ms[1] {
        return Err(PyValueError::new_err(
            "points and means differ in dimension",
        ));
    }
    let p: Vec<f64> = points.as_array().iter().copied().collect();
    let m: Vec<f64> = initial_means.as_array().iter().copied().collect();
    let (means, labels) = cluster::kmeans_optimize(&p, ps[1], &m, steps);
    Ok((arr2(py, means, ms[0], ms[1])?, labels.into_pyarray(py)))
}

/// Strata from the training panel (features, k-means++ with `seed`, Lloyd steps).
#[pyfunction]
fn geo_cluster<'py>(
    py: Python<'py>,
    train: F2<'py>,
    k: usize,
    steps: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let p = panel(&train)?;
    let mut rng = caliper_geo::rng::stream(seed, &[caliper_geo::rng::Stream::Clustering as u64]);
    Ok(cluster::cluster_geos(&mut rng, &p, k, steps).into_pyarray(py))
}

/// Leave-one-out outlier gaps and cutoff (`_detect_pretest_date_outliers`).
#[pyfunction]
#[pyo3(signature = (y, t, multiplier = 3.0))]
fn geo_outlier_gaps<'py>(
    py: Python<'py>,
    y: F1<'py>,
    t: F1<'py>,
    multiplier: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let (y, t) = (vec1(&y), vec1(&t));
    finite("y", &y, 0)?;
    finite("t", &t, 0)?;
    if y.len() != t.len() || y.len() < 3 {
        return Err(PyValueError::new_err(
            "y and t need the same length, at least 3",
        ));
    }
    let (g, c) = quality::pretest_outlier_gaps(&y, &t, multiplier);
    Ok((g.into_pyarray(py), c))
}

fn design_config(json: &str) -> PyResult<DesignConfig> {
    serde_json::from_str(json).map_err(|e| PyValueError::new_err(format!("design config: {e}")))
}

fn analysis_config(json: &str) -> PyResult<AnalysisConfig> {
    serde_json::from_str(json).map_err(|e| PyValueError::new_err(format!("analysis config: {e}")))
}

struct DesignInputs {
    conversions: Panel,
    spend: Vec<Option<Panel>>,
    forced: Vec<bool>,
}

fn design_inputs(
    conversions: &F2<'_>,
    spend: &Bound<'_, PyList>,
    forced_control: Vec<bool>,
) -> PyResult<DesignInputs> {
    let conv = panel(conversions)?;
    if forced_control.len() != conv.n_geo() {
        return Err(PyValueError::new_err(
            "forced_control needs one flag per geo",
        ));
    }
    let mut sp = Vec::new();
    for item in spend.iter() {
        if item.is_none() {
            sp.push(None);
        } else {
            let a: F2<'_> = item.extract()?;
            let p = panel(&a)?;
            if p.n_time() != conv.n_time() || p.n_geo() != conv.n_geo() {
                return Err(PyValueError::new_err(
                    "spend panels must match the conversions panel",
                ));
            }
            sp.push(Some(p));
        }
    }
    Ok(DesignInputs {
        conversions: conv,
        spend: sp,
        forced: forced_control,
    })
}

impl DesignInputs {
    fn data(&self, n_cells: usize) -> DesignData<'_> {
        let mut spend: Vec<Option<&Panel>> = self.spend.iter().map(|s| s.as_ref()).collect();
        spend.resize(n_cells.max(spend.len()), None);
        DesignData {
            conversions: &self.conversions,
            spend,
            forced_control: &self.forced,
        }
    }
}

fn design_result<'py>(
    py: Python<'py>,
    r: DesignResult,
    n_geo: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n = r.designs.len();
    let k = r.designs.first().map_or(0, |x| x.cells.len());
    let t = r
        .designs
        .first()
        .and_then(|x| x.cells.first())
        .map_or(0, |c| c.observed.len());
    let masks: Vec<u32> = r.designs.iter().flat_map(|x| x.mask.clone()).collect();
    d.set_item("masks", arr2u(py, masks, n, n_geo)?)?;
    let col = |f: &dyn Fn(&design::CellDesign) -> f64| -> Vec<f64> {
        r.designs
            .iter()
            .flat_map(|x| x.cells.iter().map(f))
            .collect()
    };
    d.set_item("mde", arr2(py, col(&|c| c.mde), n, k)?)?;
    d.set_item("mde_abs", arr2(py, col(&|c| c.mde_abs), n, k)?)?;
    d.set_item("p_value_aa", arr2(py, col(&|c| c.p_value_aa), n, k)?)?;
    d.set_item("r2", arr2(py, col(&|c| c.r2), n, k)?)?;
    d.set_item("budget", arr2(py, col(&|c| c.budget), n, k)?)?;
    d.set_item(
        "design_implied_cpic",
        arr2(py, col(&|c| c.design_implied_cpic), n, k)?,
    )?;
    d.set_item(
        "treatment_conversions_pct",
        arr2(py, col(&|c| c.treatment_conversions_pct), n, k)?,
    )?;
    d.set_item(
        "treatment_geo_count",
        arr2(py, col(&|c| c.treatment_geo_count as f64), n, k)?,
    )?;
    let obs: Vec<f64> = r
        .designs
        .iter()
        .flat_map(|x| x.cells.iter().flat_map(|c| c.observed.clone()))
        .collect();
    let cf: Vec<f64> = r
        .designs
        .iter()
        .flat_map(|x| x.cells.iter().flat_map(|c| c.counterfactual.clone()))
        .collect();
    d.set_item("observed", PyArray1::from_vec(py, obs).reshape([n, k, t])?)?;
    d.set_item(
        "counterfactual",
        PyArray1::from_vec(py, cf).reshape([n, k, t])?,
    )?;
    d.set_item(
        "max_mde",
        r.designs
            .iter()
            .map(|x| x.max_mde)
            .collect::<Vec<f64>>()
            .into_pyarray(py),
    )?;
    match r.geo_strata {
        Some(s) => d.set_item("geo_strata", s.into_pyarray(py))?,
        None => d.set_item("geo_strata", py.None())?,
    }
    d.set_item("n_candidates", r.n_candidates)?;
    d.set_item("n_scored", r.n_scored)?;
    d.set_item("n_passed_r2", r.n_passed_r2)?;
    d.set_item("n_passed_aa", r.n_passed_aa)?;
    d.set_item("warnings", r.warnings)?;
    Ok(d)
}

/// Generate candidate designs. Returns `(masks, geo_strata or None)`.
#[pyfunction]
fn geo_generate_candidates<'py>(
    py: Python<'py>,
    conversions: F2<'py>,
    spend: Bound<'py, PyList>,
    forced_control: Vec<bool>,
    config_json: &str,
) -> PyResult<CandidatesOut<'py>> {
    let cfg = design_config(config_json)?;
    let inp = design_inputs(&conversions, &spend, forced_control)?;
    let (m, s) = py
        .detach(|| design::generate_candidates(&inp.data(cfg.cells.len()), &cfg))
        .map_err(err)?;
    let (n, g) = (m.len(), m.n_geo());
    Ok((
        arr2u(py, m.into_vec(), n, g)?,
        s.map(|s| s.into_pyarray(py)),
    ))
}

/// Score a given candidate set: R² screen, MDE, filters, budgets, ranking.
#[pyfunction]
fn geo_score_candidates<'py>(
    py: Python<'py>,
    conversions: F2<'py>,
    spend: Bound<'py, PyList>,
    forced_control: Vec<bool>,
    config_json: &str,
    candidates_: U2<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = design_config(config_json)?;
    let inp = design_inputs(&conversions, &spend, forced_control)?;
    let m = masks(&candidates_)?;
    let g = inp.conversions.n_geo();
    let r = py
        .detach(|| design::score_candidates(&inp.data(cfg.cells.len()), &cfg, &m))
        .map_err(err)?;
    design_result(py, r, g)
}

/// The whole design search.
#[pyfunction]
fn geo_run_design<'py>(
    py: Python<'py>,
    conversions: F2<'py>,
    spend: Bound<'py, PyList>,
    forced_control: Vec<bool>,
    config_json: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = design_config(config_json)?;
    let inp = design_inputs(&conversions, &spend, forced_control)?;
    let g = inp.conversions.n_geo();
    let r = py
        .detach(|| design::run_design(&inp.data(cfg.cells.len()), &cfg))
        .map_err(err)?;
    design_result(py, r, g)
}

/// Placebo designs for a readout (`analysis._get_placebo_masks`).
#[pyfunction]
#[pyo3(signature = (conversions, spend, forced_control, treatment_mask, geo_strata, config_json))]
fn geo_placebo_masks<'py>(
    py: Python<'py>,
    conversions: F2<'py>,
    spend: Bound<'py, PyList>,
    forced_control: Vec<bool>,
    treatment_mask: U1<'py>,
    geo_strata: Option<U1<'py>>,
    config_json: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = analysis_config(config_json)?;
    let inp = design_inputs(&conversions, &spend, forced_control)?;
    let mask = vec1(&treatment_mask);
    let strata = geo_strata.as_ref().map(vec1);
    let r = py
        .detach(|| {
            analysis::placebo_masks(&inp.data(cfg.cells.len()), &mask, strata.as_deref(), &cfg)
        })
        .map_err(err)?;
    let d = PyDict::new(py);
    let n = r.r2.len();
    d.set_item("masks", arr2u(py, r.masks, n, r.n_geo)?)?;
    d.set_item("r2", r.r2.into_pyarray(py))?;
    d.set_item("n_generated", r.n_generated)?;
    d.set_item("n_valid", r.n_valid)?;
    d.set_item("warnings", r.warnings)?;
    Ok(d)
}

/// Screen given placebo candidates (over the geos `keep`, the non-treatment
/// geos) by R² and expand the best to full assignments.
#[pyfunction]
fn geo_select_placebos<'py>(
    py: Python<'py>,
    train: F2<'py>,
    eval: F2<'py>,
    generated: U2<'py>,
    treatment_mask: U1<'py>,
    keep: Vec<usize>,
    config_json: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = analysis_config(config_json)?;
    let (t, e, g) = (panel(&train)?, panel(&eval)?, masks(&generated)?);
    let mask = vec1(&treatment_mask);
    if keep.len() != g.n_geo() || keep.iter().any(|&k| k >= mask.len()) {
        return Err(PyValueError::new_err(
            "keep needs one in-range geo index per candidate column",
        ));
    }
    let r = py
        .detach(|| analysis::select_placebos(&t, &e, &g, &mask, &keep, &cfg))
        .map_err(err)?;
    let d = PyDict::new(py);
    let n = r.r2.len();
    d.set_item("masks", arr2u(py, r.masks, n, r.n_geo)?)?;
    d.set_item("r2", r.r2.into_pyarray(py))?;
    d.set_item("n_generated", r.n_generated)?;
    d.set_item("n_valid", r.n_valid)?;
    d.set_item("warnings", r.warnings)?;
    Ok(d)
}

/// Read every cell against the same placebos. `spend` is a list (one per
/// cell) of `None` or `(pretest_spend, test_spend)`.
#[pyfunction]
fn geo_readout<'py>(
    py: Python<'py>,
    pretest: F2<'py>,
    test: F2<'py>,
    spend: Bound<'py, PyList>,
    treatment_mask: U1<'py>,
    placebo_masks: U2<'py>,
    config_json: &str,
) -> PyResult<Bound<'py, PyList>> {
    let cfg = analysis_config(config_json)?;
    let pre = panel(&pretest)?;
    let tst = panel(&test)?;
    let mut sp: Vec<Option<(Panel, Panel)>> = Vec::new();
    for item in spend.iter() {
        if item.is_none() {
            sp.push(None);
        } else {
            let (a, b): (F2<'_>, F2<'_>) = item.extract()?;
            sp.push(Some((panel(&a)?, panel(&b)?)));
        }
    }
    let mask = vec1(&treatment_mask);
    let pl = masks(&placebo_masks)?;
    let out = py
        .detach(|| {
            let data = ReadoutData {
                pretest: &pre,
                test: &tst,
                spend: sp.iter().map(|s| s.as_ref().map(|(a, b)| (a, b))).collect(),
            };
            analysis::readout(&data, &mask, &pl, &cfg)
        })
        .map_err(err)?;
    let list = PyList::empty(py);
    for a in &out {
        list.append(tbr_dict(py, a)?)?;
    }
    Ok(list)
}

/// `_fit_linear_regression`: `(intercept, slope)`, slope clamped at 0.
#[pyfunction]
fn geo_fit_line(x: Vec<f64>, y: Vec<f64>) -> PyResult<(f64, f64)> {
    if x.len() != y.len() || x.is_empty() {
        return Err(PyValueError::new_err(
            "x and y need the same, non-zero length",
        ));
    }
    let (a, b) = tbr::fit_linear_regression(&x, &y);
    Ok((a, b))
}

/// Studentized placebo p-value (`compute_studentized_p_value`).
#[pyfunction]
#[pyo3(signature = (estimate, rmse, t_placebo, test_type_ = "two_sided"))]
fn geo_p_value(estimate: f64, rmse: f64, t_placebo: Vec<f64>, test_type_: &str) -> PyResult<f64> {
    Ok(tbr::studentized_p_value(
        estimate,
        rmse,
        &t_placebo,
        test_type(test_type_)?,
    ))
}

/// Placebo confidence interval (`compute_cis`).
#[pyfunction]
#[pyo3(signature = (estimate, rmse, t_placebo, alpha, test_type_ = "two_sided"))]
fn geo_cis(
    estimate: f64,
    rmse: f64,
    t_placebo: Vec<f64>,
    alpha: f64,
    test_type_: &str,
) -> PyResult<(f64, f64)> {
    if t_placebo.is_empty() {
        return Err(PyValueError::new_err("t_placebo is empty"));
    }
    Ok(tbr::compute_cis(
        estimate,
        rmse,
        &t_placebo,
        alpha,
        test_type(test_type_)?,
    ))
}

/// Percent lift on the log scale (`get_percent_lift`).
#[pyfunction]
#[pyo3(signature = (y_test, y_pred, log_rmse, y_test_placebos, y_pred_placebos, placebo_log_rmses, alpha, experiment_type_, test_type_ = "two_sided"))]
#[allow(clippy::too_many_arguments)]
fn geo_percent_lift<'py>(
    py: Python<'py>,
    y_test: f64,
    y_pred: f64,
    log_rmse: f64,
    y_test_placebos: Vec<f64>,
    y_pred_placebos: Vec<f64>,
    placebo_log_rmses: Vec<f64>,
    alpha: f64,
    experiment_type_: &str,
    test_type_: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let n = y_test_placebos.len();
    if n == 0 || y_pred_placebos.len() != n || placebo_log_rmses.len() != n {
        return Err(PyValueError::new_err(
            "placebo arrays need the same, non-zero length",
        ));
    }
    let e = tbr::percent_lift(
        y_test,
        y_pred,
        log_rmse,
        &y_test_placebos,
        &y_pred_placebos,
        &placebo_log_rmses,
        alpha,
        experiment_type(experiment_type_)?,
        test_type(test_type_)?,
    );
    estimate(py, &e)
}

/// Trimmed match (google/trimmed_match `estimator.TrimmedMatch(...).Report(...)`).
#[pyfunction]
#[pyo3(signature = (delta_response, delta_cost, max_trim_rate = 0.25, confidence = 0.8, trim_rate = -1.0))]
fn geo_trimmed_match<'py>(
    py: Python<'py>,
    delta_response: Vec<f64>,
    delta_cost: Vec<f64>,
    max_trim_rate: f64,
    confidence: f64,
    trim_rate: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let r = py
        .detach(|| {
            trimmed_match::TrimmedMatch::new(&delta_response, &delta_cost, max_trim_rate)?
                .report(confidence, trim_rate)
        })
        .map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("estimate", r.estimate)?;
    d.set_item("std_error", r.std_error)?;
    d.set_item("trim_rate", r.trim_rate)?;
    d.set_item("confidence", r.confidence)?;
    d.set_item("normal_quantile", r.normal_quantile)?;
    d.set_item("conf_interval_low", r.conf_interval_low)?;
    d.set_item("conf_interval_up", r.conf_interval_up)?;
    d.set_item("epsilons", r.epsilons.into_pyarray(py))?;
    d.set_item("trimmed_pairs", r.trimmed_pairs)?;
    let c = &r.candidate_results;
    d.set_item(
        "candidate_trim_rate",
        c.iter()
            .map(|x| x.trim_rate)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    d.set_item(
        "candidate_iroas",
        c.iter()
            .map(|x| x.iroas)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    d.set_item(
        "candidate_std_error",
        c.iter()
            .map(|x| x.std_error)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    Ok(d)
}

/// Geo pairs (`TrimmedMatchGeoXDesign.create_geo_pairs`). `training` is
/// metric x geo totals; returns pair, geo1, geo2 (indices) and distance.
#[pyfunction]
fn geo_pair_geos<'py>(
    py: Python<'py>,
    training: F2<'py>,
    weights: Vec<f64>,
    response: Vec<f64>,
    geo_order: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = training.shape().to_vec();
    if shape[0] != weights.len() || shape[1] != response.len() || geo_order.len() != response.len()
    {
        return Err(PyValueError::new_err(
            "training must be (metric, geo) with one weight per metric and one response and order per geo",
        ));
    }
    let mut seen = vec![false; geo_order.len()];
    for &g in &geo_order {
        if g >= seen.len() || std::mem::replace(&mut seen[g], true) {
            return Err(PyValueError::new_err(
                "geo_order must be a permutation of 0..n_geos",
            ));
        }
    }
    let a = training.as_array();
    let t: Vec<Vec<f64>> = (0..shape[0]).map(|m| a.row(m).to_vec()).collect();
    for row in &t {
        finite("training", row, 0)?;
    }
    finite("response", &response, 0)?;
    let pairs = trimmed_match::pair_geos(&t, &weights, &response, &geo_order);
    let d = PyDict::new(py);
    d.set_item("pair", pairs.iter().map(|p| p.pair).collect::<Vec<_>>())?;
    d.set_item("geo1", pairs.iter().map(|p| p.geo1).collect::<Vec<_>>())?;
    d.set_item("geo2", pairs.iter().map(|p| p.geo2).collect::<Vec<_>>())?;
    d.set_item(
        "distance",
        pairs
            .iter()
            .map(|p| p.distance)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    Ok(d)
}

/// `geo_assignment.binomial_sign_test`.
#[pyfunction]
#[pyo3(signature = (delta_responses, confidence = 0.8))]
fn geo_binomial_sign_test(delta_responses: Vec<f64>, confidence: f64) -> bool {
    trimmed_match::binomial_sign_test(&delta_responses, confidence)
}

/// `scipy.stats.binom.ppf(q, n, 0.5)`.
#[pyfunction]
fn geo_binom_ppf_half(q: f64, n: u64) -> f64 {
    trimmed_match::binom_ppf_half(q, n)
}

/// `geo_assignment.representativeness_test`.
#[pyfunction]
#[pyo3(signature = (geo_values, assignment, min_response_per_group = 0.0, min_number_of_geos_per_group = 1, max_fraction_largest_geo = 1.0))]
fn geo_representativeness_test(
    geo_values: Vec<f64>,
    assignment: Vec<bool>,
    min_response_per_group: f64,
    min_number_of_geos_per_group: usize,
    max_fraction_largest_geo: f64,
) -> PyResult<bool> {
    trimmed_match::representativeness_test(
        &geo_values,
        &assignment,
        min_response_per_group,
        min_number_of_geos_per_group,
        max_fraction_largest_geo,
    )
    .map_err(err)
}

/// Post-analysis totals (`calculate_experiment_results`): incremental
/// response = iROAS x incremental cost, interval swapped when the cost is
/// negative. Returns (estimate, lower, upper).
#[pyfunction]
fn geo_trimmed_match_incremental_response(
    iroas: f64,
    iroas_low: f64,
    iroas_up: f64,
    incremental_cost: f64,
) -> (f64, f64, f64) {
    trimmed_match::incremental_response_from(iroas, iroas_low, iroas_up, incremental_cost)
}

/// `geo_assignment.trimmed_match_aa_test`.
#[pyfunction]
#[pyo3(signature = (delta_responses, delta_spends, confidence = 0.8))]
fn geo_trimmed_match_aa_test(
    delta_responses: Vec<f64>,
    delta_spends: Vec<f64>,
    confidence: f64,
) -> PyResult<bool> {
    trimmed_match::trimmed_match_aa_test(&delta_responses, &delta_spends, confidence).map_err(err)
}

/// Normal quantile (Cephes `ndtri`), for `z_alpha + z_power` in Python.
#[pyfunction]
fn geo_norm_ppf(p: f64) -> f64 {
    caliper_geo::special::norm_ppf(p)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geo_r2, m)?)?;
    m.add_function(wrap_pyfunction!(geo_ratio_readout, m)?)?;
    m.add_function(wrap_pyfunction!(geo_ratio_counterfactual, m)?)?;
    m.add_function(wrap_pyfunction!(geo_trimmed_match, m)?)?;
    m.add_function(wrap_pyfunction!(geo_pair_geos, m)?)?;
    m.add_function(wrap_pyfunction!(geo_binomial_sign_test, m)?)?;
    m.add_function(wrap_pyfunction!(geo_binom_ppf_half, m)?)?;
    m.add_function(wrap_pyfunction!(geo_representativeness_test, m)?)?;
    m.add_function(wrap_pyfunction!(geo_trimmed_match_incremental_response, m)?)?;
    m.add_function(wrap_pyfunction!(geo_trimmed_match_aa_test, m)?)?;
    m.add_function(wrap_pyfunction!(geo_fit_line, m)?)?;
    m.add_function(wrap_pyfunction!(geo_p_value, m)?)?;
    m.add_function(wrap_pyfunction!(geo_cis, m)?)?;
    m.add_function(wrap_pyfunction!(geo_percent_lift, m)?)?;
    m.add_function(wrap_pyfunction!(geo_select_placebos, m)?)?;
    m.add_function(wrap_pyfunction!(geo_mde, m)?)?;
    m.add_function(wrap_pyfunction!(geo_slope_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(geo_tbr_analyze, m)?)?;
    m.add_function(wrap_pyfunction!(geo_classic_tbr, m)?)?;
    m.add_function(wrap_pyfunction!(geo_sobol, m)?)?;
    m.add_function(wrap_pyfunction!(geo_stratum_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(geo_stratified_mask, m)?)?;
    m.add_function(wrap_pyfunction!(geo_cluster_features, m)?)?;
    m.add_function(wrap_pyfunction!(geo_standardize, m)?)?;
    m.add_function(wrap_pyfunction!(geo_kmeans_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(geo_cluster, m)?)?;
    m.add_function(wrap_pyfunction!(geo_outlier_gaps, m)?)?;
    m.add_function(wrap_pyfunction!(geo_generate_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(geo_score_candidates, m)?)?;
    m.add_function(wrap_pyfunction!(geo_run_design, m)?)?;
    m.add_function(wrap_pyfunction!(geo_placebo_masks, m)?)?;
    m.add_function(wrap_pyfunction!(geo_readout, m)?)?;
    m.add_function(wrap_pyfunction!(geo_norm_ppf, m)?)?;
    m.add("GEO_ENGINE_VERSION", caliper_geo::GEO_ENGINE_VERSION)?;
    Ok(())
}

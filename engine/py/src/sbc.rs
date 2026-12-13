//! Python bindings for `caliper-sbc`: simulation-based calibration of the MMM core.
//!
//! Arrays follow `fit_mmm`'s shapes. `settings_json` is a `caliper_sbc::SbcSettings`
//! (`{"model": ModelConfig, "sampler": SamplerConfig, "n_post": L, ...}`). Results
//! are JSON strings (`json.loads` them): replicates, reports. Heavy work runs
//! without the GIL.

use caliper_core::MmmInput;
use caliper_sbc::conjugate::{Conjugate, Posterior};
use caliper_sbc::report::{AnalyzeOptions, QuantityRanks};
use caliper_sbc::{Design, SbcError, SbcSettings};
use numpy::{AllowTypeChange, PyArray1, PyArrayLikeDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

type Arr<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;

fn to_err(e: SbcError) -> PyErr {
    match e {
        SbcError::Invalid(m) => PyValueError::new_err(m),
        SbcError::Unsupported(m) => PyNotImplementedError::new_err(m),
        SbcError::Core(c) => PyRuntimeError::new_err(c.to_string()),
    }
}

fn flat(x: &Arr<'_>) -> Vec<f64> {
    let v = x.as_array();
    match v.as_slice() {
        Some(s) => s.to_vec(),
        None => v.iter().copied().collect(),
    }
}

fn settings(json: &str) -> PyResult<SbcSettings> {
    serde_json::from_str(json).map_err(|e| PyValueError::new_err(format!("bad SBC settings: {e}")))
}

#[allow(clippy::too_many_arguments)]
fn design_input(
    kpi: &Arr<'_>,
    population: &Arr<'_>,
    media: &Arr<'_>,
    spend: &Arr<'_>,
    controls: Option<&Arr<'_>>,
    revenue_per_kpi: Option<&Arr<'_>>,
    kpi_observed: Option<&Arr<'_>>,
) -> PyResult<MmmInput> {
    let ks = kpi.shape();
    let ms = media.shape();
    if ks.len() != 2 || ms.len() != 3 || ms[0] != ks[0] || ms[1] != ks[1] || spend.shape() != ms {
        return Err(PyValueError::new_err(
            "kpi must be (G, T); media and spend (G, T, M)",
        ));
    }
    let (g, t, m) = (ks[0], ks[1], ms[2]);
    if population.shape() != [g] {
        return Err(PyValueError::new_err("population must be (G,)"));
    }
    let (c, controls) = match controls {
        Some(x) => {
            let cs = x.shape();
            if cs.len() != 3 || cs[0] != g || cs[1] != t {
                return Err(PyValueError::new_err("controls must be (G, T, C)"));
            }
            (cs[2], flat(x))
        }
        None => (0, Vec::new()),
    };
    let gt = |name: &str, x: &Arr<'_>| -> PyResult<Vec<f64>> {
        if x.shape() != [g, t] {
            return Err(PyValueError::new_err(format!("{name} must be (G, T)")));
        }
        Ok(flat(x))
    };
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
        revenue_per_kpi: revenue_per_kpi
            .map(|x| gt("revenue_per_kpi", x))
            .transpose()?,
        holdout: None,
        kpi_observed: kpi_observed
            .map(|x| gt("kpi_observed", x).map(|v| v.iter().map(|&k| k != 0.0).collect()))
            .transpose()?,
    })
}

/// Names of the ranked quantities for a design, in replicate order.
#[pyfunction]
#[pyo3(signature = (settings_json, kpi, population, media, spend, controls=None, revenue_per_kpi=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn sbc_names(
    settings_json: &str,
    kpi: Arr<'_>,
    population: Arr<'_>,
    media: Arr<'_>,
    spend: Arr<'_>,
    controls: Option<Arr<'_>>,
    revenue_per_kpi: Option<Arr<'_>>,
    kpi_observed: Option<Arr<'_>>,
) -> PyResult<Vec<String>> {
    let s = settings(settings_json)?;
    let input = design_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        kpi_observed.as_ref(),
    )?;
    Ok(Design::new(&input, &s).map_err(to_err)?.names())
}

/// Replicates `start..start + count` of an SBC run seeded `seed` on a design (the KPI
/// sets the scaling and the observed cells only). Returns a JSON list of replicates.
#[pyfunction]
#[pyo3(signature = (settings_json, seed, start, count, kpi, population, media, spend, controls=None, revenue_per_kpi=None, kpi_observed=None))]
#[allow(clippy::too_many_arguments)]
fn sbc_run(
    py: Python<'_>,
    settings_json: &str,
    seed: u64,
    start: u64,
    count: u64,
    kpi: Arr<'_>,
    population: Arr<'_>,
    media: Arr<'_>,
    spend: Arr<'_>,
    controls: Option<Arr<'_>>,
    revenue_per_kpi: Option<Arr<'_>>,
    kpi_observed: Option<Arr<'_>>,
) -> PyResult<String> {
    let s = settings(settings_json)?;
    let input = design_input(
        &kpi,
        &population,
        &media,
        &spend,
        controls.as_ref(),
        revenue_per_kpi.as_ref(),
        kpi_observed.as_ref(),
    )?;
    let design = Design::new(&input, &s).map_err(to_err)?;
    let reps = py.detach(|| caliper_sbc::run(&design, &s, seed, start, count));
    serde_json::to_string(&reps).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Analyse ranks: `quantities_json` is a list of `{name, ranks, mean_post_var?,
/// prior_var?}`, ranks in `0..n_values`. Returns the report as JSON.
#[pyfunction]
#[pyo3(signature = (quantities_json, n_values, options_json=None))]
fn sbc_analyze(
    py: Python<'_>,
    quantities_json: &str,
    n_values: usize,
    options_json: Option<&str>,
) -> PyResult<String> {
    let q: Vec<QuantityRanks> = serde_json::from_str(quantities_json)
        .map_err(|e| PyValueError::new_err(format!("bad quantities: {e}")))?;
    let opts: AnalyzeOptions = match options_json {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| PyValueError::new_err(format!("bad options: {e}")))?,
        None => AnalyzeOptions::default(),
    };
    let rep = py
        .detach(|| caliper_sbc::analyze(&q, n_values, &opts))
        .map_err(to_err)?;
    serde_json::to_string(&rep).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Ranks of `truth` (Q,) among posterior `draws` (N, Q): per column, how many draws lie
/// below the truth, ties broken at random (seeded).
#[pyfunction]
#[pyo3(signature = (truth, draws, seed=0))]
fn sbc_ranks(truth: Arr<'_>, draws: Arr<'_>, seed: u64) -> PyResult<Vec<usize>> {
    let t = flat(&truth);
    let s = draws.shape();
    if s.len() != 2 || s[1] != t.len() {
        return Err(PyValueError::new_err(
            "draws must be (N, Q) with Q = len(truth)",
        ));
    }
    let d = flat(&draws);
    let (n, q) = (s[0], s[1]);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Ok((0..q)
        .map(|j| {
            let col: Vec<f64> = (0..n).map(|i| d[i * q + j]).collect();
            caliper_sbc::uniformity::rank_of(t[j], &col, &mut rng)
        })
        .collect())
}

/// Ranks from the conjugate normal model (exact posterior known), for self-checks:
/// `posterior_json` is `{"kind": "exact"}`, `{"kind": "scaled", "factor": f}`,
/// `{"kind": "shifted", "sds": s}` or `{"kind": "wrong_prior", "delta": d}`.
#[pyfunction]
#[pyo3(signature = (reps, n_post, posterior_json, seed))]
fn sbc_conjugate(
    reps: usize,
    n_post: usize,
    posterior_json: &str,
    seed: u64,
) -> PyResult<Vec<usize>> {
    let p: Posterior = serde_json::from_str(posterior_json)
        .map_err(|e| PyValueError::new_err(format!("bad posterior: {e}")))?;
    Ok(Conjugate::default().ranks(reps, n_post, p, seed))
}

/// A small synthetic design (`caliper_core::synth`): media, spend, controls and
/// population, with a KPI that only sets the scaling. With `count_value` the KPI is a
/// count (revenue per unit `count_value`), for count likelihoods.
#[pyfunction]
#[pyo3(signature = (n_geos, n_times, n_channels, n_controls, seed, count_value=None))]
fn sbc_synthetic_design<'py>(
    py: Python<'py>,
    n_geos: usize,
    n_times: usize,
    n_channels: usize,
    n_controls: usize,
    seed: u64,
    count_value: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use caliper_core::synth::{SynthSpec, synthetic_count_input, synthetic_input};
    let spec = SynthSpec::new(n_geos, n_times, n_channels, n_controls, seed);
    let inp = match count_value {
        Some(v) => synthetic_count_input(spec, v),
        None => synthetic_input(spec),
    };
    let out = PyDict::new(py);
    let (g, t, m, c) = (n_geos, n_times, n_channels, n_controls);
    let arr = |v: Vec<f64>, shape: Vec<usize>| -> PyResult<Bound<'py, PyAny>> {
        Ok(PyArray1::from_vec(py, v).reshape(shape)?.into_any())
    };
    out.set_item("kpi", arr(inp.kpi, vec![g, t])?)?;
    out.set_item("population", arr(inp.population, vec![g])?)?;
    out.set_item("media", arr(inp.media, vec![g, t, m])?)?;
    out.set_item("spend", arr(inp.spend, vec![g, t, m])?)?;
    if c > 0 {
        out.set_item("controls", arr(inp.controls, vec![g, t, c])?)?;
    }
    if let Some(r) = inp.revenue_per_kpi {
        out.set_item("revenue_per_kpi", arr(r, vec![g, t])?)?;
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sbc_names, m)?)?;
    m.add_function(wrap_pyfunction!(sbc_run, m)?)?;
    m.add_function(wrap_pyfunction!(sbc_analyze, m)?)?;
    m.add_function(wrap_pyfunction!(sbc_ranks, m)?)?;
    m.add_function(wrap_pyfunction!(sbc_conjugate, m)?)?;
    m.add_function(wrap_pyfunction!(sbc_synthetic_design, m)?)?;
    m.add("sbc_version", caliper_sbc::version())?;
    Ok(())
}

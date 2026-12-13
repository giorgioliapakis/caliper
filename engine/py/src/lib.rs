//! Python bindings for the Caliper engine. Built with maturin.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[cfg(feature = "worlds")]
mod worlds;

mod diag;

mod core;
mod geo;
mod geolift;
mod loo;
mod sbc;

mod screen;
mod voi;

/// Engine version, so Python can record it in run manifests.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _caliper_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    diag::register(m)?;
    geo::register(m)?;
    geolift::register(m)?;
    screen::register(m)?;
    #[cfg(feature = "worlds")]
    {
        m.add_function(wrap_pyfunction!(worlds::simulate_world, m)?)?;
        m.add_function(wrap_pyfunction!(worlds::world_adstock, m)?)?;
        m.add_function(wrap_pyfunction!(worlds::world_saturation, m)?)?;
        m.add(
            "WORLDS_GENERATOR_VERSION",
            caliper_worlds::GENERATOR_VERSION,
        )?;
        m.add("NATIONAL_GEO_ID", caliper_worlds::NATIONAL_GEO_ID)?;
    }
    core::register(m)?;
    loo::register(m)?;
    sbc::register(m)?;
    voi::register(m)?;
    Ok(())
}

#[cfg_attr(not(feature = "worlds"), allow(dead_code))] // used by the simulator bindings
pub(crate) fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[cfg_attr(not(feature = "worlds"), allow(dead_code))] // used by the simulator bindings
pub(crate) fn f64_array<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    v.into_pyarray(py)
}

#[cfg_attr(not(feature = "worlds"), allow(dead_code))] // used by the simulator bindings
pub(crate) type Dict<'py> = Bound<'py, PyDict>;
#[cfg_attr(not(feature = "worlds"), allow(dead_code))] // used by the simulator bindings
pub(crate) type F64In<'py> = PyReadonlyArray1<'py, f64>;

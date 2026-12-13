//! Simulation-based calibration (SBC) for Caliper's MMM core.
//!
//! SBC (Talts, Betancourt, Simpson, Vehtari and Gelman 2018, "Validating Bayesian
//! inference algorithms with simulation-based calibration") checks that a model's
//! posterior means what it says. Draw parameters from the prior, simulate data from
//! the model, fit the model to that data, and rank each true value among the
//! posterior draws. If the sampler and the model's code are right, and the model
//! is the one the data came from, every rank is equally likely. Ranks piled at the
//! ends mean the posterior is too narrow; piled in the middle, too wide; leaning to
//! one side, biased. Test quantities that depend on the data, such as the
//! log-likelihood, follow Modrák, Moon, Kim, Mann, Gabry, Bürkner, Säilynoja and
//! Vehtari (2023), "Simulation-based calibration checking for Bayesian computation:
//! the choice of test quantities shapes sensitivity" (*Bayesian Analysis*).
//!
//! - [`simulate`]: the MMM as a generative model (prior draws, a simulated KPI).
//! - [`mmm`]: one replicate: draw, simulate, fit with the core's NUTS, rank.
//! - [`uniformity`]: the ECDF band with simultaneous coverage (Säilynoja, Bürkner
//!   and Vehtari 2022), chi-square, bias and dispersion tests, interval coverage,
//!   Holm's adjustment.
//! - [`report`]: per-quantity verdicts in plain English.
//! - [`conjugate`]: a model with a known posterior, to check SBC itself.

pub mod conjugate;
pub mod mmm;
pub mod report;
pub mod simulate;
pub mod uniformity;

use thiserror::Error;

pub use mmm::{Design, Replicate, SbcSettings, quantity_names, replicate, run};
pub use report::{AnalyzeOptions, QuantityRanks, Report, Verdict, analyze};

#[derive(Debug, Error)]
pub enum SbcError {
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error("not supported: {0}")]
    Unsupported(String),
    #[error(transparent)]
    Core(#[from] caliper_core::CoreError),
}

/// Version of what a replicate computes, recorded with results. Bumped when the same
/// (design, settings, seed) gives different ranks.
pub fn version() -> String {
    format!(
        "{}+core{}",
        env!("CARGO_PKG_VERSION"),
        caliper_core::version()
    )
}

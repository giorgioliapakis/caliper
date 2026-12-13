//! Value-of-information ranking of experiments (brief 6.2, port 9 part 2;
//! DECISIONS D350-D360).
//!
//! Which test is worth running is a question about the budget decision, not
//! about uncertainty: a test that halves a channel's interval is worth
//! nothing if every plausible answer leads to the same plan. This crate
//! answers it by preposterior analysis on the MMM's posterior draws:
//!
//! * [`curves`]: the posterior's response curves on a weekly axis (Meridian's
//!   adstock and Hill per draw, geo and channel), the revenue table of the
//!   budget decision, and what a test would measure under each draw;
//! * [`decision`]: the budget decision itself, solved exactly on a grid of
//!   spend multipliers by dynamic programming;
//! * [`evsi`]: the expected value of sample information of a test (and of
//!   perfect information, the ceiling), with Monte Carlo errors;
//! * [`contrast`]: the placebo-calibrated readout of staggered flighting.
//!
//! # Plain-English glossary
//!
//! * **Regret**: how much less profit a plan makes than the best plan would
//!   have, had we known the truth.
//! * **Value of information (EVSI)**: how much a test is expected to cut
//!   regret, because its result can change the plan. Zero when no likely
//!   result would change it.
//! * **Value of perfect information (EVPI)**: what knowing the truth would be
//!   worth: the most any test could be worth.
//! * **Preposterior analysis**: imagining the test's result before running it,
//!   for every world the model thinks plausible, and asking what the plan
//!   would be after each.

pub mod contrast;
pub mod curves;
pub mod decision;
pub mod error;
pub mod evsi;

pub use contrast::{ContrastReadout, contrast_readout};
pub use curves::{Curves, Perturbation};
pub use decision::Problem;
pub use error::{Result, VoiError};
pub use evsi::{
    Evsi, Linear, Measurement, Options, Update, Utilities, decide_after, evpi, evsi, update,
};

/// Version of the VOI algorithms, recorded in run manifests.
pub const VOI_ENGINE_VERSION: &str = concat!("caliper-voi ", env!("CARGO_PKG_VERSION"), "+v1");

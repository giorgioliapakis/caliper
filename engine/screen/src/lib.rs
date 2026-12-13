//! Robyn-style screening of marketing-mix model specifications.
//!
//! Thousands of cheap ridge-regression fits, each with its own adstock and
//! saturation hyperparameters, searched by an evolutionary optimiser and
//! scored on fit (NRMSE), plausibility (DECOMP.RSSD) and, when lift studies
//! exist, agreement with experiments (MAPE.LIFT). The Pareto front of those
//! scores maps which specifications are worth handing to the Bayesian core.
//!
//! * [`transform`]: geometric and Weibull (CDF, PDF) adstock, Hill saturation;
//! * [`ridge`]: ridge with coefficient limits and glmnet's semantics;
//! * [`model`]: one model at fixed hyperparameters (design, fit,
//!   decomposition, objectives);
//! * [`calibration`]: lift-study MAPE;
//! * [`optim`]: nevergrad's TwoPointsDE (and DE) and a CMA-ES, seeded;
//! * [`search`]: Robyn's trials x iterations loop, fits in parallel;
//! * [`pareto`]: Robyn's Pareto fronts, candidate filter, error scores and
//!   clustering of Pareto models.
//!
//! # Provenance and attribution
//!
//! * **Robyn 3.12.1** (<https://github.com/facebookexperimental/Robyn>),
//!   Copyright Meta Platforms, Inc. and affiliates, MIT licence
//!   (`LICENSES/MIT-Robyn.txt`). [`transform`], [`model`], [`calibration`],
//!   [`search`] and [`pareto`] port `R/transformation.R`, `R/model.R`,
//!   `R/calibration.R`, `R/pareto.R` and `R/clusters.R`.
//! * **nevergrad 1.0.12** (<https://github.com/facebookresearch/nevergrad>),
//!   Copyright Meta Platforms, Inc. and affiliates, MIT licence
//!   (`LICENSES/MIT-nevergrad.txt`). [`optim`] ports
//!   `optimization/differentialevolution.py`, the multi-objective handling
//!   of `optimization/base.py` and `optimization/multiobjective/core.py`,
//!   and the bounded `Array` parametrisation Robyn uses.
//! * **glmnet** is GPL-2 and was **not** ported or read: [`ridge`] is
//!   written from Friedman, Hastie and Tibshirani (2010) and glmnet's
//!   documentation, with glmnet 5.1 used only as a black-box oracle.
//! * CMA-ES follows Hansen (2016), "The CMA Evolution Strategy: A Tutorial"
//!   (arXiv:1604.00772); nevergrad wraps pycma, which was not ported.
//!
//! Prophet is not ported: trend, season and holiday columns are inputs
//! (computed by Prophet upstream, or by Caliper's simple decomposition in
//! `caliper.screen`).

pub mod calibration;
pub mod error;
pub mod model;
pub mod nf;
pub mod optim;
pub mod pareto;
pub mod ridge;
pub mod rmath;
pub mod search;
pub mod transform;

pub use error::{Result, ScreenError};

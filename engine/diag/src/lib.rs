//! MCMC diagnostics for Caliper: rank-normalised split R-hat, bulk and tail
//! effective sample size (ESS), Monte Carlo standard errors (MCSE), E-BFMI,
//! divergence counts and an arviz-style per-parameter summary.
//!
//! # Provenance and attribution
//!
//! The algorithms are ports of
//!
//! * **arviz-stats 1.3.3** (`arviz_stats/base/diagnostics.py`, `core.py`),
//!   Copyright the ArviZ developers, Apache-2.0. This is the primary oracle:
//!   edge cases (NaN, constant chains, short chains) behave as arviz-stats does.
//! * **posterior 1.7.0** (R package, `R/convergence.R`), Copyright the Stan
//!   Development Team, BSD-3-Clause. Second oracle.
//!
//! Both implement Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021),
//! "Rank-normalization, folding, and localization: An improved R-hat for
//! assessing convergence of MCMC", *Bayesian Analysis* 16(2), 667–718.
//! See `NOTICE` at the repository root.
//!
//! # Input layout
//!
//! One parameter's draws are a [`Draws`] view over a row-major
//! `chains × draws` slice: draw `d` of chain `c` is `data[c * n_draws + d]`.
//! That is the memory layout of a C-contiguous numpy array of shape
//! `(chain, draw)`. Many parameters at once use the layout of a numpy array of
//! shape `(chain, draw, param)`; see [`per_param`] and [`summary_many`].
//!
//! # Plain-English glossary
//!
//! * **R-hat**: compares the spread between chains with the spread within
//!   them. Close to 1 means the chains agree; above 1.01 means they don't yet.
//! * **ESS (effective sample size)**: how many independent draws the
//!   correlated chain is worth. Bulk ESS is for the centre of the
//!   distribution, tail ESS for its 5% and 95% quantiles.
//! * **MCSE (Monte Carlo standard error)**: how much a reported number (mean,
//!   sd, quantile) would move if the sampler were run again.
//! * **E-BFMI**: whether the sampler explores the energy distribution well;
//!   below about 0.3 is a warning sign.

mod acov;
mod draws;
mod energy;
mod ess;
mod mcse;
mod rhat;
mod special;
mod stats;
mod summary;

pub use draws::{DiagError, Draws, per_param};
pub use energy::{bfmi, count_divergences, divergences_per_chain};
pub use ess::{DEFAULT_TAIL_PROBS, ess_bulk, ess_mean, ess_quantile, ess_tail};
pub use mcse::{mcse_mean, mcse_quantile, mcse_sd};
pub use rhat::{rhat, rhat_bulk, rhat_split, rhat_tail};
pub use summary::{ARVIZ_DEFAULT_CI_PROB, CiKind, Summary, SummaryOptions, summary, summary_many};

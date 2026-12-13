//! Leave-one-out cross-validation for Caliper: Pareto-smoothed importance
//! sampling (PSIS-LOO), model comparison, and model weights (stacking,
//! pseudo-BMA and pseudo-BMA+).
//!
//! # Provenance and attribution
//!
//! * **arviz-stats 1.3.3** (`arviz_stats/base/diagnostics.py`: `_psislw`,
//!   `_ps_tail`, `_gpdfit`, `_gpinv`, `_loo`, `_summary`;
//!   `arviz_stats/loo/compare.py`: stacking and pseudo-BMA weights), Copyright
//!   the ArviZ developers, Apache-2.0. This is the code ported, line by line
//!   where it matters for bit-level agreement.
//! * The methods: Vehtari, Gelman and Gabry (2017), "Practical Bayesian model
//!   evaluation using leave-one-out cross-validation and WAIC", *Statistics
//!   and Computing* 27, 1413–1432; Vehtari, Simpson, Gelman, Yao and Gabry
//!   (2024), "Pareto smoothed importance sampling", *JMLR* 25(72); Zhang and
//!   Stephens (2009), "A new and efficient estimation method for the
//!   generalized Pareto distribution", *Technometrics* 51(3); Yao, Vehtari,
//!   Simpson and Gelman (2018), "Using stacking to average Bayesian predictive
//!   distributions", *Bayesian Analysis* 13(3), 917–1007.
//! * R package **loo** 2.10.1 (GPL-3) is used **only as a black-box oracle**:
//!   its outputs are recorded in test fixtures. None of its code was read or
//!   copied. Where it behaves differently from arviz-stats, Caliper follows
//!   the paper (see [`TailRule`] and [`psis`]); see `NOTICE` and DECISIONS.
//!
//! # Input layout
//!
//! Log-likelihood matrices are row-major `samples × observations`
//! (`log_lik[s * n_obs + i]`), which is the memory layout of a C-contiguous
//! numpy array of shape `(chain, draw, obs)` with samples chain-major.
//!
//! # Plain-English glossary
//!
//! * **elpd (expected log predictive density)**: how well a model predicts
//!   data it has not seen, as a log probability. Higher is better. LOO
//!   estimates it by predicting each observation from the other ones.
//! * **PSIS**: a way to do that leave-one-out step without refitting, by
//!   reweighting the posterior draws. Its weights can be unstable; their tail
//!   is smoothed with a fitted Pareto distribution.
//! * **k-hat (Pareto k)**: how heavy that tail is. Below about 0.7 the
//!   estimate is reliable; above it, that observation's elpd can't be trusted.
//! * **p_loo**: the effective number of parameters (how much the fit
//!   changes when one point is left out, summed).
//! * **Stacking**: weights for a set of models chosen so that their mixture
//!   predicts left-out data best. Unlike "pick the best model", it can
//!   combine models that are each right about different parts of the data.

// Numerical kernels index several arrays in lockstep; explicit indices read clearer.
#![allow(clippy::needless_range_loop)]

mod compare;
mod error;
mod loo;
mod psis;
mod weights;

pub use compare::{CompareRow, compare, elpd_diff};
pub use error::LooError;
pub use loo::{
    KhatCounts, Loo, LooOptions, Pointwise, khat_counts, khat_threshold, loo, loo_pointwise,
    min_sample_size, relative_eff,
};
pub use psis::{Psis, TailRule, gpd_fit, gpd_quantile, logsumexp, psis, tail_length};
pub use weights::{
    BbPseudoBma, Stacking, StackingOptions, bb_pseudo_bma, bb_pseudo_bma_with, dirichlet_weights,
    pseudo_bma, stacking, stacking_objective,
};

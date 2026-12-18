//! Caliper engine core: a Meridian-equivalent Bayesian marketing mix model.
//!
//! The model, its default priors, transformations and ROI parametrisation are
//! a port of Google's Meridian 2.1 (<https://github.com/google/meridian>,
//! Copyright The Meridian Authors, Apache-2.0); see `NOTICE`. The log density
//! has hand-written reverse-mode gradients and is sampled with nuts-rs (MIT).
//!
//! Supported: geo models (two or more geos) with paid media channels under ROI
//! priors (spend, with optional exposure data), controls, a revenue KPI or a
//! KPI with revenue per unit, geometric adstock, Hill saturation with a fixed
//! slope, knots-based time effects, log-normal or normal geo media effects,
//! shared or per-geo residual scale, and holdout masks. See `UNSUPPORTED` for
//! what is not ported yet.

// Numerical kernels index several arrays in lockstep; explicit indices read clearer.
#![allow(clippy::needless_range_loop)]

pub mod adstock;
pub mod analysis;
pub mod config;
pub mod data;
pub mod error;
pub mod layout;
pub mod model;
pub mod prior;
pub mod reparam;
pub mod sampler;
pub mod special;
pub mod synth;

pub use analysis::{DrawQuantities, generated_quantities};
pub use config::{
    Centring, ChannelChangepoints, GeoSeasonality, Knots, Likelihood, MediaEffectsDist,
    ModelConfig, Priors,
};
pub use data::{MmmInput, Prepared};
pub use error::CoreError;
pub use model::MeridianModel;
pub use prior::{Prior, Support};
pub use sampler::{Adapt, FitResult, SamplerConfig, fit};

/// Meridian options Caliper does not support yet. Fits that ask for them fail
/// with `CoreError::Unsupported` instead of silently fitting another model.
pub const UNSUPPORTED: &[&str] = &[
    "national models (one geo)",
    "reach and frequency channels",
    "organic media and organic reach and frequency",
    "non-media treatments",
    "mROI, contribution or coefficient media priors (ROI priors only)",
    "binomial adstock decay",
    "hill_before_adstock",
    "a sampled Hill slope (slope_m is fixed, default 1)",
    "media history before the KPI window (n_media_times > n_times)",
    "population-scaled controls",
    "automatic knot selection (enable_aks)",
    "non-revenue KPI without revenue_per_kpi (total paid media contribution prior)",
];

/// Engine version, recorded in run manifests.
/// The crate version plus a revision of what a fit computes. Bumped when the same
/// (spec, data, seed) gives different draws, so recorded runs and caches from
/// before aren't confused with new ones: r2 = `caliper fit` samples in geo and knot
/// contrasts (D205), count likelihoods and ROI calibration periods (D200, D204);
/// r3 = support-aware starting points (D257: a fit whose first 20 uniform(-2, 2)
/// starts were infinite starts near the origin instead); r4 = the product samples with
/// the media-level shift, a low-rank mass matrix and target acceptance 0.9 (D623).
/// (D625 added `Prior::LogNormalLowTail`, which no existing spec uses, so the same spec
/// still samples the same: no bump.) r5 = interval-bounded draws never round onto an
/// end of their interval (D626; the region-specific seasonality D626 added was then an
/// option no product path used). r6 = the product fits region-specific seasonality on
/// windows of 78 training weeks or more (D627), so the same spec samples differently.
pub fn version() -> &'static str {
    concat!(env!("CARGO_PKG_VERSION"), "+r6")
}

//! Model configuration: the subset of Meridian's `ModelSpec` Caliper supports,
//! with Meridian 2.1's defaults (google/meridian, `meridian/model/spec.py` and
//! `prior_distribution.py`, Apache-2.0).

use serde::{Deserialize, Serialize};

use crate::prior::Prior;

/// Distribution of the geo-level media coefficients around their channel mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaEffectsDist {
    /// `beta_gm = exp(beta_m + eta_m * beta_gm_dev)` (Meridian's default for geo models).
    #[default]
    LogNormal,
    /// `beta_gm = beta_m + eta_m * beta_gm_dev`.
    Normal,
}

/// How the KPI is distributed around the model's expected value (D204).
///
/// The expected KPI is Meridian's: `population_g * (kpi_mean + kpi_std * pred)`,
/// with `pred` the same linear predictor (baseline, media, controls) on the
/// scaled axis. Normal is Meridian's likelihood on that axis. The count
/// likelihoods keep the predictor, the ROI parametrisation and every analysis
/// quantity unchanged and use that expected value as the mean of the count
/// (an identity link); a negative expected count is outside the support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Likelihood {
    /// Meridian's: Normal on the scaled KPI, residual scale `sigma`.
    #[default]
    Normal,
    /// Poisson counts (variance = mean).
    Poisson,
    /// Negative binomial counts, variance = mean + `dispersion` * mean^2
    /// (Stan's `neg_binomial_2` with phi = 1 / dispersion).
    NegativeBinomial,
}

/// Knots for the time effect `mu_t`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Knots {
    /// Equally spaced knots, including both ends.
    Count(usize),
    /// Explicit knot positions (time indices).
    Locations(Vec<usize>),
}

/// Priors, one entry per parameter block. Per-channel and per-control blocks
/// take either one prior (shared) or one prior per channel/control.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Priors {
    pub knot_values: Prior,
    pub tau_g_excl_baseline: Prior,
    pub alpha_m: Vec<Prior>,
    pub ec_m: Vec<Prior>,
    pub eta_m: Vec<Prior>,
    pub roi_m: Vec<Prior>,
    /// Hill slope. Meridian's default is a point mass at 1 (`Deterministic(1)`),
    /// so it is data here, not a sampled parameter.
    pub slope_m: Vec<f64>,
    pub gamma_c: Vec<Prior>,
    pub xi_c: Vec<Prior>,
    pub sigma: Prior,
    /// Negative binomial overdispersion (`Likelihood::NegativeBinomial` only):
    /// 0 is Poisson, 1 is a variance of mean + mean^2.
    pub dispersion: Prior,
}

impl Default for Priors {
    fn default() -> Self {
        Priors {
            knot_values: Prior::Normal {
                loc: 0.0,
                scale: 5.0,
            },
            tau_g_excl_baseline: Prior::Normal {
                loc: 0.0,
                scale: 5.0,
            },
            alpha_m: vec![Prior::Uniform {
                low: 0.0,
                high: 1.0,
            }],
            ec_m: vec![Prior::TruncatedNormal {
                loc: 0.8,
                scale: 0.8,
                low: 0.1,
                high: 10.0,
            }],
            eta_m: vec![Prior::HalfNormal { scale: 1.0 }],
            roi_m: vec![Prior::LogNormal {
                mu: 0.2,
                sigma: 0.9,
            }],
            slope_m: vec![1.0],
            gamma_c: vec![Prior::Normal {
                loc: 0.0,
                scale: 5.0,
            }],
            xi_c: vec![Prior::HalfNormal { scale: 5.0 }],
            sigma: Prior::HalfNormal { scale: 5.0 },
            dispersion: Prior::HalfNormal { scale: 1.0 },
        }
    }
}

/// What Caliper fits. Defaults reproduce `meridian.model.spec.ModelSpec()` for a
/// geo model with paid media (ROI priors), controls and a revenue KPI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    /// Longest adstock carryover in periods (Meridian `max_lag`, default 8).
    pub max_lag: usize,
    /// `None` = one knot per period (Meridian's default for geo models).
    pub knots: Option<Knots>,
    pub media_effects_dist: MediaEffectsDist,
    pub unique_sigma_for_each_geo: bool,
    /// Index of the geo whose intercept is fixed at zero. `None` = the most
    /// populous geo (Meridian's default).
    pub baseline_geo: Option<usize>,
    pub priors: Priors,
    /// Meridian's `roi_calibration_period`: (T, M) row-major, true where period t
    /// is in channel m's calibration period. The ROI prior of a channel then
    /// applies to the media in those periods only: its numerator is the
    /// incremental outcome of setting that media to zero (over every period, so
    /// carryover counts) and its denominator is the spend in those periods.
    /// `None` = every period (Meridian's default). Reported ROI is unaffected:
    /// it is always over the whole window, as Meridian's Analyzer reports it (D200).
    pub roi_calibration_period: Option<Vec<bool>>,
    /// The KPI's likelihood (D204). Count likelihoods need non-negative whole
    /// numbers in every observed cell.
    pub likelihood: Likelihood,
    /// Sample the geo deviations of the media coefficients centred (D206):
    /// the unconstrained `beta_gm_dev` block holds eta_m * dev_gm, with prior
    /// Normal(0, eta_m), instead of dev_gm with prior Normal(0, 1). The same
    /// distribution (constrained draws still report dev_gm), a different
    /// geometry: better when the geos' data pin a channel's coefficients down,
    /// worse when they don't. `false` (Meridian's non-centred form), `true`
    /// (every channel) or one flag per channel.
    pub centred_geo_media: Centring,
    /// Sample each channel's (and control's) geo deviations in an orthonormal
    /// Helmert basis: their common shift and their contrasts become separate
    /// coordinates (D205). The same distribution, constrained draws unchanged.
    pub geo_contrasts: bool,
    /// Sample the knot values in an orthonormal Helmert basis: their common level
    /// is one coordinate (D205).
    pub knot_contrasts: bool,
    /// Sample the geo intercepts relative to the mean knot value,
    /// tau_g = z_g - mean(knot_values), a shear with determinant 1 (D205).
    pub knot_relative_intercepts: bool,
    /// Sample the knots' level including the mean media contribution (D623): the
    /// model's knots are the sampler's minus the mean over every (geo, time) cell of
    /// sum_m beta_gm H[g,t,m]. A shift by a function of the other parameters, so the
    /// Jacobian is 1 and the posterior is the same; it removes the ridge between the
    /// baseline's level and the total media effect (media effects are all positive, so
    /// without it every ROI trades off against the intercept).
    pub media_level_shift: bool,
    /// With `media_level_shift`: shift each geo's intercept by its own mean media
    /// contribution (the baseline geo's moves the knots), so each geo's media is
    /// centred in time against its own intercept (D623).
    pub media_level_shift_per_geo: bool,
    /// Region-specific seasonality (D626): each geo's deviation from the shared time
    /// effect along a given seasonal basis (e.g. yearly Fourier terms), shrunk to zero.
    /// `None` (Meridian's model): every geo shares the knots' time effect.
    pub geo_seasonality: Option<GeoSeasonality>,
    /// Partially-pooled time-varying media effects via channel changepoints
    /// (Meridian-style piecewise-constant intervals shrunk toward static ROI).
    /// `None`: static channel coefficients across the entire modeling window.
    pub changepoints: Option<ChannelChangepoints>,
}

/// Channel-specific changepoints for partially-pooled time-varying media effects.
///
/// For each channel `m` with `K_m >= 1` sorted changepoint period indices (`0 < cp < T`),
/// the timeline splits into `I_m = K_m + 1` intervals. Each interval `k` gets a
/// log-multiplier `zeta_m * (dev_{m,k} - mean_k' dev_{m,k'})`, with `dev ~ Normal(0, 1)`
/// and `zeta_m ~ zeta` (default `HalfNormal(0.5)`), so intervals share strength and
/// shrink back to a static effect when data is sparse while preserving the overall
/// channel ROI prior across the full window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelChangepoints {
    /// Length M: sorted unique changepoint period indices (`0 < idx < T`) per channel.
    /// Empty vec for channels with static effects.
    pub per_channel: Vec<Vec<usize>>,
    /// Prior on each changepoint channel's shrinkage scale `zeta_m`.
    #[serde(default = "default_changepoint_zeta")]
    pub zeta: Prior,
}

fn default_changepoint_zeta() -> Prior {
    Prior::HalfNormal { scale: 0.5 }
}

/// Region-specific seasonal deviations (D626).
///
/// ```text
/// season[g,t] = sum_p S[t,p] xi_p (dev[g,p] - mean_g' dev[g',p]),   dev ~ Normal(0, 1)
/// ```
///
/// `S` is the basis with each column centred over the periods, so the term has no level
/// of its own (the intercepts carry it); the deviations are centred over geos, so the
/// term has no shared part (the knots carry it). The geos' mean deviation then never
/// reaches the likelihood and keeps its N(0, 1) prior. Each term's spread `xi_p` has its
/// own prior, so the term shrinks to nothing where the geos share their seasonality.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeoSeasonality {
    /// (T, P) row-major: the basis at every period (centred by the model).
    pub basis: Vec<f64>,
    /// P, the number of basis columns.
    pub n_terms: usize,
    /// Prior on each term's geo spread `xi_p`: one shared, or one per term.
    pub xi: Vec<Prior>,
}

/// Which channels' geo media effects are centred (`ModelConfig::centred_geo_media`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Centring {
    All(bool),
    PerChannel(Vec<bool>),
}

impl Default for Centring {
    fn default() -> Self {
        Centring::All(false)
    }
}

impl Centring {
    /// Whether channel `m` is centred.
    pub fn channel(&self, m: usize) -> bool {
        match self {
            Centring::All(b) => *b,
            Centring::PerChannel(v) => v.get(m).copied().unwrap_or(false),
        }
    }

    /// Whether any channel is centred.
    pub fn any(&self) -> bool {
        match self {
            Centring::All(b) => *b,
            Centring::PerChannel(v) => v.iter().any(|&b| b),
        }
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig {
            max_lag: 8,
            knots: None,
            media_effects_dist: MediaEffectsDist::LogNormal,
            unique_sigma_for_each_geo: false,
            baseline_geo: None,
            priors: Priors::default(),
            roi_calibration_period: None,
            likelihood: Likelihood::Normal,
            centred_geo_media: Centring::All(false),
            geo_contrasts: false,
            knot_contrasts: false,
            knot_relative_intercepts: false,
            media_level_shift: false,
            media_level_shift_per_geo: false,
            geo_seasonality: None,
            changepoints: None,
        }
    }
}

impl ModelConfig {
    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }
}

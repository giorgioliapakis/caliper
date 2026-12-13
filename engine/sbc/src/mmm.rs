//! SBC for the MMM core: one replicate draws parameters from the prior, simulates a
//! KPI on a fixed design (media, spend, controls, population), fits the model to it
//! with the core's sampler, and ranks each true value among thinned posterior draws.

use std::time::Instant;

use caliper_core::{
    FitResult, MeridianModel, MmmInput, ModelConfig, Prepared, SamplerConfig, fit,
    generated_quantities,
};
use caliper_diag::{Draws, ess_bulk, rhat};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::SbcError;
use crate::simulate::{draw_params, simulate_kpi, with_kpi};
use crate::uniformity::{rank_of, thin_indices};

/// What one SBC run fits, and how ranks are taken.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SbcSettings {
    /// The model: its priors are what parameters are drawn from.
    pub model: ModelConfig,
    pub sampler: SamplerConfig,
    /// Posterior draws each rank is taken against (L): ranks take L + 1 values.
    pub n_post: usize,
    /// Prior draws tried before a replicate gives up (count likelihoods reject draws
    /// whose expected count isn't positive everywhere).
    pub max_prior_tries: usize,
    /// Fit with this model instead of `model` (same parameter layout, other priors or
    /// sampling coordinates): to check that SBC catches a model that isn't the one the
    /// data came from, or that a change of coordinates leaves the posterior alone.
    pub fit_model: Option<ModelConfig>,
    /// A rank counts only where the quantity's bulk ESS is at least this times `n_post`
    /// (and the retained draws pass a lag-1 check); otherwise it is inconclusive.
    pub min_ess_factor: f64,
    /// Times a fit's draws are doubled (warm-up unchanged) while a headline quantity's
    /// ESS is below `min_ess_factor x n_post`.
    pub max_extensions: u32,
}

impl Default for SbcSettings {
    fn default() -> Self {
        SbcSettings {
            model: ModelConfig::default(),
            sampler: SamplerConfig {
                chains: 4,
                warmup: 500,
                draws: 500,
                threads: 4,
                ..Default::default()
            },
            n_post: 99,
            max_prior_tries: 1000,
            fit_model: None,
            min_ess_factor: 1.0,
            max_extensions: 2,
        }
    }
}

/// One replicate's outcome. Vectors are aligned with [`quantity_names`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Replicate {
    pub index: u64,
    /// "ok", or "failed" (the fit errored; see `error`).
    pub status: String,
    pub error: Option<String>,
    /// Ranks of the true values among `n_post` thinned posterior draws.
    pub ranks: Vec<usize>,
    /// The values drawn from the prior (the truth this replicate's data came from).
    pub truth: Vec<f64>,
    /// Posterior mean and variance over every draw.
    pub post_mean: Vec<f64>,
    pub post_var: Vec<f64>,
    /// Posterior variance of the log, where every draw and the truth are positive (NaN
    /// otherwise): contraction on a log scale is robust to the heavy right tails of
    /// log-normal priors such as ROI's.
    pub post_var_log: Vec<f64>,
    /// Whether each rank counts: the quantity's bulk ESS reached `min_ess_factor x n_post`
    /// and the retained draws show no lag-1 autocorrelation beyond chance. A rank that
    /// doesn't count is inconclusive, neither a pass nor a fail.
    pub conclusive: Vec<bool>,
    /// Draws per chain of the fit ranked (after any extensions), and the extensions.
    pub draws: usize,
    pub extensions: u32,
    /// Bulk ESS and rank-normalised R-hat of each quantity over the full chains.
    pub ess_bulk: Vec<f64>,
    pub rhat: Vec<f64>,
    pub divergences: usize,
    /// Prior draws rejected before this one (outside a count likelihood's support).
    pub prior_rejections: usize,
    pub seconds: f64,
    pub n_gradients: u64,
}

/// Names of the ranked quantities: every sampled parameter (constrained, layout
/// order), then the derived ones: `mroi.m` per channel, `baseline` (the mean expected
/// KPI without media or controls, on the scaled axis) and two test quantities,
/// `log_lik` (the data's log-likelihood) and `log_joint` (log prior + log-likelihood),
/// as Modrák et al. (2023) recommend for catching problems no single parameter shows.
pub fn quantity_names(model: &MeridianModel) -> Vec<String> {
    let mut v = model.layout.names.clone();
    v.extend((1..=model.data.n_channels).map(|m| format!("mroi.{m}")));
    if model.data.calibrated.iter().any(|&c| c) {
        v.extend((1..=model.data.n_channels).map(|m| format!("roi.{m}")));
    }
    v.push("baseline".into());
    v.push("log_lik".into());
    v.push("log_joint".into());
    v
}

/// The quantities at constrained `x`, given the model with its data. `cells` is (G, T)
/// scratch for the pointwise log-likelihood.
pub fn quantities(model: &mut MeridianModel, x: &[f64], cells: &mut [f64]) -> Vec<f64> {
    let mut v = x.to_vec();
    let q = generated_quantities(model, x);
    v.extend_from_slice(&q.mroi);
    if model.data.calibrated.iter().any(|&c| c) {
        v.extend_from_slice(&q.roi);
    }
    let d = model.data.clone();
    let lay = model.layout.clone();
    let knots = &x[lay.knot_values.clone()];
    let (gn, tn) = (d.n_geos, d.n_times);
    let mut base = 0.0;
    let mut n = 0usize;
    for g in 0..gn {
        for (t, &(k0, w0, k1, w1)) in d.knots.per_time.iter().enumerate() {
            if d.observed[g * tn + t] {
                base += q.tau_g[g] + w0 * knots[k0] + w1 * knots[k1];
                n += 1;
            }
        }
    }
    v.push(base / n.max(1) as f64);
    model.pointwise_log_lik(x, cells);
    let ll: f64 = cells
        .iter()
        .zip(&d.observed)
        .filter(|(_, o)| **o)
        .map(|(c, _)| *c)
        .sum();
    v.push(ll);
    v.push(model.logp_constrained(x));
    v
}

/// splitmix64.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed of stream `stream` of replicate `index` of a run seeded `seed`.
pub fn stream_seed(seed: u64, index: u64, stream: u64) -> u64 {
    mix(mix(mix(seed) ^ index) ^ stream)
}

const STREAM_PRIOR: u64 = 1;
const STREAM_NOISE: u64 = 2;
const STREAM_SAMPLER: u64 = 3;
const STREAM_TIES: u64 = 4;

/// A design ready for replicates: the prepared data whose KPI scaling is held fixed
/// (D331) and the model built on it.
#[derive(Debug, Clone)]
pub struct Design {
    pub base: Prepared,
    /// The model the data are simulated from.
    pub model: MeridianModel,
    /// The model fitted (the same unless `SbcSettings::fit_model` is set).
    pub fit_config: ModelConfig,
}

impl Design {
    /// From dense inputs: the KPI in `input` only sets the scaling (and which cells are
    /// observed); every replicate replaces it.
    pub fn new(input: &MmmInput, settings: &SbcSettings) -> Result<Self, SbcError> {
        let cfg = &settings.model;
        let base = Prepared::new(input, cfg)?;
        let model = MeridianModel::from_prepared(base.clone(), cfg.clone())?;
        if model
            .layout
            .priors
            .iter()
            .any(|p| matches!(p, caliper_core::Prior::LogNormalWithObservation { .. }))
        {
            return Err(SbcError::Unsupported(
                "SBC runs on the uncalibrated model: drop priors updated by tests".into(),
            ));
        }
        let fit_config = settings.fit_model.clone().unwrap_or_else(|| cfg.clone());
        let fm =
            MeridianModel::from_prepared(Prepared::new(input, &fit_config)?, fit_config.clone())?;
        if fm.layout.names != model.layout.names || fm.config.likelihood != model.config.likelihood
        {
            return Err(SbcError::Invalid(
                "fit_model must have the same parameters and data shape as model".into(),
            ));
        }
        Ok(Design {
            base,
            model,
            fit_config,
        })
    }

    pub fn names(&self) -> Vec<String> {
        quantity_names(&self.model)
    }
}

/// Column `j` of a chain-major (chains, draws, width) array.
fn column(rows: &[Vec<f64>], j: usize) -> Vec<f64> {
    rows.iter().map(|r| r[j]).collect()
}

/// Draw the truth (and its KPI) for replicate `index`: (truth parameters, KPI, rejections).
pub fn draw_truth(
    design: &Design,
    settings: &SbcSettings,
    seed: u64,
    index: u64,
) -> Result<(Vec<f64>, Vec<f64>, usize), SbcError> {
    let mut prior_rng = ChaCha8Rng::seed_from_u64(stream_seed(seed, index, STREAM_PRIOR));
    let mut noise_rng = ChaCha8Rng::seed_from_u64(stream_seed(seed, index, STREAM_NOISE));
    for tries in 0..settings.max_prior_tries.max(1) {
        let x = draw_params(&design.model, &mut prior_rng)?;
        if let Some(kpi) = simulate_kpi(&design.model, &x, &mut noise_rng) {
            return Ok((x, kpi, tries));
        }
    }
    Err(SbcError::Invalid(format!(
        "no prior draw in {} gave positive expected counts everywhere",
        settings.max_prior_tries
    )))
}

/// Run replicate `index` of a run seeded `seed`. A fit that fails is returned with
/// status "failed" (it still counts: dropping failures would bias the ranks).
pub fn replicate(design: &Design, settings: &SbcSettings, seed: u64, index: u64) -> Replicate {
    let t0 = Instant::now();
    let mut rep = Replicate {
        index,
        status: "ok".into(),
        ..Default::default()
    };
    let (x_true, kpi, rejections) = match draw_truth(design, settings, seed, index) {
        Ok(v) => v,
        Err(e) => {
            rep.status = "failed".into();
            rep.error = Some(e.to_string());
            return rep;
        }
    };
    rep.prior_rejections = rejections;
    let lik = design.model.config.likelihood;
    let data = with_kpi(&design.base, &kpi, lik);
    let mut model = match MeridianModel::from_prepared(data, design.fit_config.clone()) {
        Ok(m) => m,
        Err(e) => {
            rep.status = "failed".into();
            rep.error = Some(e.to_string());
            return rep;
        }
    };
    let mut sampler = settings.sampler.clone();
    sampler.seed = stream_seed(seed, index, STREAM_SAMPLER);
    let min_ess = settings.min_ess_factor * settings.n_post as f64;
    let names = quantity_names(&model);
    let mut gradients = 0u64;
    loop {
        let res: FitResult = match fit(&model, &sampler) {
            Ok(r) => r,
            Err(e) => {
                rep.status = "failed".into();
                rep.error = Some(e.to_string());
                rep.seconds = t0.elapsed().as_secs_f64();
                return rep;
            }
        };
        gradients += res.n_gradients.iter().sum::<u64>();
        let s = match summarise(
            &mut model,
            &res,
            &x_true,
            settings.n_post,
            min_ess,
            seed,
            index,
        ) {
            Ok(s) => s,
            Err(e) => {
                rep.status = "failed".into();
                rep.error = Some(e.to_string());
                break;
            }
        };
        // Too few effective draws on a headline quantity: double the draws and refit
        // (Talts et al. 2018: ranks need roughly independent draws).
        let short = names
            .iter()
            .zip(&s.ess)
            .any(|(n, &e)| crate::report::is_headline(n) && (e.is_nan() || e < min_ess));
        if short && rep.extensions < settings.max_extensions {
            rep.extensions += 1;
            sampler.draws *= 2;
            continue;
        }
        rep.ranks = s.ranks;
        rep.conclusive = s.conclusive;
        rep.truth = s.truth;
        rep.post_mean = s.mean;
        rep.post_var = s.var;
        rep.post_var_log = s.var_log;
        rep.ess_bulk = s.ess;
        rep.rhat = s.rhat;
        rep.draws = res.draws;
        rep.divergences = res.stats.diverging.iter().filter(|&&d| d).count();
        break;
    }
    rep.n_gradients = gradients;
    rep.seconds = t0.elapsed().as_secs_f64();
    rep
}

struct Summary {
    ranks: Vec<usize>,
    conclusive: Vec<bool>,
    truth: Vec<f64>,
    mean: Vec<f64>,
    var: Vec<f64>,
    var_log: Vec<f64>,
    ess: Vec<f64>,
    rhat: Vec<f64>,
}

/// Ranks of the truth's quantities among `n_post` draws thinned from `res`, plus
/// posterior moments and convergence per quantity. Public for tests and the PyO3
/// binding, which ranks fits run elsewhere.
fn summarise(
    model: &mut MeridianModel,
    res: &FitResult,
    x_true: &[f64],
    n_post: usize,
    min_ess: f64,
    seed: u64,
    index: u64,
) -> Result<Summary, SbcError> {
    let dim = model.dim();
    let n = res.chains * res.draws;
    if n_post == 0 || n_post > n {
        return Err(SbcError::Invalid(format!(
            "n_post must be in 1..={n} (the fit's draws), got {n_post}"
        )));
    }
    let mut cells = vec![0.0; model.data.n_geos * model.data.n_times];
    let truth = quantities(model, x_true, &mut cells);
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| quantities(model, &res.params[i * dim..(i + 1) * dim], &mut cells))
        .collect();
    let nq = truth.len();
    let keep = thin_indices(n, n_post);
    let mut tie_rng = ChaCha8Rng::seed_from_u64(stream_seed(seed, index, STREAM_TIES));
    let mut ranks = Vec::with_capacity(nq);
    let mut conclusive = Vec::with_capacity(nq);
    let (mut mean, mut var, mut var_log, mut ess, mut rh) = (
        Vec::with_capacity(nq),
        Vec::with_capacity(nq),
        Vec::with_capacity(nq),
        Vec::with_capacity(nq),
        Vec::with_capacity(nq),
    );
    for (j, &t) in truth.iter().enumerate() {
        let col = column(&rows, j);
        let thinned: Vec<f64> = keep.iter().map(|&i| col[i]).collect();
        ranks.push(rank_of(t, &thinned, &mut tie_rng));
        let mu = col.iter().sum::<f64>() / n as f64;
        mean.push(mu);
        let denom = (n as f64 - 1.0).max(1.0);
        var.push(col.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / denom);
        var_log.push(if t > 0.0 && col.iter().all(|&v| v > 0.0) {
            let lm = col.iter().map(|v| v.ln()).sum::<f64>() / n as f64;
            col.iter().map(|v| (v.ln() - lm).powi(2)).sum::<f64>() / denom
        } else {
            f64::NAN
        });
        let d = Draws::new(&col, res.chains, res.draws)
            .map_err(|e| SbcError::Invalid(e.to_string()))?;
        let e = ess_bulk(d);
        conclusive.push(e >= min_ess && lag1_ok(&col, &keep, res.draws));
        ess.push(e);
        rh.push(if res.chains > 1 { rhat(d) } else { f64::NAN });
    }
    Ok(Summary {
        ranks,
        conclusive,
        truth,
        mean,
        var,
        var_log,
        ess,
        rhat: rh,
    })
}

/// Pairs of consecutive retained draws that sit in the same chain (draws are
/// chain-major, `draws` per chain).
fn retained_pairs(keep: &[usize], draws: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    keep.windows(2)
        .filter(move |w| w[0] / draws == w[1] / draws)
        .map(|w| (w[0], w[1]))
}

/// Lag-1 autocorrelation of the retained draws within chains: near 0 if thinning left
/// them roughly independent. NaN if it can't be computed (no spread or no pairs).
pub(crate) fn retained_lag1(col: &[f64], keep: &[usize], draws: usize) -> f64 {
    let m = keep.iter().map(|&i| col[i]).sum::<f64>() / keep.len() as f64;
    let var = keep.iter().map(|&i| (col[i] - m).powi(2)).sum::<f64>() / keep.len() as f64;
    let (mut s, mut k) = (0.0, 0usize);
    for (a, b) in retained_pairs(keep, draws) {
        s += (col[a] - m) * (col[b] - m);
        k += 1;
    }
    if k == 0 || var.is_nan() || var <= 0.0 {
        return f64::NAN;
    }
    (s / k as f64) / var
}

/// Three standard errors of a lag-1 autocorrelation of independent draws.
pub(crate) fn lag1_limit(keep: &[usize], draws: usize) -> f64 {
    3.0 / (retained_pairs(keep, draws).count().max(1) as f64).sqrt()
}

/// Kept draws pass if their lag-1 autocorrelation is within three standard errors of 0
/// either way: strong negative autocorrelation is as far from independent as positive.
fn lag1_ok(col: &[f64], keep: &[usize], draws: usize) -> bool {
    let r = retained_lag1(col, keep, draws);
    r.is_finite() && r.abs() <= lag1_limit(keep, draws)
}

/// The rule a rank must pass to count: the quantity's bulk ESS over all `chains x draws`
/// (chain-major in `col`) is at least `min_ess`, and the draws kept for the rank show no
/// lag-1 autocorrelation (either sign) within chains beyond three standard errors.
pub fn conclusive(col: &[f64], chains: usize, draws: usize, keep: &[usize], min_ess: f64) -> bool {
    let e = Draws::new(col, chains, draws)
        .map(ess_bulk)
        .unwrap_or(f64::NAN);
    e >= min_ess && lag1_ok(col, keep, draws)
}

/// Run replicates `start..start + count` in order (one process, the fit's chains on
/// the sampler's threads).
pub fn run(
    design: &Design,
    settings: &SbcSettings,
    seed: u64,
    start: u64,
    count: u64,
) -> Vec<Replicate> {
    (start..start + count)
        .map(|i| replicate(design, settings, seed, i))
        .collect()
}

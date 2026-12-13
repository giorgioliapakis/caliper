//! Sampling with nuts-rs (MIT): NUTS with diagonal mass-matrix adaptation,
//! one thread per chain, deterministic for a given seed.
//!
//! Each chain gets its own ChaCha8 stream derived from `(seed, chain)` only,
//! so results do not depend on thread scheduling or on how many threads run.

use std::time::Instant;

use nuts_rs::rand::SeedableRng;
use nuts_rs::rand::rngs::ChaCha8Rng;
use nuts_rs::rand::{Rng, RngExt};
use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, EuclideanAdaptOptions, HasDims,
    LogpError, LowRankNutsSettings, NutsSettings, Settings, Storable, Value,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::analysis::{DrawQuantities, generated_quantities};
use crate::error::CoreError;
use crate::model::MeridianModel;

/// How the sampler adapts its mass matrix (its picture of the posterior's scales and
/// correlations) during warmup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Adapt {
    /// One scale per parameter (nuts-rs' gradient-based diagonal estimate).
    #[default]
    Diag,
    /// Diagonal plus a low-rank correction in the directions where draws and
    /// gradients disagree most with the diagonal (nutpie's low-rank mass matrix).
    LowRank,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplerConfig {
    pub chains: usize,
    pub warmup: usize,
    pub draws: usize,
    pub seed: u64,
    pub max_depth: u64,
    /// Target acceptance for step-size adaptation (Meridian uses 0.85).
    pub target_accept: f64,
    /// Threads to run chains on (at most one per chain).
    pub threads: usize,
    /// Keep the unconstrained draws in the result.
    pub keep_unconstrained: bool,
    /// Mass-matrix adaptation.
    pub adapt: Adapt,
    /// Warmup draws between mass-matrix updates (`None`: nuts-rs' default for the
    /// adaptation, 1 for diagonal and 20 for low rank).
    pub mass_matrix_update_freq: Option<u64>,
    /// Keep where each post-warmup divergent trajectory started (a diagnostic: the
    /// model's unconstrained coordinates after the linear reparameterisation, before
    /// centring and the media-level shift; one row per divergence).
    pub store_divergences: bool,
    /// Diagonal adaptation only: estimate the scales from draws and gradients (nuts-rs'
    /// default, `true`) or from the draws' variance alone (Stan's, `false`).
    pub grad_based_mass_matrix: bool,
    /// Share of warmup at its end that adapts the step size only (`None`: nuts-rs' 0.15).
    pub step_size_window: Option<f64>,
    /// Share of warmup at its start with fast mass-matrix updates (`None`: nuts-rs' 0.3).
    pub early_window: Option<f64>,
    /// WALNUTS (within-orbit adaptive step sizes) instead of plain NUTS (`None`: NUTS).
    pub walnuts: Option<nuts_rs::WalnutsOptions>,
    /// Half-width `r` for Uniform(-r, r) unconstrained initialisation (`None`: Stan's 2.0).
    /// Smaller values (e.g. 0.5) avoid starting chains deep in extreme `eta_m` funnels (D715).
    pub init_radius: Option<f64>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig {
            chains: 4,
            warmup: 1000,
            draws: 1000,
            seed: 0,
            max_depth: 10,
            target_accept: 0.85,
            threads: 4,
            keep_unconstrained: false,
            adapt: Adapt::default(),
            mass_matrix_update_freq: None,
            store_divergences: false,
            grad_based_mass_matrix: true,
            step_size_window: None,
            early_window: None,
            walnuts: None,
            init_radius: None,
        }
    }
}

/// Per-draw sampler statistics, (chains, draws) each, chain-major.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SampleStats {
    pub diverging: Vec<bool>,
    pub depth: Vec<u64>,
    pub n_steps: Vec<u64>,
    pub energy: Vec<f64>,
    pub logp: Vec<f64>,
    pub step_size: Vec<f64>,
}

/// Result of a fit. Arrays are chain-major: index `(chain * draws + draw) * width + j`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FitResult {
    pub chains: usize,
    pub draws: usize,
    pub param_names: Vec<String>,
    /// Constrained parameter values, (chains, draws, dim).
    pub params: Vec<f64>,
    /// Unconstrained values, (chains, draws, dim), when requested.
    pub unconstrained: Vec<f64>,
    /// Per-draw generated quantities, chain-major.
    pub quantities: Vec<DrawQuantities>,
    pub stats: SampleStats,
    /// Gradient evaluations per chain (warmup + draws).
    pub n_gradients: Vec<u64>,
    pub wall_seconds: f64,
    /// Seconds spent per chain (warmup + draws).
    pub chain_seconds: Vec<f64>,
    /// With `store_divergences`: (n_divergences, dim), where each post-warmup divergent
    /// trajectory started, chain-major: unconstrained, after the linear reparameterisation
    /// and before centring and the media-level shift (a diagnostic).
    pub divergence_points: Vec<f64>,
    /// The chain of each row of `divergence_points`.
    pub divergence_chains: Vec<usize>,
}

#[derive(Debug, Error)]
pub enum DensityError {
    #[error("log density is not finite")]
    NotFinite,
}

impl LogpError for DensityError {
    fn is_recoverable(&self) -> bool {
        true
    }
}

/// Adapter from `MeridianModel` to nuts-rs.
struct Density {
    model: MeridianModel,
}

impl HasDims for Density {
    fn dim_sizes(&self) -> std::collections::HashMap<String, u64> {
        std::collections::HashMap::from([
            (
                "unconstrained_parameter".to_string(),
                self.model.dim() as u64,
            ),
            ("dim".to_string(), self.model.dim() as u64),
        ])
    }
}

impl CpuLogpFunc for Density {
    type LogpError = DensityError;
    type FlowParameters = ();
    type ExpandedVector = ();

    fn dim(&self) -> usize {
        self.model.dim()
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, DensityError> {
        let v = self.model.logp_grad(position, gradient);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(DensityError::NotFinite)
        }
    }

    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        _array: &[f64],
    ) -> Result<(), CpuMathError> {
        Ok(())
    }
}

/// splitmix64, to derive independent seeds from (seed, chain, stream).
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn chain_seed(seed: u64, chain: u64, stream: u64) -> u64 {
    mix(mix(mix(seed) ^ chain) ^ stream)
}

struct ChainOutput {
    unconstrained: Vec<f64>,
    divergence_points: Vec<f64>,
    stats: SampleStats,
    n_gradients: u64,
    seconds: f64,
}

fn stat_f64(v: &Option<Value>) -> Option<f64> {
    match v {
        Some(Value::ScalarF64(x)) => Some(*x),
        Some(Value::ScalarF32(x)) => Some(*x as f64),
        Some(Value::ScalarU64(x)) => Some(*x as f64),
        _ => None,
    }
}

fn configure<O: std::fmt::Debug + Copy + Default + Serialize>(
    s: &mut NutsSettings<EuclideanAdaptOptions<O>>,
    cfg: &SamplerConfig,
) {
    s.num_tune = cfg.warmup as u64;
    s.num_draws = cfg.draws as u64;
    s.maxdepth = cfg.max_depth;
    s.seed = cfg.seed;
    s.num_chains = cfg.chains;
    s.adapt_options.step_size_settings.target_accept = cfg.target_accept;
    s.store_divergences = cfg.store_divergences;
    if let Some(w) = cfg.step_size_window {
        s.adapt_options.step_size_window = w;
    }
    if let Some(w) = cfg.early_window {
        s.adapt_options.early_window = w;
    }
    s.walnuts = cfg.walnuts;
    if let Some(f) = cfg.mass_matrix_update_freq {
        s.adapt_options.mass_matrix_update_freq = f.max(1);
    }
}

fn run_chain(
    model: MeridianModel,
    cfg: &SamplerConfig,
    chain: u64,
) -> Result<ChainOutput, CoreError> {
    let start = Instant::now();
    let dim = model.dim();

    let mut init_rng = ChaCha8Rng::seed_from_u64(chain_seed(cfg.seed, chain, 1));
    let mut probe = model.clone();
    let mut grad = vec![0.0; dim];
    let r_init = cfg.init_radius.unwrap_or(2.0);
    let init = initial_point_with_radius(dim, r_init, &mut init_rng, |x| {
        probe.logp_grad(x, &mut grad)
    })
    .ok_or_else(|| {
        CoreError::Sampler(
            "could not find a finite starting point (uniform(-r, r), the origin, \
             and jitter around it)"
                .into(),
        )
    })?;

    let mut out = match cfg.adapt {
        Adapt::Diag => {
            let mut s = DiagNutsSettings::default();
            configure(&mut s, cfg);
            s.adapt_options.mass_matrix_options.use_grad_based_estimate =
                cfg.grad_based_mass_matrix;
            drive(&s, model, cfg, chain, &init)?
        }
        Adapt::LowRank => {
            let mut s = LowRankNutsSettings::default();
            configure(&mut s, cfg);
            drive(&s, model, cfg, chain, &init)?
        }
    };
    out.seconds = start.elapsed().as_secs_f64();
    Ok(out)
}

/// Tries of Stan's uniform(-2, 2) start before falling back to the origin.
const STAN_TRIES: usize = 20;
/// Jittered tries around the origin.
const JITTER_TRIES: usize = 100;

/// A starting point with a finite density, support-aware (D257). First Stan's
/// initialisation, uniform(-2, 2) on the unconstrained scale (unchanged wherever it
/// works, so fits that started before start the same way). Densities with a bounded
/// support, such as the count likelihoods' identity link (every expected count
/// positive), can have almost no finite point in that box while the origin (every
/// parameter at its prior's centre) is finite. Then: the origin, jittered by
/// uniform(-r, r) with r shrinking from 2 by 0.8 on every failure, and the origin
/// itself if no jitter is finite.
#[allow(dead_code)]
pub(crate) fn initial_point(
    dim: usize,
    rng: &mut ChaCha8Rng,
    logp: impl FnMut(&[f64]) -> f64,
) -> Option<Vec<f64>> {
    initial_point_with_radius(dim, 2.0, rng, logp)
}

pub(crate) fn initial_point_with_radius(
    dim: usize,
    radius: f64,
    rng: &mut ChaCha8Rng,
    mut logp: impl FnMut(&[f64]) -> f64,
) -> Option<Vec<f64>> {
    let rad = if radius.is_finite() && radius > 0.0 {
        radius
    } else {
        2.0
    };
    let mut x = vec![0.0; dim];
    for _ in 0..STAN_TRIES {
        for v in x.iter_mut() {
            *v = rng.random_range(-rad..rad);
        }
        if logp(&x).is_finite() {
            return Some(x);
        }
    }
    let origin = vec![0.0; dim];
    if !logp(&origin).is_finite() {
        return None;
    }
    let mut r = rad;
    for _ in 0..JITTER_TRIES {
        for v in x.iter_mut() {
            *v = rng.random_range(-r..r);
        }
        if logp(&x).is_finite() {
            return Some(x);
        }
        r *= 0.8;
    }
    Some(origin)
}

fn drive<S: Settings>(
    settings: &S,
    model: MeridianModel,
    cfg: &SamplerConfig,
    chain: u64,
    init: &[f64],
) -> Result<ChainOutput, CoreError> {
    let dim = model.dim();
    let mut rng = ChaCha8Rng::seed_from_u64(chain_seed(cfg.seed, chain, 0));
    let math = CpuMath::new(Density { model });
    let mut sampler = settings
        .new_chain(chain, math, &mut rng)
        .map_err(|e| CoreError::Sampler(e.to_string()))?;
    sampler
        .set_position(init)
        .map_err(|e| CoreError::Sampler(e.to_string()))?;

    let total = cfg.warmup + cfg.draws;
    let mut out = ChainOutput {
        unconstrained: Vec::with_capacity(cfg.draws * dim),
        divergence_points: Vec::new(),
        stats: SampleStats::default(),
        n_gradients: 0,
        seconds: 0.0,
    };
    for i in 0..total {
        let (pos, _expanded, mut stats, progress) = sampler
            .expanded_draw()
            .map_err(|e| CoreError::Sampler(e.to_string()))?;
        out.n_gradients += progress.num_gradients;
        if i < cfg.warmup {
            continue;
        }
        out.unconstrained.extend_from_slice(&pos);
        let math = sampler.math();
        let mut energy = f64::NAN;
        let mut logp = f64::NAN;
        let mut depth = 0u64;
        for (name, value) in stats.get_all(&(&*math).into()) {
            if cfg.store_divergences
                && progress.diverging
                && name.ends_with("divergence_start")
                && let Some(Value::F64(v)) = &value
                && v.len() == dim
            {
                out.divergence_points.extend_from_slice(v);
            }
            match name {
                "energy" => energy = stat_f64(&value).unwrap_or(f64::NAN),
                "logp" => logp = stat_f64(&value).unwrap_or(f64::NAN),
                "depth" => depth = stat_f64(&value).map(|d| d as u64).unwrap_or(0),
                _ => {}
            }
        }
        out.stats.diverging.push(progress.diverging);
        out.stats.n_steps.push(progress.num_steps);
        out.stats.step_size.push(progress.step_size);
        out.stats.energy.push(energy);
        out.stats.logp.push(logp);
        out.stats.depth.push(depth);
    }
    Ok(out)
}

/// Fit the model: `cfg.chains` chains on up to `cfg.threads` threads.
pub fn fit(model: &MeridianModel, cfg: &SamplerConfig) -> Result<FitResult, CoreError> {
    if cfg.chains == 0 || cfg.draws == 0 {
        return Err(CoreError::Invalid(
            "need at least one chain and one draw".into(),
        ));
    }
    let start = Instant::now();
    let threads = cfg.threads.clamp(1, cfg.chains);
    let mut outputs: Vec<Option<Result<ChainOutput, CoreError>>> =
        (0..cfg.chains).map(|_| None).collect();
    // Chains are handed out in index order to a fixed pool of threads.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(&mut outputs);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let c = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if c >= cfg.chains {
                        break;
                    }
                    let r = run_chain(model.clone(), cfg, c as u64);
                    results.lock().expect("poisoned")[c] = Some(r);
                }
            });
        }
    });

    let dim = model.dim();
    let mut res = FitResult {
        chains: cfg.chains,
        draws: cfg.draws,
        param_names: model.layout.names.clone(),
        ..Default::default()
    };
    for out in outputs {
        let out = out.expect("every chain ran")?;
        for row in out.unconstrained.chunks(dim) {
            let x = model.constrain(row);
            res.quantities.push(generated_quantities(model, &x));
            res.params.extend_from_slice(&x);
        }
        if cfg.keep_unconstrained {
            res.unconstrained.extend_from_slice(&out.unconstrained);
        }
        for row in out.divergence_points.chunks(dim) {
            // the sampler's coordinates (D205) to the model's
            let mut u = row.to_vec();
            model.reparam.to_model(&mut u);
            res.divergence_points.extend_from_slice(&u);
            res.divergence_chains.push(res.chain_seconds.len());
        }
        let st = out.stats;
        res.stats.diverging.extend(st.diverging);
        res.stats.depth.extend(st.depth);
        res.stats.n_steps.extend(st.n_steps);
        res.stats.energy.extend(st.energy);
        res.stats.logp.extend(st.logp);
        res.stats.step_size.extend(st.step_size);
        res.n_gradients.push(out.n_gradients);
        res.chain_seconds.push(out.seconds);
    }
    res.wall_seconds = start.elapsed().as_secs_f64();
    Ok(res)
}

#[cfg(test)]
mod init_tests {
    use super::*;

    #[test]
    fn stan_start_is_kept_where_it_is_finite() {
        let mut a = ChaCha8Rng::seed_from_u64(7);
        let mut b = ChaCha8Rng::seed_from_u64(7);
        let x = initial_point(5, &mut a, |_| 0.0).unwrap();
        let y: Vec<f64> = (0..5).map(|_| b.random_range(-2.0..2.0)).collect();
        assert_eq!(x, y);
    }

    #[test]
    fn a_narrow_support_around_the_origin_is_found() {
        // finite only where every coordinate is within 0.05 of 0: uniform(-2, 2) in 10
        // dimensions essentially never lands there
        let inside = |x: &[f64]| {
            if x.iter().all(|v| v.abs() < 0.05) {
                -x.iter().map(|v| v * v).sum::<f64>()
            } else {
                f64::NEG_INFINITY
            }
        };
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let x = initial_point(10, &mut rng, inside).unwrap();
        assert!(inside(&x).is_finite());
        assert!(x.iter().any(|v| *v != 0.0), "jittered, not just the origin");
    }

    #[test]
    fn the_origin_is_the_last_resort_and_none_if_it_is_infinite() {
        let only_origin = |x: &[f64]| {
            if x.iter().all(|v| *v == 0.0) {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        };
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        assert_eq!(initial_point(3, &mut rng, only_origin), Some(vec![0.0; 3]));
        let nowhere = |_: &[f64]| f64::NEG_INFINITY;
        assert_eq!(initial_point(3, &mut rng, nowhere), None);
    }
}

//! Robyn's hyperparameter search (`robyn_run` -> `robyn_train` ->
//! `robyn_mmm`, `R/model.R`): trials of `ceiling(iterations / workers)`
//! rounds; each round asks the optimiser for `workers` points, scales them to
//! the hyperparameter bounds (`qunif(signif(v, 10), lo, hi)`), fits them (in
//! parallel) and tells the optimiser (NRMSE, DECOMP.RSSD[, MAPE.LIFT]).
//!
//! Trials are independent (trial `t` is seeded with `seed + t`, as in Robyn)
//! and run in parallel too, so a search's result depends on its inputs and
//! seed only, never on the number of threads.
//!
//! Searched hyperparameters are the media ones (sorted by name, as Robyn's
//! `hyper_names` sorts them), then `lambda` (Robyn's `lambda_hp` in [0, 1])
//! and, with time-series validation, `train_size`. A range whose bounds are
//! equal is fixed and not searched (Robyn's `hyper_bound_list_fixed`).

use crate::error::{Result, ScreenError};
use crate::model::{self, Fit, Hyper, MediaHyper, Prepared};
use crate::optim::{self, Algo};
use crate::rmath;
use crate::transform::AdstockKind;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// A hyperparameter's bounds; `lo == hi` fixes it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Range {
    pub lo: f64,
    pub hi: f64,
}

impl Range {
    fn fixed(&self) -> bool {
        self.lo == self.hi
    }
}

/// Bounds for one media variable. Geometric adstock uses `theta`, Weibull
/// `shape` and `scale`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediaSpace {
    #[serde(default)]
    pub theta: Option<Range>,
    #[serde(default)]
    pub shape: Option<Range>,
    #[serde(default)]
    pub scale: Option<Range>,
    pub alpha: Range,
    pub gamma: Range,
}

fn default_lambda() -> Range {
    Range { lo: 0.0, hi: 1.0 }
}

fn default_train() -> Range {
    Range { lo: 0.5, hi: 0.8 }
}

/// The hyperparameter space: one entry per media variable (paid then
/// organic, as `ScreenData::vars` lists them).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Space {
    pub media: Vec<MediaSpace>,
    /// Robyn's `lambda_hp`, scaled to `[lambda_min, lambda_max]`.
    #[serde(default = "default_lambda")]
    pub lambda: Range,
    /// Used only with time-series validation.
    #[serde(default = "default_train")]
    pub train_size: Range,
}

fn default_workers() -> usize {
    8
}

/// How to search.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    pub iterations: usize,
    pub trials: usize,
    /// Points per round (Robyn's `cores`): it changes the search, not just
    /// its speed.
    #[serde(default = "default_workers")]
    pub workers: usize,
    pub seed: u64,
    #[serde(default)]
    pub algo: Algo,
    /// nevergrad's objective weights (NRMSE, DECOMP.RSSD[, MAPE.LIFT]);
    /// default all 1.
    #[serde(default)]
    pub objective_weights: Option<Vec<f64>>,
}

/// One searched model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// Robyn's `solID`: `trial_iterNG_iterPar`.
    pub sol_id: String,
    pub trial: usize,
    pub iter_ng: usize,
    pub iter_par: usize,
    pub hyper: Hyper,
    #[serde(with = "crate::nf::f")]
    pub lambda_hp: f64,
    pub fit: Fit,
}

/// Everything a search returns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    /// Searched hyperparameter names, in the optimiser's order.
    pub names: Vec<String>,
    pub models: Vec<Model>,
    /// Fits that failed, or whose objectives can't be ranked (NaN, or an
    /// infinite NRMSE or MAPE.LIFT): counted, told to the optimiser as
    /// infinitely bad, and left out of `models`.
    pub failed: usize,
    pub rounds: usize,
}

/// R's `signif(x, digits)`.
fn signif(x: f64, digits: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let e = x.abs().log10().floor() as i32 + 1;
    rmath::round_digits(x, digits - e)
}

/// Collation key approximating R's `sort()` in an English locale: letters
/// compared case-insensitively with punctuation ignored first, then by bytes.
fn collate(a: &str, b: &str) -> std::cmp::Ordering {
    let key = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    key(a).cmp(&key(b)).then_with(|| a.cmp(b))
}

#[derive(Clone, Copy, Debug)]
enum Slot {
    Theta(usize),
    Shape(usize),
    Scale(usize),
    Alpha(usize),
    Gamma(usize),
    Lambda,
    Train,
}

struct Plan {
    names: Vec<String>,
    slots: Vec<(Slot, Range)>,
}

fn plan(prep: &Prepared, space: &Space) -> Result<Plan> {
    if space.media.len() != prep.media.len() {
        return Err(ScreenError::Hyper(format!(
            "{} media ranges for {} media variables",
            space.media.len(),
            prep.media.len()
        )));
    }
    let mut media: Vec<(String, Slot, Range)> = Vec::new();
    for (k, (ms, &j)) in space.media.iter().zip(&prep.media).enumerate() {
        let name = &prep.data.vars[j].name;
        let need = |r: Option<Range>, what: &str| {
            r.ok_or_else(|| ScreenError::Hyper(format!("{name}: no {what} range")))
        };
        match prep.config.adstock {
            AdstockKind::Geometric => media.push((
                format!("{name}_thetas"),
                Slot::Theta(k),
                need(ms.theta, "theta")?,
            )),
            _ => {
                media.push((
                    format!("{name}_shapes"),
                    Slot::Shape(k),
                    need(ms.shape, "shape")?,
                ));
                media.push((
                    format!("{name}_scales"),
                    Slot::Scale(k),
                    need(ms.scale, "scale")?,
                ));
            }
        }
        media.push((format!("{name}_alphas"), Slot::Alpha(k), ms.alpha));
        media.push((format!("{name}_gammas"), Slot::Gamma(k), ms.gamma));
    }
    media.sort_by(|a, b| collate(&a.0, &b.0));
    media.push(("lambda".into(), Slot::Lambda, space.lambda));
    let train = if prep.config.ts_validation {
        space.train_size
    } else {
        Range { lo: 1.0, hi: 1.0 }
    };
    media.push(("train_size".into(), Slot::Train, train));
    for (n, _, r) in &media {
        if !r.lo.is_finite() || !r.hi.is_finite() || r.lo > r.hi {
            return Err(ScreenError::Hyper(format!(
                "{n}: bounds must be finite with lo <= hi"
            )));
        }
    }
    Ok(Plan {
        names: media.iter().map(|m| m.0.clone()).collect(),
        slots: media.iter().map(|m| (m.1, m.2)).collect(),
    })
}

impl Plan {
    fn searched(&self) -> Vec<usize> {
        (0..self.slots.len())
            .filter(|&i| !self.slots[i].1.fixed())
            .collect()
    }

    /// Hyperparameters for an optimiser point (one value per searched slot).
    fn hyper(&self, prep: &Prepared, v: &[f64]) -> (Hyper, f64) {
        let mut media = vec![MediaHyper::default(); prep.media.len()];
        let mut lambda_hp = 0.0;
        let mut train = 1.0;
        let mut it = v.iter();
        for (slot, r) in &self.slots {
            let x = if r.fixed() {
                r.lo
            } else {
                let p = signif(*it.next().expect("one value per searched slot"), 10);
                r.lo + p * (r.hi - r.lo)
            };
            match *slot {
                Slot::Theta(k) => media[k].theta = x,
                Slot::Shape(k) => media[k].shape = x,
                Slot::Scale(k) => media[k].scale = x,
                Slot::Alpha(k) => media[k].alpha = x,
                Slot::Gamma(k) => media[k].gamma = x,
                Slot::Lambda => lambda_hp = x,
                Slot::Train => train = x,
            }
        }
        (
            Hyper {
                media,
                lambda: prep.lambda_from_hp(lambda_hp),
                train_size: train,
            },
            lambda_hp,
        )
    }
}

/// Whether a fit's objectives can be ranked: NRMSE and MAPE.LIFT finite,
/// DECOMP.RSSD not NaN (it is infinite, by Robyn's definition, for a model
/// with no paid effect). Anything else counts as a failed fit.
fn usable(fit: &Fit, calibrated: bool) -> bool {
    fit.nrmse.is_finite() && !fit.decomp_rssd.is_nan() && (!calibrated || fit.mape.is_finite())
}

fn losses(fit: &Fit, calibrated: bool) -> Vec<f64> {
    if calibrated {
        vec![fit.nrmse, fit.decomp_rssd, fit.mape]
    } else {
        vec![fit.nrmse, fit.decomp_rssd]
    }
}

/// Stream tag for the optimiser of one trial.
const STREAM_OPTIM: u64 = 1;

/// The random stream of `seed` and `tags` (ChaCha8 keyed by a splitmix64
/// hash, as `engine/geo`).
pub fn stream(seed: u64, tags: &[u64]) -> ChaCha8Rng {
    use rand::SeedableRng;
    fn splitmix64(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    let mut key = [0u8; 32];
    let mut h = splitmix64(seed);
    for (i, chunk) in key.chunks_mut(8).enumerate() {
        let mut v = h;
        for &t in tags {
            v = splitmix64(v ^ splitmix64(t.wrapping_add(i as u64 + 1)));
        }
        chunk.copy_from_slice(&v.to_le_bytes());
        h = splitmix64(h);
    }
    ChaCha8Rng::from_seed(key)
}

fn run_trial(
    prep: &Prepared,
    plan: &Plan,
    cfg: &SearchConfig,
    trial: usize,
) -> (Vec<Model>, usize, usize) {
    let calibrated = !prep.studies.is_empty();
    let n_obj = if calibrated { 3 } else { 2 };
    let weights = cfg
        .objective_weights
        .clone()
        .filter(|w| w.len() == n_obj)
        .unwrap_or_else(|| vec![1.0; n_obj]);
    let searched = plan.searched();
    let workers = cfg.workers.max(1);
    let rounds = cfg.iterations.div_ceil(workers);
    let mut rng = stream(cfg.seed.wrapping_add(trial as u64), &[STREAM_OPTIM]);
    let mut opt = optim::build(cfg.algo, searched.len().max(1), workers, weights);
    let mut models = Vec::with_capacity(rounds * workers);
    let mut failed = 0usize;
    for round in 1..=rounds {
        let asked: Vec<optim::Asked> = (0..workers).map(|_| opt.ask(&mut rng)).collect();
        let fits: Vec<(Hyper, f64, Option<Fit>)> = asked
            .par_iter()
            .map(|a| {
                let (h, hp) = plan.hyper(prep, &a.value[..searched.len()]);
                let f = model::fit(prep, &h).ok();
                (h, hp, f)
            })
            .collect();
        for (co, (a, (h, hp, f))) in asked.iter().zip(fits).enumerate() {
            match f.filter(|fit| usable(fit, calibrated)) {
                Some(fit) => {
                    opt.tell(a.id, &losses(&fit, calibrated), &mut rng);
                    models.push(Model {
                        sol_id: format!("{}_{}_{}", trial, round, co + 1),
                        trial,
                        iter_ng: round,
                        iter_par: co + 1,
                        hyper: h,
                        lambda_hp: hp,
                        fit,
                    });
                }
                None => {
                    failed += 1;
                    opt.tell(a.id, &vec![f64::INFINITY; n_obj], &mut rng);
                }
            }
        }
    }
    (models, failed, rounds)
}

/// Run the search: `trials` trials of `iterations` fits each.
pub fn search(prep: &Prepared, space: &Space, cfg: &SearchConfig) -> Result<SearchResult> {
    if cfg.iterations == 0 || cfg.trials == 0 {
        return Err(ScreenError::Input(
            "iterations and trials must be positive".into(),
        ));
    }
    let plan = plan(prep, space)?;
    if plan.searched().is_empty() {
        return Err(ScreenError::Hyper(
            "every hyperparameter is fixed: nothing to search".into(),
        ));
    }
    let out: Vec<(Vec<Model>, usize, usize)> = (1..=cfg.trials)
        .into_par_iter()
        .map(|t| run_trial(prep, &plan, cfg, t))
        .collect();
    let rounds = out.first().map(|o| o.2).unwrap_or(0);
    let failed = out.iter().map(|o| o.1).sum();
    let models = out.into_iter().flat_map(|o| o.0).collect();
    Ok(SearchResult {
        names: plan
            .searched()
            .iter()
            .map(|&i| plan.names[i].clone())
            .collect(),
        models,
        failed,
        rounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrankable_objectives_are_failures() {
        let prep = crate::model::tests::toy_prepared();
        let h = Hyper {
            media: vec![
                crate::model::MediaHyper {
                    theta: 0.3,
                    alpha: 1.5,
                    gamma: 0.6,
                    ..Default::default()
                };
                3
            ],
            lambda: prep.lambda_from_hp(0.1),
            train_size: 1.0,
        };
        let fit = crate::model::fit(&prep, &h).unwrap();
        assert!(usable(&fit, false));
        let mut f = fit.clone();
        f.decomp_rssd = f64::INFINITY; // Robyn's value for no paid effect
        assert!(usable(&f, false));
        f.decomp_rssd = f64::NAN;
        assert!(!usable(&f, false));
        let mut f = fit.clone();
        f.nrmse = f64::NAN;
        assert!(!usable(&f, false));
        let mut f = fit.clone();
        f.mape = f64::NAN;
        assert!(usable(&f, false) && !usable(&f, true));
        f.mape = f64::INFINITY;
        assert!(!usable(&f, true));
    }

    #[test]
    fn signif_like_r() {
        assert_eq!(signif(0.123456789012345, 10), 0.123456789);
        assert_eq!(signif(0.000123456789012345, 10), 0.0001234567890);
        assert_eq!(signif(0.0, 10), 0.0);
    }

    #[test]
    fn collation_ignores_case_and_punctuation() {
        let mut v = vec![
            "tv_S_thetas",
            "TV_alphas",
            "facebook_S_alphas",
            "facebook_I_gammas",
        ];
        v.sort_by(|a, b| collate(a, b));
        assert_eq!(
            v,
            vec![
                "facebook_I_gammas",
                "facebook_S_alphas",
                "TV_alphas",
                "tv_S_thetas"
            ]
        );
    }

    #[test]
    fn search_is_reproducible_and_finds_better_models() {
        let prep = model::tests::toy_prepared();
        let space = Space {
            media: (0..prep.media.len())
                .map(|_| MediaSpace {
                    theta: Some(Range { lo: 0.0, hi: 0.8 }),
                    shape: None,
                    scale: None,
                    alpha: Range { lo: 0.5, hi: 3.0 },
                    gamma: Range { lo: 0.3, hi: 1.0 },
                })
                .collect(),
            lambda: default_lambda(),
            train_size: default_train(),
        };
        let cfg = SearchConfig {
            iterations: 160,
            trials: 2,
            workers: 8,
            seed: 7,
            algo: Algo::TwoPointsDe,
            objective_weights: None,
        };
        let a = search(&prep, &space, &cfg).unwrap();
        let b = search(&prep, &space, &cfg).unwrap();
        // NaN fields (no validation split) make PartialEq useless here.
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
        assert_eq!(a.models.len(), 320);
        assert_eq!(a.models[0].sol_id, "1_1_1");
        let early: f64 = a.models[..40].iter().map(|m| m.fit.nrmse).sum::<f64>() / 40.0;
        let late: f64 = a.models[120..160].iter().map(|m| m.fit.nrmse).sum::<f64>() / 40.0;
        assert!(late < early, "{late} vs {early}");
    }
}

//! Count KPIs: Poisson and negative binomial likelihoods (D204).
//!
//! Gradients are checked against num-dual and finite differences in
//! `gradients.rs` (cases `poisson_counts`, `negative_binomial_per_geo_masked`)
//! and against a Stan twin in `oracles/core`. This file checks the semantics:
//! the pointwise log-likelihood is the pmf and sums to the density's likelihood
//! term, masked cells never reach the density, bad counts are refused, and a
//! fit recovers the ROI and dispersion of a count world generated outside the
//! model's own code.
//!
//! The count world here is minimal and local: the business-model worlds of
//! `engine/worlds` (branch ms-worlds) weren't merged when this was written, so
//! there was no count world there to use.

mod common;

use caliper_core::synth::{SynthSpec, synthetic_count_input};
use caliper_core::{Likelihood, MeridianModel, MmmInput, ModelConfig, SamplerConfig, fit};
use common::{TestRng, reference_logp_means};
use nuts_rs::rand::rngs::ChaCha8Rng;
use nuts_rs::rand::{RngExt, SeedableRng};

fn ln_factorial(y: f64) -> f64 {
    (1..=(y as u64)).map(|k| (k as f64).ln()).sum()
}

/// The pmf written out independently: Poisson, or NB2 with mean `lam` and
/// variance `lam + k lam^2`, ln Γ(y + 1/k) - ln Γ(1/k) as a finite sum.
fn pmf(y: f64, lam: f64, k: Option<f64>) -> f64 {
    match k {
        None => y * lam.ln() - lam - ln_factorial(y),
        Some(k) => {
            let phi = 1.0 / k;
            let lg: f64 = (0..(y as u64)).map(|j| (phi + j as f64).ln()).sum();
            lg - ln_factorial(y) + phi * (phi / (phi + lam)).ln() + y * (lam / (phi + lam)).ln()
        }
    }
}

fn prior_sum(model: &MeridianModel, x: &[f64]) -> f64 {
    let p = &model.layout.priors;
    p.iter().zip(x).map(|(p, &v)| p.lpdf(v).0).sum()
}

fn nb() -> ModelConfig {
    ModelConfig {
        likelihood: Likelihood::NegativeBinomial,
        ..Default::default()
    }
}

#[test]
fn layout_has_dispersion_only_for_the_negative_binomial() {
    let input = synthetic_count_input(SynthSpec::new(3, 20, 2, 0, 1), 2e5);
    let pois = ModelConfig {
        likelihood: Likelihood::Poisson,
        ..Default::default()
    };
    let p = MeridianModel::new(&input, pois).unwrap();
    assert!(p.layout.sigma.is_empty() && p.layout.dispersion.is_empty());
    let n = MeridianModel::new(&input, nb()).unwrap();
    assert!(n.layout.sigma.is_empty() && n.layout.dispersion.len() == 1);
    assert_eq!(n.dim(), p.dim() + 1);
    let per_geo = ModelConfig {
        unique_sigma_for_each_geo: true,
        ..nb()
    };
    let g = MeridianModel::new(&input, per_geo).unwrap();
    assert_eq!(g.layout.dispersion.len(), 3);
    assert!(g.layout.names.iter().any(|s| s == "dispersion.3"));
}

fn masked_input() -> (MmmInput, Vec<bool>) {
    let mut input = synthetic_count_input(SynthSpec::new(3, 24, 2, 1, 2), 2e5);
    let mut known = vec![true; 72];
    known[4] = false;
    known[40] = false;
    input.kpi[4] = f64::NAN;
    input.kpi[40] = 0.5; // not a count, but never read
    input.kpi_observed = Some(known.clone());
    let mut hold = vec![false; 72];
    hold[23] = true;
    input.holdout = Some(hold);
    (input, known)
}

#[test]
fn pointwise_log_lik_is_the_pmf_and_sums_to_the_likelihood() {
    let (input, known) = masked_input();
    for lik in [Likelihood::Poisson, Likelihood::NegativeBinomial] {
        let cfg = ModelConfig {
            likelihood: lik,
            ..Default::default()
        };
        let mut model = MeridianModel::new(&input, cfg).unwrap();
        let mut rng = TestRng::new(5);
        let mut ll = vec![0.0; 72];
        for _ in 0..20 {
            let u = rng.point_in_support(&mut model, 1.5);
            let x = model.constrain(&u);
            model.pointwise_log_lik(&x, &mut ll);
            let d = model.data.clone();
            let mut total = 0.0;
            for i in 0..72 {
                if !known[i] {
                    assert!(ll[i].is_nan());
                    continue;
                }
                assert!(ll[i].is_finite() && ll[i] <= 0.0);
                if d.observed[i] {
                    total += ll[i];
                }
            }
            // Held-out cell 23 is scored but not in the density.
            assert!(!d.observed[23] && d.kpi_known[23]);
            let want = model.logp_constrained(&x) - prior_sum(&model, &x);
            assert!(
                (total - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "{total} vs {want}"
            );
            let k = (lik == Likelihood::NegativeBinomial).then(|| x[model.layout.dispersion.start]);
            // The pmf at the independent reference's expected counts. Held-out
            // cells aren't in the reference density, so only observed ones here.
            let mut lam = Vec::new();
            reference_logp_means(&model, &u, Some(&mut lam));
            for i in (0..72).filter(|&i| d.observed[i]) {
                let lam = lam[i];
                let want = pmf(input.kpi[i], lam, k);
                assert!(
                    (ll[i] - want).abs() <= 1e-10 * (1.0 + want.abs()),
                    "cell {i}: {} vs {want}",
                    ll[i]
                );
            }
        }
    }
}

#[test]
fn masked_counts_never_reach_the_density() {
    let base = synthetic_count_input(SynthSpec::new(4, 30, 2, 1, 3), 2e5);
    let mut known = vec![true; 120];
    for i in [3, 17, 64, 99] {
        known[i] = false;
    }
    let with = |fill: f64| {
        let mut inp = base.clone();
        for (i, &k) in known.iter().enumerate() {
            if !k {
                inp.kpi[i] = fill;
            }
        }
        inp.kpi_observed = Some(known.clone());
        inp
    };
    let mut a = MeridianModel::new(&with(f64::NAN), nb()).unwrap();
    let mut b = MeridianModel::new(&with(1e6), nb()).unwrap();
    let mut rng = TestRng::new(4);
    for _ in 0..50 {
        let u = rng.point_in_support(&mut a, 1.5);
        let (mut ga, mut gb) = (vec![0.0; a.dim()], vec![0.0; a.dim()]);
        assert_eq!(
            a.logp_grad(&u, &mut ga).to_bits(),
            b.logp_grad(&u, &mut gb).to_bits()
        );
        assert_eq!(ga, gb);
    }
}

#[test]
fn counts_must_be_whole_and_non_negative() {
    for bad in [2.5, -1.0] {
        let mut input = synthetic_count_input(SynthSpec::new(3, 20, 2, 0, 1), 2e5);
        input.kpi[7] = bad;
        let err = MeridianModel::new(&input, nb()).unwrap_err().to_string();
        assert!(err.contains("whole, non-negative"), "{err}");
    }
}

/// A count world: weekly orders per geo with a seasonal baseline, two channels
/// with geometric carryover and Hill saturation, generated here rather than by
/// the model (different adstock normalisation, no knots), and counts drawn
/// from a Poisson or a negative binomial (gamma-Poisson mixture) around it.
/// Returns the input and each channel's true ROI over the window (revenue from
/// the channel's orders over its spend, `value` per order).
fn count_world(seed: u64, dispersion: Option<f64>) -> (MmmInput, Vec<f64>) {
    let (gn, tn, mn) = (8, 104, 2);
    let value = 15.0;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut unif = move || rng.random_range(0.0..1.0f64);
    let pop: Vec<f64> = (0..gn).map(|_| 2e4 + 8e4 * unif()).collect();
    let decay = [0.5, 0.2];
    let lift = [0.012, 0.0045]; // orders per person per week at saturation
    let mut spend = vec![0.0; gn * tn * mn];
    let mut mean = vec![0.0; gn * tn];
    let mut inc = [0.0; 2];
    for g in 0..gn {
        let base = 0.004 * (0.8 + 0.4 * unif());
        for t in 0..tn {
            let season = 1.0 + 0.2 * (2.0 * std::f64::consts::PI * t as f64 / 52.0).sin();
            mean[g * tn + t] = pop[g] * base * season;
        }
        for m in 0..mn {
            let level = pop[g] * 0.02 * (0.7 + 0.6 * unif());
            for t in 0..tn {
                let on = unif() > 0.2;
                let s = if on {
                    level * (0.3 + 1.4 * unif())
                } else {
                    0.0
                };
                spend[(g * tn + t) * mn + m] = s;
            }
            let half = 4.0 * level / pop[g];
            let mut a = 0.0;
            for t in 0..tn {
                a = decay[m] * a + spend[(g * tn + t) * mn + m] / pop[g];
                let orders = pop[g] * lift[m] * a / (a + half);
                mean[g * tn + t] += orders;
                inc[m] += orders;
            }
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x9e37);
    let kpi: Vec<f64> = mean
        .iter()
        .map(|&mu| {
            let lam = match dispersion {
                None => mu,
                Some(k) => gamma(&mut rng, 1.0 / k) * mu * k,
            };
            poisson(&mut rng, lam)
        })
        .collect();
    let total: Vec<f64> = (0..mn)
        .map(|m| (0..gn * tn).map(|i| spend[i * mn + m]).sum())
        .collect();
    let roi = (0..mn).map(|m| inc[m] * value / total[m]).collect();
    let input = MmmInput {
        n_geos: gn,
        n_times: tn,
        n_channels: mn,
        n_controls: 0,
        kpi,
        population: pop,
        media: spend.clone(),
        spend,
        controls: Vec::new(),
        revenue_per_kpi: Some(vec![value; gn * tn]),
        holdout: None,
        kpi_observed: None,
    };
    (input, roi)
}

fn std_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = rng.random_range(f64::EPSILON..1.0);
    let u2: f64 = rng.random_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Gamma(shape, 1), Marsaglia and Tsang (shape >= 1 here).
fn gamma(rng: &mut ChaCha8Rng, shape: f64) -> f64 {
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let z = std_normal(rng);
        let v = (1.0 + c * z).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u: f64 = rng.random_range(0.0..1.0);
        if u.ln() < 0.5 * z * z + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

/// Poisson(lam), exactly.
fn poisson(rng: &mut ChaCha8Rng, lam: f64) -> f64 {
    // A sum of independent Poisson(lam / n) is Poisson(lam): keep each piece small
    // enough for inversion by multiplication.
    let n = (lam / 100.0).ceil().max(1.0);
    let l = (-lam / n).exp();
    let mut total = 0.0;
    for _ in 0..n as usize {
        let mut p = 1.0;
        loop {
            p *= rng.random_range(0.0..1.0f64);
            if p <= l {
                break;
            }
            total += 1.0;
        }
    }
    total
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0)).sqrt();
    (m, s)
}

/// Truth recovery: each channel's posterior ROI covers the world's within 3
/// posterior sd and its mean is within 35% of the truth, and the negative
/// binomial's dispersion covers the world's.
#[test]
fn a_count_fit_recovers_the_worlds_roi_and_dispersion() {
    let runs = [
        (Likelihood::Poisson, None),
        (Likelihood::NegativeBinomial, Some(0.04)),
    ];
    for (seed, (lik, k_true)) in [11, 12, 13].into_iter().flat_map(|s| runs.map(|r| (s, r))) {
        let (input, roi_true) = count_world(seed, k_true);
        let cfg = ModelConfig {
            likelihood: lik,
            max_lag: 6,
            ..Default::default()
        };
        let model = MeridianModel::new(&input, cfg).unwrap();
        let sc = SamplerConfig {
            chains: 2,
            warmup: 600,
            draws: 300,
            seed: 3,
            ..Default::default()
        };
        let r = fit(&model, &sc).unwrap();
        let dim = r.param_names.len();
        let col = |name: &str| -> Vec<f64> {
            let j = r.param_names.iter().position(|n| n == name).unwrap();
            (0..r.params.len() / dim)
                .map(|i| r.params[i * dim + j])
                .collect()
        };
        let div = r.stats.diverging.iter().filter(|&&d| d).count();
        assert!(div < 15, "{lik:?} world {seed}: {div} divergences");
        for (m, &truth) in roi_true.iter().enumerate() {
            let (mean, sd) = mean_sd(&col(&format!("roi_m.{}", m + 1)));
            eprintln!(
                "{lik:?} world {seed} roi_m.{}: truth {truth:.3}, posterior {mean:.3} ± {sd:.3}",
                m + 1
            );
            assert!(
                (mean - truth).abs() <= 3.0 * sd,
                "{lik:?} channel {m}: {mean} ± {sd} vs {truth}"
            );
            assert!(
                (mean - truth).abs() <= 0.35 * truth,
                "{lik:?} channel {m}: {mean} vs {truth}"
            );
        }
        if let Some(k) = k_true {
            let (mean, sd) = mean_sd(&col("dispersion"));
            eprintln!("dispersion: truth {k}, posterior {mean:.4} ± {sd:.4}");
            assert!(
                (mean - k).abs() <= 3.0 * sd,
                "dispersion {mean} ± {sd} vs {k}"
            );
        }
    }
}

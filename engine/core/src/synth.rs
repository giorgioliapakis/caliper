//! Small synthetic datasets for tests and benchmarks.
//!
//! Not the world generator (that is `engine/worlds`): these are plain,
//! seeded datasets of a given shape whose KPI follows the model's own form,
//! so fits converge and gradient checks run on realistic magnitudes.

use nuts_rs::rand::RngExt;
use nuts_rs::rand::SeedableRng;
use nuts_rs::rand::rngs::ChaCha8Rng;

use crate::adstock;
use crate::data::MmmInput;

/// Shape and seed of a synthetic dataset.
#[derive(Debug, Clone, Copy)]
pub struct SynthSpec {
    pub n_geos: usize,
    pub n_times: usize,
    pub n_channels: usize,
    pub n_controls: usize,
    pub seed: u64,
    /// Fraction of media cells set to zero (flighting).
    pub zero_fraction: f64,
    /// Provide impressions as media (spend stays separate).
    pub with_exposure: bool,
}

impl SynthSpec {
    pub fn new(
        n_geos: usize,
        n_times: usize,
        n_channels: usize,
        n_controls: usize,
        seed: u64,
    ) -> Self {
        SynthSpec {
            n_geos,
            n_times,
            n_channels,
            n_controls,
            seed,
            zero_fraction: 0.15,
            with_exposure: true,
        }
    }
}

fn normal(rng: &mut ChaCha8Rng) -> f64 {
    // Box-Muller.
    let u1: f64 = rng.random_range(f64::EPSILON..1.0);
    let u2: f64 = rng.random_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// A dataset with a revenue KPI.
pub fn synthetic_input(spec: SynthSpec) -> MmmInput {
    let SynthSpec {
        n_geos: g_n,
        n_times: t_n,
        n_channels: m_n,
        n_controls: c_n,
        seed,
        zero_fraction,
        with_exposure,
    } = spec;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let population: Vec<f64> = (0..g_n)
        .map(|_| 1e5 * (0.5 + 4.5 * rng.random_range(0.0..1.0f64)))
        .collect();
    let cpm: Vec<f64> = (0..m_n)
        .map(|_| 2.0 + 10.0 * rng.random_range(0.0..1.0f64))
        .collect();
    let mut media = vec![0.0; g_n * t_n * m_n];
    let mut spend = vec![0.0; g_n * t_n * m_n];
    for g in 0..g_n {
        for m in 0..m_n {
            let level = population[g] * (0.5 + rng.random_range(0.0..1.0f64));
            for t in 0..t_n {
                let season =
                    1.0 + 0.3 * (2.0 * std::f64::consts::PI * t as f64 / 52.0 + m as f64).sin();
                let on = rng.random_range(0.0..1.0f64) >= zero_fraction;
                let v = if on {
                    level * season * (0.4 * normal(&mut rng)).exp()
                } else {
                    0.0
                };
                let i = (g * t_n + t) * m_n + m;
                media[i] = v;
                spend[i] = v * cpm[m] / 1000.0;
            }
        }
    }
    let mut controls = vec![0.0; g_n * t_n * c_n];
    for v in controls.iter_mut() {
        *v = normal(&mut rng);
    }
    // KPI: baseline per geo + trend + media effects + controls + noise, all
    // proportional to population so geos share a scale after population scaling.
    let alpha: Vec<f64> = (0..m_n)
        .map(|_| 0.2 + 0.6 * rng.random_range(0.0..1.0f64))
        .collect();
    let roi: Vec<f64> = (0..m_n)
        .map(|_| 0.5 + 2.5 * rng.random_range(0.0..1.0f64))
        .collect();
    let mut kpi = vec![0.0; g_n * t_n];
    let window = 9.min(t_n);
    for g in 0..g_n {
        let base = population[g] * (8.0 + 4.0 * rng.random_range(0.0..1.0f64));
        for t in 0..t_n {
            let trend = 1.0 + 0.1 * (t as f64 / t_n as f64);
            let mut k = base * trend;
            for c in 0..c_n {
                k += 0.3 * population[g] * controls[(g * t_n + t) * c_n + c];
            }
            k += 0.5 * population[g] * normal(&mut rng);
            kpi[g * t_n + t] = k;
        }
        for m in 0..m_n {
            let x: Vec<f64> = (0..t_n).map(|t| spend[(g * t_n + t) * m_n + m]).collect();
            let mean_x = x.iter().sum::<f64>() / t_n as f64;
            let mut a = vec![0.0; t_n];
            adstock::adstock(&x, alpha[m], window, &mut a);
            for t in 0..t_n {
                let sat = a[t] / (a[t] + mean_x.max(1e-9));
                kpi[g * t_n + t] += roi[m] * 2.0 * mean_x * sat;
            }
        }
    }
    let media = if with_exposure { media } else { spend.clone() };
    MmmInput {
        n_geos: g_n,
        n_times: t_n,
        n_channels: m_n,
        n_controls: c_n,
        kpi,
        population,
        media,
        spend,
        controls,
        revenue_per_kpi: None,
        holdout: None,
        kpi_observed: None,
    }
}

/// A dataset with a count KPI: the revenue KPI of [`synthetic_input`] divided by
/// `value` (revenue per unit) and rounded, with `revenue_per_kpi = value`.
/// Not drawn from a count distribution: for gradient and density checks.
pub fn synthetic_count_input(spec: SynthSpec, value: f64) -> MmmInput {
    let mut inp = synthetic_input(spec);
    for k in inp.kpi.iter_mut() {
        *k = (*k / value).round().max(0.0);
    }
    inp.revenue_per_kpi = Some(vec![value; inp.n_geos * inp.n_times]);
    inp
}

//! The MMM as a generative model: parameters from the prior, then a KPI from the
//! likelihood. This is what SBC needs and what a fit never does.
//!
//! The linear predictor is computed here independently of the density code in
//! `caliper_core::model` (it shares only the adstock kernel and the analysis's
//! ROI-to-coefficient map), so a disagreement between the two shows up in SBC.
//! A test checks that the core's log-likelihood at the true parameters equals the
//! density of the noise drawn here.
//!
//! **Fixed KPI scaling.** Meridian (and the core) centre and scale the KPI by its
//! own mean and standard deviation before fitting, so the priors on the baseline,
//! the controls and the noise are on an axis set by the data. A prior that depends
//! on the data isn't a generative model, and SBC needs one. So SBC fixes the scaling
//! at the design's own KPI (or any constants) for both simulating and fitting
//! ([`with_kpi`]): the same model, with the scaling held constant (D331).

use caliper_core::adstock;
use caliper_core::config::Likelihood;
use caliper_core::{MeridianModel, Prepared, Prior, generated_quantities};
use rand::Rng;
use rand_distr::{Distribution, Gamma, Poisson, StandardNormal};

use crate::SbcError;

/// Tries for a truncated normal by rejection before giving up.
const TRUNC_TRIES: usize = 100_000;

/// One draw from a prior.
pub fn draw_prior<R: Rng + ?Sized>(prior: &Prior, rng: &mut R) -> Result<f64, SbcError> {
    let z = |rng: &mut R| -> f64 { StandardNormal.sample(rng) };
    Ok(match *prior {
        Prior::Normal { loc, scale } => loc + scale * z(rng),
        Prior::HalfNormal { scale } => (scale * z(rng)).abs(),
        Prior::LogNormal { mu, sigma } => (mu + sigma * z(rng)).exp(),
        Prior::Uniform { low, high } => low + (high - low) * rng.random::<f64>(),
        Prior::TruncatedNormal {
            loc,
            scale,
            low,
            high,
        } => {
            let mut out = None;
            for _ in 0..TRUNC_TRIES {
                let v = loc + scale * z(rng);
                if v >= low && v <= high {
                    out = Some(v);
                    break;
                }
            }
            out.ok_or_else(|| {
                SbcError::Unsupported(format!(
                    "a truncated normal with almost no mass in its bounds: {prior:?}"
                ))
            })?
        }
        Prior::LogNormalLowTail { mu, sigma, k } => {
            // The tail with its mass, else the Gaussian piece (z >= -k) by rejection
            // (Phi(k) >= 1/2, so a few tries).
            let tail = caliper_core::prior::low_tail_mass(k);
            let zz = if rng.random::<f64>() < tail {
                let e: f64 = -(1.0 - rng.random::<f64>()).ln();
                -k - e / k
            } else {
                loop {
                    let v = z(rng);
                    if v >= -k {
                        break v;
                    }
                }
            };
            (mu + sigma * zz).exp()
        }
        Prior::LogNormalWithObservation { .. } => {
            return Err(SbcError::Unsupported(
                "SBC can't draw from a prior updated by a test (log_normal_with_observation); \
                 run it on the uncalibrated model"
                    .into(),
            ));
        }
    })
}

/// Constrained parameters (layout order) drawn from the model's prior.
pub fn draw_params<R: Rng + ?Sized>(
    model: &MeridianModel,
    rng: &mut R,
) -> Result<Vec<f64>, SbcError> {
    model
        .layout
        .priors
        .iter()
        .map(|p| draw_prior(p, rng))
        .collect()
}

#[inline]
fn hill(a: f64, ec: f64, s: f64) -> f64 {
    if s == 1.0 {
        a / (a + ec)
    } else {
        let p = a.powf(s);
        p / (p + ec.powf(s))
    }
}

/// The model's expected KPI on the scaled axis, (G, T) row-major, at constrained `x`:
/// tau_g + mu_t + sum_m beta_gm hill(adstock(media)) + sum_c gamma_gc control (+ the
/// region-specific seasonality, D626).
pub fn linear_predictor(model: &MeridianModel, x: &[f64]) -> Vec<f64> {
    let d = &*model.data;
    let lay = &*model.layout;
    let (gn, tn, mn, cn) = (d.n_geos, d.n_times, d.n_channels, d.n_controls);
    let q = generated_quantities(model, x);
    let knots = &x[lay.knot_values.clone()];
    let mu: Vec<f64> = d
        .knots
        .per_time
        .iter()
        .map(|&(k0, w0, k1, w1)| w0 * knots[k0] + w1 * knots[k1])
        .collect();
    let alpha = &x[lay.alpha_m.clone()];
    let ec = &x[lay.ec_m.clone()];
    let mut pred = vec![0.0; gn * tn];
    let mut a = vec![0.0; tn];
    for g in 0..gn {
        let row = &mut pred[g * tn..(g + 1) * tn];
        for t in 0..tn {
            row[t] = q.tau_g[g] + mu[t];
        }
        for m in 0..mn {
            let off = (g * mn + m) * tn;
            adstock::adstock(&d.media_scaled[off..off + tn], alpha[m], d.window, &mut a);
            let b = q.beta_gm[g * mn + m];
            for t in 0..tn {
                row[t] += b * hill(a[t], ec[m], model.slope[m]);
            }
        }
        if cn > 0 {
            let gamma = &x[lay.gamma_c.clone()];
            let xi = &x[lay.xi_c.clone()];
            let dev = &x[lay.gamma_gc_dev.clone()];
            for c in 0..cn {
                let coef = gamma[c] + xi[c] * dev[g * cn + c];
                let z = &d.controls_scaled[(g * cn + c) * tn..(g * cn + c + 1) * tn];
                for t in 0..tn {
                    row[t] += coef * z[t];
                }
            }
        }
        // Region-specific seasonality (D626): deviations centred over geos.
        let pn = d.n_season;
        if pn > 0 {
            let xi = &x[lay.season_xi.clone()];
            let dev = &x[lay.season_dev.clone()];
            for p in 0..pn {
                let mean = (0..gn).map(|h| dev[h * pn + p]).sum::<f64>() / gn as f64;
                let coef = xi[p] * (dev[g * pn + p] - mean);
                for (t, r) in row.iter_mut().enumerate().take(tn) {
                    *r += coef * d.season_basis[t * pn + p];
                }
            }
        }
    }
    pred
}

/// A KPI drawn from the likelihood at constrained `x`, in KPI units, (G, T). Cells
/// whose KPI is unobserved in the design stay unobserved (0). `None` when a count
/// likelihood's expected count is not positive somewhere (outside its support: the
/// caller draws the parameters again, which samples the prior truncated to the
/// support, exactly the prior the fit's density implies).
pub fn simulate_kpi<R: Rng + ?Sized>(
    model: &MeridianModel,
    x: &[f64],
    rng: &mut R,
) -> Option<Vec<f64>> {
    let d = &*model.data;
    let lay = &*model.layout;
    let (gn, tn) = (d.n_geos, d.n_times);
    let pred = linear_predictor(model, x);
    let mut kpi = vec![0.0; gn * tn];
    match model.config.likelihood {
        Likelihood::Normal => {
            let unique = lay.sigma.len() > 1;
            for g in 0..gn {
                let sigma = x[lay.sigma.start + if unique { g } else { 0 }];
                for t in 0..tn {
                    let i = g * tn + t;
                    let eps: f64 = StandardNormal.sample(rng);
                    if d.kpi_known[i] {
                        let ys = pred[i] + sigma * eps;
                        kpi[i] = d.population[g] * (d.kpi_pop_mean + d.kpi_pop_std * ys);
                    }
                }
            }
        }
        lik @ (Likelihood::Poisson | Likelihood::NegativeBinomial) => {
            let unique = lay.dispersion.len() > 1;
            let shift = d.kpi_pop_mean / d.kpi_pop_std;
            for g in 0..gn {
                let phi = if lik == Likelihood::NegativeBinomial {
                    1.0 / x[lay.dispersion.start + if unique { g } else { 0 }]
                } else {
                    f64::INFINITY
                };
                for t in 0..tn {
                    let i = g * tn + t;
                    if !d.kpi_known[i] {
                        continue;
                    }
                    let lam = d.outcome_scale[g] * (pred[i] + shift);
                    if !(lam > 0.0 && lam.is_finite()) {
                        return None;
                    }
                    let mean = if phi.is_finite() {
                        let gm = Gamma::new(phi, 1.0 / phi).ok()?;
                        lam * gm.sample(rng)
                    } else {
                        lam
                    };
                    kpi[i] = if mean > 0.0 {
                        Poisson::new(mean).ok()?.sample(rng)
                    } else {
                        0.0
                    };
                }
            }
        }
    }
    Some(kpi)
}

/// `base` with its KPI replaced by `kpi` (KPI units, (G, T)) and the KPI scaling held
/// at `base`'s: the prepared data a fit on the simulated KPI conditions on (D331).
pub fn with_kpi(base: &Prepared, kpi: &[f64], likelihood: Likelihood) -> Prepared {
    let mut p = base.clone();
    let tn = p.n_times;
    for (i, &k) in kpi.iter().enumerate() {
        if p.kpi_known[i] {
            p.kpi_scaled[i] = (k / p.population[i / tn] - p.kpi_pop_mean) / p.kpi_pop_std;
        }
    }
    if likelihood != Likelihood::Normal {
        p.kpi_count = kpi
            .iter()
            .zip(&p.kpi_known)
            .map(|(&k, &known)| if known { k } else { 0.0 })
            .collect();
        p.lgamma_count1 = p
            .kpi_count
            .iter()
            .map(|&v| caliper_core::special::lgamma(v + 1.0))
            .collect();
    }
    p.total_outcome = (0..kpi.len())
        .filter(|&i| p.kpi_known[i])
        .map(|i| kpi[i] * p.revenue_per_kpi[i])
        .sum();
    p
}

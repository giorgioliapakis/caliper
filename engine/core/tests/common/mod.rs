//! An independent, deliberately naive implementation of the same log density,
//! generic over number type so num-dual can differentiate it.
//!
//! It shares only the prepared data and the layout's ranges and priors with
//! the fast implementation. Adstock uses Meridian's direct normalised window
//! (not the recursion), the ROI map is written as Meridian's
//! `calculate_beta_x`, and the priors and transforms are re-derived here.

#![allow(dead_code, clippy::needless_range_loop)]

use caliper_core::config::{
    Centring, GeoSeasonality, Knots, Likelihood, MediaEffectsDist, ModelConfig,
};
use caliper_core::prior::{Prior, Support};
use caliper_core::synth::{SynthSpec, synthetic_count_input, synthetic_input};
use caliper_core::{MeridianModel, MmmInput};
use num_dual::DualNum;

const LN_2PI: f64 = 1.837_877_066_409_345_5;

fn std_normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

fn constrain<D: DualNum<Primitive = f64> + Copy>(s: Support, u: D) -> (D, D) {
    match s {
        Support::Real => (u, D::zero()),
        Support::Positive => (u.exp(), u),
        Support::Interval(lo, hi) => {
            let sig = (D::one() + (-u).exp()).recip();
            let x = sig * (hi - lo) + lo;
            // log(hi-lo) + log(sig) + log(1-sig)
            let lj = sig.ln() + (D::one() - sig).ln() + (hi - lo).ln();
            (x, lj)
        }
    }
}

fn lpdf<D: DualNum<Primitive = f64> + Copy>(p: Prior, x: D) -> D {
    match p {
        Prior::Normal { loc, scale } => {
            let z = (x - loc) / scale;
            z * z * (-0.5) - scale.ln() - 0.5 * LN_2PI
        }
        Prior::HalfNormal { scale } => {
            let z = x / scale;
            z * z * (-0.5) - scale.ln() - 0.5 * LN_2PI + 2f64.ln()
        }
        Prior::LogNormal { mu, sigma } => {
            let z = (x.ln() - mu) / sigma;
            -x.ln() - sigma.ln() - 0.5 * LN_2PI - z * z * 0.5
        }
        Prior::LogNormalWithObservation {
            mu,
            sigma,
            obs,
            obs_se,
        } => {
            let z = (x.ln() - mu) / sigma;
            let w = (x - obs) / obs_se;
            -x.ln()
                - sigma.ln()
                - 0.5 * LN_2PI
                - z * z * 0.5
                - w * w * 0.5
                - obs_se.ln()
                - 0.5 * LN_2PI
        }
        Prior::LogNormalLowTail { mu, sigma, k } => {
            // Written out independently of the core: the Gaussian piece above the switch,
            // the exponential-in-log-x piece below, one constant for the whole.
            let z = (x.ln() - mu) / sigma;
            let c =
                (2.0 * std::f64::consts::PI).sqrt() * std_normal_cdf(k) + (-0.5 * k * k).exp() / k;
            let lg = if z.re() >= -k {
                z * z * (-0.5)
            } else {
                z * k + 0.5 * k * k
            };
            lg - x.ln() - sigma.ln() - c.ln()
        }
        Prior::Uniform { low, high } => D::from(-(high - low).ln()),
        Prior::TruncatedNormal {
            loc,
            scale,
            low,
            high,
        } => {
            let z = (x - loc) / scale;
            let mass = std_normal_cdf((high - loc) / scale) - std_normal_cdf((low - loc) / scale);
            z * z * (-0.5) - scale.ln() - 0.5 * LN_2PI - mass.ln()
        }
    }
}

/// Full log density (priors + log-Jacobian + likelihood) at unconstrained `u`.
pub fn reference_logp<D: DualNum<Primitive = f64> + Copy>(model: &MeridianModel, u: &[D]) -> D {
    reference_logp_means(model, u, None)
}

/// [`reference_logp`], also writing each observed cell's expected count (count
/// likelihoods only; (G, T), NaN where unobserved) into `means`.
pub fn reference_logp_means<D: DualNum<Primitive = f64> + Copy>(
    model: &MeridianModel,
    u: &[D],
    mut means: Option<&mut Vec<f64>>,
) -> D {
    let d = &*model.data;
    let lay = &*model.layout;
    let (gn, tn, mn, cn) = (d.n_geos, d.n_times, d.n_channels, d.n_controls);
    // Linear reparametrisations (D205), written as dense matrices here.
    let mut u = u.to_vec();
    if model.config.geo_contrasts {
        // Helmert basis: column 0 = 1/sqrt(G); column j: 1 in rows < j, -j in row j,
        // over sqrt(j (j + 1)).
        let h = |i: usize, j: usize| -> f64 {
            if j == 0 {
                1.0 / (gn as f64).sqrt()
            } else if i < j {
                1.0 / ((j * (j + 1)) as f64).sqrt()
            } else if i == j {
                -(j as f64) / ((j * (j + 1)) as f64).sqrt()
            } else {
                0.0
            }
        };
        for (block, width) in [
            (&lay.beta_gm_dev, mn),
            (&lay.gamma_gc_dev, cn),
            (&lay.season_dev, d.n_season),
        ] {
            for col in 0..width {
                let z: Vec<D> = (0..gn).map(|g| u[block.start + g * width + col]).collect();
                for g in 0..gn {
                    let mut v = D::zero();
                    for (j, &zj) in z.iter().enumerate() {
                        v += zj * h(g, j);
                    }
                    u[block.start + g * width + col] = v;
                }
            }
        }
    }
    if model.config.knot_contrasts {
        let k = lay.knot_values.len();
        let hk = |i: usize, j: usize| -> f64 {
            if j == 0 {
                1.0 / (k as f64).sqrt()
            } else if i < j {
                1.0 / ((j * (j + 1)) as f64).sqrt()
            } else if i == j {
                -(j as f64) / ((j * (j + 1)) as f64).sqrt()
            } else {
                0.0
            }
        };
        let z: Vec<D> = lay.knot_values.clone().map(|i| u[i]).collect();
        for i in 0..k {
            let mut v = D::zero();
            for (j, &zj) in z.iter().enumerate() {
                v += zj * hk(i, j);
            }
            u[lay.knot_values.start + i] = v;
        }
    }
    if model.config.knot_relative_intercepts {
        let k = lay.knot_values.len();
        let mut mean = D::zero();
        for i in lay.knot_values.clone() {
            mean += u[i] / k as f64;
        }
        for i in lay.tau_g_excl_baseline.clone() {
            u[i] -= mean;
        }
    }
    let u = &u[..];
    let mut lp = D::zero();
    let mut x = Vec::with_capacity(u.len());
    let c = &model.config.centred_geo_media;
    let centred =
        |i: usize| lay.beta_gm_dev.contains(&i) && c.channel((i - lay.beta_gm_dev.start) % mn);
    let shift = model.config.media_level_shift;
    for (i, &ui) in u.iter().enumerate() {
        let (xi, lj) = constrain(lay.supports[i], ui);
        let per_geo = model.config.media_level_shift_per_geo;
        if shift
            && (lay.knot_values.contains(&i) || (per_geo && lay.tau_g_excl_baseline.contains(&i)))
        {
            // the knots' prior is at the model's knots, after the media-level shift
            lp += lj;
        } else if !centred(i) {
            lp += lj + lpdf(lay.priors[i], xi);
        }
        x.push(xi);
    }
    {
        // A centred block is c = eta * dev with prior Normal(0, eta), written directly.
        for (k, i) in lay
            .beta_gm_dev
            .clone()
            .enumerate()
            .filter(|&(_, i)| centred(i))
        {
            let eta = x[lay.eta_m.start + k % mn];
            let z = x[i] / eta;
            lp += -(z * z) * 0.5 - eta.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
            x[i] = z;
        }
    }
    let get = |r: &std::ops::Range<usize>, i: usize| x[r.start + i];

    // mu_t from dense knot weights.
    let wk = d.knots.dense_weights();
    let mu: Vec<D> = (0..tn)
        .map(|t| {
            let mut s = D::zero();
            for k in 0..d.knots.n_knots {
                s += get(&lay.knot_values, k) * wk[k * tn + t];
            }
            s
        })
        .collect();
    let tau: Vec<D> = (0..gn)
        .map(|g| {
            if g == d.baseline_geo {
                D::zero()
            } else {
                let i = if g < d.baseline_geo { g } else { g - 1 };
                get(&lay.tau_g_excl_baseline, i)
            }
        })
        .collect();

    // Hill(adstock(media)) by the direct window, as Meridian's adstock_process.
    let w = d.window;
    let mut hill = vec![D::zero(); gn * mn * tn];
    for m in 0..mn {
        let alpha = get(&lay.alpha_m, m);
        let ec = get(&lay.ec_m, m);
        let s = model.slope[m];
        let mut weights = Vec::with_capacity(w);
        let mut z = D::zero();
        for i in 0..w {
            let wi = alpha.powi(i as i32);
            z += wi;
            weights.push(wi);
        }
        for g in 0..gn {
            let off = (g * mn + m) * tn;
            for t in 0..tn {
                let mut a = D::zero();
                for (i, wi) in weights.iter().enumerate() {
                    if t >= i {
                        a += *wi * d.media_scaled[off + t - i];
                    }
                }
                let a = a / z;
                hill[off + t] = if s == 1.0 {
                    a / (a + ec)
                } else if a > 0.0 {
                    a.powf(s) / (a.powf(s) + ec.powf(s))
                } else {
                    // Zero media over the window: H = 0 and flat.
                    D::zero()
                };
            }
        }
    }

    // calculate_beta_x.
    let mut beta_gm = vec![D::zero(); gn * mn];
    for m in 0..mn {
        let eta = get(&lay.eta_m, m);
        let roi = get(&lay.roi_m, m);
        let inc = roi * d.roi_denominator[m];
        // Meridian's ROI calibration: the numerator is |H(media) - H(media with the
        // calibration period zeroed)|, written here from the period mask directly.
        let cf: Option<Vec<D>> = model.config.roi_calibration_period.as_ref().map(|period| {
            let alpha = get(&lay.alpha_m, m);
            let ec = get(&lay.ec_m, m);
            let s = model.slope[m];
            let mut z = D::zero();
            for i in 0..w {
                z += alpha.powi(i as i32);
            }
            let mut out = vec![D::zero(); gn * tn];
            for g in 0..gn {
                let off = (g * mn + m) * tn;
                for t in 0..tn {
                    let mut a = D::zero();
                    for i in 0..w.min(t + 1) {
                        if !period[(t - i) * mn + m] {
                            a += alpha.powi(i as i32) * d.media_scaled[off + t - i];
                        }
                    }
                    let a = a / z;
                    out[g * tn + t] = if s == 1.0 {
                        a / (a + ec)
                    } else if a > 0.0 {
                        a.powf(s) / (a.powf(s) + ec.powf(s))
                    } else {
                        D::zero()
                    };
                }
            }
            out
        });
        let io: Vec<D> = (0..gn)
            .map(|g| {
                let mut s = D::zero();
                for t in 0..tn {
                    let h = hill[(g * mn + m) * tn + t];
                    let v = match &cf {
                        None => h,
                        Some(c) => {
                            let diff = h - c[g * tn + t];
                            if diff.re() < 0.0 { -diff } else { diff }
                        }
                    };
                    s += v * (d.revenue_per_kpi[g * tn + t] * d.population[g] * d.kpi_pop_std);
                }
                s
            })
            .collect();
        match model.config.media_effects_dist {
            MediaEffectsDist::LogNormal => {
                // ln sum_g io_g exp(dev_g eta), shifted by its largest exponent so
                // far-out points (eta dev in the hundreds) don't overflow.
                let top = (0..gn)
                    .map(|g| (get(&lay.beta_gm_dev, g * mn + m) * eta).re())
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut den = D::zero();
                for g in 0..gn {
                    den += io[g] * (get(&lay.beta_gm_dev, g * mn + m) * eta - top).exp();
                }
                let bm = inc.ln() - den.ln() - top;
                for g in 0..gn {
                    beta_gm[g * mn + m] = (bm + eta * get(&lay.beta_gm_dev, g * mn + m)).exp();
                }
            }
            MediaEffectsDist::Normal => {
                let mut num = D::zero();
                let mut den = D::zero();
                for g in 0..gn {
                    num += io[g] * get(&lay.beta_gm_dev, g * mn + m) * eta;
                    den += io[g];
                }
                let bm = (inc - num) / den;
                for g in 0..gn {
                    beta_gm[g * mn + m] = bm + eta * get(&lay.beta_gm_dev, g * mn + m);
                }
            }
        }
    }

    // The media-level shift (D623): the model's knots are the sampler's minus the mean
    // media contribution over every cell.
    let per_geo = model.config.media_level_shift_per_geo;
    let geo_mean: Vec<D> = (0..gn)
        .map(|g| {
            let mut c = D::zero();
            for m in 0..mn {
                for t in 0..tn {
                    c += beta_gm[g * mn + m] * hill[(g * mn + m) * tn + t];
                }
            }
            c / tn as f64
        })
        .collect();
    let tau: Vec<D> = if shift && per_geo {
        let cb = geo_mean[d.baseline_geo];
        (0..gn)
            .map(|g| {
                if g == d.baseline_geo {
                    D::zero()
                } else {
                    let i = if g < d.baseline_geo { g } else { g - 1 };
                    let t = tau[g] - (geo_mean[g] - cb);
                    lp += lpdf(lay.priors[lay.tau_g_excl_baseline.start + i], t);
                    t
                }
            })
            .collect()
    } else {
        tau
    };
    let mu: Vec<D> = if shift {
        let c = if per_geo {
            geo_mean[d.baseline_geo]
        } else {
            let mut c = D::zero();
            for &v in &geo_mean {
                c += v;
            }
            c / gn as f64
        };
        for k in 0..d.knots.n_knots {
            lp += lpdf(
                lay.priors[lay.knot_values.start + k],
                get(&lay.knot_values, k) - c,
            );
        }
        (0..tn)
            .map(|t| {
                let mut s = D::zero();
                for k in 0..d.knots.n_knots {
                    s += (get(&lay.knot_values, k) - c) * wk[k * tn + t];
                }
                s
            })
            .collect()
    } else {
        mu
    };

    // Region-specific seasonality (D626), from the config's own basis: each column
    // centred over periods, each term's deviations centred over geos.
    let mut season = vec![D::zero(); gn * tn];
    if let Some(gs) = &model.config.geo_seasonality {
        let pn = gs.n_terms;
        assert_eq!(lay.season_xi.len(), pn);
        for p in 0..pn {
            let col: Vec<f64> = (0..tn).map(|t| gs.basis[t * pn + p]).collect();
            let cmean = col.iter().sum::<f64>() / tn as f64;
            let mut dmean = D::zero();
            for g in 0..gn {
                dmean += get(&lay.season_dev, g * pn + p) / gn as f64;
            }
            let xi = get(&lay.season_xi, p);
            for g in 0..gn {
                let coef = xi * (get(&lay.season_dev, g * pn + p) - dmean);
                for t in 0..tn {
                    season[g * tn + t] += coef * (col[t] - cmean);
                }
            }
        }
    }

    let mut ll = D::zero();
    if model.config.likelihood != Likelihood::Normal {
        // Counts, mean lambda = population * (kpi_mean + kpi_std * pred). The
        // negative binomial's ln Γ(y + phi) - ln Γ(phi) is written as the finite
        // product sum_{k<y} ln(phi + k) (y is a whole number), and ln y! is summed.
        let nb = model.config.likelihood == Likelihood::NegativeBinomial;
        for g in 0..gn {
            let phi = if nb {
                let k = if lay.dispersion.len() > 1 {
                    get(&lay.dispersion, g)
                } else {
                    get(&lay.dispersion, 0)
                };
                k.recip()
            } else {
                D::zero()
            };
            for t in 0..tn {
                if !d.observed[g * tn + t] {
                    continue;
                }
                let mut pred = tau[g] + mu[t];
                for m in 0..mn {
                    pred += beta_gm[g * mn + m] * hill[(g * mn + m) * tn + t];
                }
                for c in 0..cn {
                    let gam = get(&lay.gamma_c, c)
                        + get(&lay.xi_c, c) * get(&lay.gamma_gc_dev, g * cn + c);
                    pred += gam * d.controls_scaled[(g * cn + c) * tn + t];
                }
                pred += season[g * tn + t];
                let lam = (pred * d.kpi_pop_std + d.kpi_pop_mean) * d.population[g];
                if let Some(m) = means.as_deref_mut() {
                    m.resize(gn * tn, f64::NAN);
                    m[g * tn + t] = lam.re();
                }
                if lam.re() <= 0.0 {
                    return D::from(f64::NEG_INFINITY);
                }
                let y = d.kpi_count[g * tn + t];
                let mut lfact = 0.0;
                for k in 1..=(y as u64) {
                    lfact += (k as f64).ln();
                }
                if nb {
                    let mut lg = D::zero();
                    for k in 0..(y as u64) {
                        lg += (phi + k as f64).ln();
                    }
                    ll +=
                        lg - lfact + phi * (phi / (phi + lam)).ln() + (lam / (phi + lam)).ln() * y;
                } else {
                    ll += lam.ln() * y - lam - lfact;
                }
            }
        }
        return lp + ll;
    }
    for g in 0..gn {
        let sigma = if lay.sigma.len() > 1 {
            get(&lay.sigma, g)
        } else {
            get(&lay.sigma, 0)
        };
        for t in 0..tn {
            if !d.observed[g * tn + t] {
                continue;
            }
            let mut pred = tau[g] + mu[t];
            for m in 0..mn {
                pred += beta_gm[g * mn + m] * hill[(g * mn + m) * tn + t];
            }
            for c in 0..cn {
                let gam =
                    get(&lay.gamma_c, c) + get(&lay.xi_c, c) * get(&lay.gamma_gc_dev, g * cn + c);
                pred += gam * d.controls_scaled[(g * cn + c) * tn + t];
            }
            pred += season[g * tn + t];
            let r = (pred - d.kpi_scaled[g * tn + t]) / sigma;
            ll += r * r * (-0.5) - sigma.ln() - 0.5 * LN_2PI;
        }
    }
    lp + ll
}

/// Yearly Fourier terms over `n_times` weeks (`harmonics` sine/cosine pairs), with
/// `xi` as the spreads' priors, as `geo_seasonality` takes them (D626).
pub fn fourier_seasonality(n_times: usize, harmonics: usize, xi: &[Prior]) -> GeoSeasonality {
    let p = 2 * harmonics;
    let mut basis = vec![0.0; n_times * p];
    for t in 0..n_times {
        let ph = 2.0 * std::f64::consts::PI * (t as f64 * 7.0 + 3.0) / 365.25;
        for k in 0..harmonics {
            basis[t * p + 2 * k] = ((k + 1) as f64 * ph).sin();
            basis[t * p + 2 * k + 1] = ((k + 1) as f64 * ph).cos();
        }
    }
    GeoSeasonality {
        basis,
        n_terms: p,
        xi: xi.to_vec(),
    }
}

/// A named test configuration.
pub struct Case {
    pub name: &'static str,
    pub input: MmmInput,
    pub config: ModelConfig,
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    out.push(Case {
        name: "default_small",
        input: synthetic_input(SynthSpec::new(3, 20, 2, 1, 11)),
        config: ModelConfig::default(),
    });
    let mut cfg = ModelConfig {
        media_effects_dist: MediaEffectsDist::Normal,
        unique_sigma_for_each_geo: true,
        knots: Some(Knots::Count(5)),
        max_lag: 3,
        ..Default::default()
    };
    cfg.priors.slope_m = vec![1.7, 0.8, 1.0];
    out.push(Case {
        name: "normal_effects_unique_sigma_knots_slopes",
        input: synthetic_input(SynthSpec::new(4, 30, 3, 2, 12)),
        config: cfg,
    });
    let mut inp = synthetic_input(SynthSpec::new(5, 26, 3, 0, 13));
    // Revenue per KPI and a holdout block.
    inp.revenue_per_kpi = Some((0..5 * 26).map(|i| 0.5 + (i % 7) as f64 * 0.1).collect());
    inp.holdout = Some((0..5 * 26).map(|i| i % 26 >= 22).collect());
    let mut cfg = ModelConfig {
        max_lag: 40, // longer than the series: window = n_times
        knots: Some(Knots::Locations(vec![0, 7, 13, 25])),
        baseline_geo: Some(2),
        ..Default::default()
    };
    cfg.priors.ec_m = vec![Prior::LogNormal {
        mu: 0.0,
        sigma: 0.5,
    }];
    cfg.priors.alpha_m = vec![
        Prior::Uniform {
            low: 0.0,
            high: 1.0,
        },
        Prior::Uniform {
            low: 0.0,
            high: 0.5,
        },
        Prior::Uniform {
            low: 0.0,
            high: 1.0,
        },
    ];
    cfg.priors.roi_m = vec![
        Prior::LogNormal {
            mu: 0.5,
            sigma: 0.2,
        },
        Prior::LogNormal {
            mu: 0.2,
            sigma: 0.9,
        },
        // A product-mode calibrated channel (D258): the prior times a test's
        // Gaussian likelihood on its ROI.
        Prior::LogNormalWithObservation {
            mu: -0.3,
            sigma: 0.4,
            obs: 1.1,
            obs_se: 0.35,
        },
    ];
    out.push(Case {
        name: "rpk_holdout_long_lag_custom_priors",
        input: inp,
        config: cfg,
    });
    // ROI calibration periods (Meridian's roi_calibration_period): channel 0 over
    // periods 6..12, channel 1 over two windows, channel 2 everywhere (all true).
    let (t_n, m_n) = (24, 3);
    let period: Vec<bool> = (0..t_n * m_n)
        .map(|i| {
            let (t, m) = (i / m_n, i % m_n);
            match m {
                0 => (6..12).contains(&t),
                1 => (2..5).contains(&t) || (15..20).contains(&t),
                _ => true,
            }
        })
        .collect();
    for (name, dist, slope) in [
        (
            "calibration_lognormal",
            MediaEffectsDist::LogNormal,
            vec![1.0],
        ),
        (
            "calibration_normal_slopes",
            MediaEffectsDist::Normal,
            vec![1.4, 1.0, 0.8],
        ),
    ] {
        let mut cfg = ModelConfig {
            media_effects_dist: dist,
            knots: Some(Knots::Count(6)),
            max_lag: 4,
            roi_calibration_period: Some(period.clone()),
            ..Default::default()
        };
        cfg.priors.slope_m = slope;
        out.push(Case {
            name,
            input: synthetic_input(SynthSpec::new(4, t_n, m_n, 1, 15)),
            config: cfg,
        });
    }
    // The media-level shift (D623), alone, with the reparametrisations the product
    // uses, and with ROI calibration periods (the predictor's H, not the prior's).
    out.push(Case {
        name: "media_level_shift",
        input: synthetic_input(SynthSpec::new(4, 26, 3, 1, 31)),
        config: ModelConfig {
            media_level_shift: true,
            knots: Some(Knots::Count(6)),
            ..Default::default()
        },
    });
    out.push(Case {
        name: "media_level_shift_contrasts_centred",
        input: synthetic_input(SynthSpec::new(5, 24, 2, 2, 32)),
        config: ModelConfig {
            media_level_shift: true,
            geo_contrasts: true,
            knot_contrasts: true,
            centred_geo_media: Centring::PerChannel(vec![true, false]),
            knots: Some(Knots::Count(5)),
            ..Default::default()
        },
    });
    out.push(Case {
        name: "media_level_shift_per_geo",
        input: synthetic_input(SynthSpec::new(5, 26, 3, 1, 34)),
        config: ModelConfig {
            media_level_shift: true,
            media_level_shift_per_geo: true,
            geo_contrasts: true,
            knot_contrasts: true,
            knots: Some(Knots::Count(6)),
            ..Default::default()
        },
    });
    // The product's configuration with its default ROI prior (D625): the log-normal
    // with an exponential lower tail; random points land on both sides of its switch.
    {
        let mut cfg = ModelConfig {
            media_level_shift: true,
            media_level_shift_per_geo: true,
            geo_contrasts: true,
            knot_contrasts: true,
            knots: Some(Knots::Count(6)),
            ..Default::default()
        };
        cfg.priors.roi_m = vec![Prior::LogNormalLowTail {
            mu: 0.2,
            sigma: 0.9,
            k: 0.45,
        }];
        out.push(Case {
            name: "product_low_tail_roi_prior",
            input: synthetic_input(SynthSpec::new(5, 26, 3, 1, 35)),
            config: cfg,
        });
    }
    out.push(Case {
        name: "media_level_shift_per_geo_centred_kri",
        input: synthetic_input(SynthSpec::new(4, 24, 2, 1, 35)),
        config: ModelConfig {
            media_level_shift: true,
            media_level_shift_per_geo: true,
            centred_geo_media: Centring::PerChannel(vec![false, true]),
            knot_relative_intercepts: true,
            knots: Some(Knots::Count(5)),
            ..Default::default()
        },
    });
    out.push(Case {
        name: "media_level_shift_calibration_nb",
        input: synthetic_count_input(SynthSpec::new(4, 24, 3, 1, 33), 2e5),
        config: ModelConfig {
            media_level_shift: true,
            geo_contrasts: true,
            knot_contrasts: true,
            likelihood: Likelihood::NegativeBinomial,
            roi_calibration_period: Some(period.clone()),
            knots: Some(Knots::Count(4)),
            max_lag: 3,
            ..Default::default()
        },
    });
    // Region-specific seasonality (D626): alone, with the product's configuration (and
    // two priors on its spreads), and with a count likelihood.
    out.push(Case {
        name: "geo_seasonality",
        input: synthetic_input(SynthSpec::new(4, 26, 2, 1, 44)),
        config: ModelConfig {
            knots: Some(Knots::Count(6)),
            geo_seasonality: Some(fourier_seasonality(
                26,
                2,
                &[Prior::HalfNormal { scale: 0.5 }],
            )),
            ..Default::default()
        },
    });
    out.push(Case {
        name: "geo_seasonality_product",
        input: synthetic_input(SynthSpec::new(5, 32, 3, 2, 42)),
        config: ModelConfig {
            media_level_shift: true,
            media_level_shift_per_geo: true,
            geo_contrasts: true,
            knot_contrasts: true,
            knots: Some(Knots::Count(6)),
            geo_seasonality: Some(fourier_seasonality(
                32,
                1,
                &[
                    Prior::HalfNormal { scale: 0.5 },
                    Prior::TruncatedNormal {
                        loc: 0.2,
                        scale: 0.5,
                        low: 0.0,
                        high: 3.0,
                    },
                ],
            )),
            ..Default::default()
        },
    });
    out.push(Case {
        name: "geo_seasonality_nb",
        input: synthetic_count_input(SynthSpec::new(4, 26, 2, 1, 43), 2e5),
        config: ModelConfig {
            geo_contrasts: true,
            likelihood: Likelihood::NegativeBinomial,
            knots: Some(Knots::Count(4)),
            max_lag: 3,
            geo_seasonality: Some(fourier_seasonality(
                26,
                2,
                &[Prior::HalfNormal { scale: 0.3 }],
            )),
            ..Default::default()
        },
    });
    // Linear reparametrisations (D205), alone and with centring.
    out.push(Case {
        name: "geo_contrasts_knot_relative",
        input: synthetic_input(SynthSpec::new(5, 26, 2, 2, 20)),
        config: ModelConfig {
            geo_contrasts: true,
            knot_contrasts: true,
            knot_relative_intercepts: true,
            knots: Some(Knots::Count(6)),
            ..Default::default()
        },
    });
    out.push(Case {
        name: "geo_contrasts_centred_nb",
        input: synthetic_count_input(SynthSpec::new(4, 24, 2, 1, 21), 2e5),
        config: ModelConfig {
            geo_contrasts: true,
            centred_geo_media: Centring::PerChannel(vec![false, true]),
            likelihood: Likelihood::NegativeBinomial,
            knots: Some(Knots::Count(4)),
            max_lag: 3,
            ..Default::default()
        },
    });
    // Centred geo media effects (D206).
    out.push(Case {
        name: "centred_geo_media",
        input: synthetic_input(SynthSpec::new(4, 30, 3, 1, 18)),
        config: ModelConfig {
            centred_geo_media: Centring::PerChannel(vec![true, false, true]),
            knots: Some(Knots::Count(5)),
            ..Default::default()
        },
    });
    out.push(Case {
        name: "centred_geo_media_normal_effects_poisson",
        input: synthetic_count_input(SynthSpec::new(3, 24, 2, 0, 19), 2e5),
        config: ModelConfig {
            centred_geo_media: Centring::All(true),
            media_effects_dist: MediaEffectsDist::Normal,
            likelihood: Likelihood::Poisson,
            knots: Some(Knots::Count(4)),
            max_lag: 2,
            ..Default::default()
        },
    });
    // Centring with a bounded eta_m prior: eta = lo + (hi - lo) logistic(u), so
    // d ln eta / du is not 1 (the centring correction once assumed it was).
    let mut cfg = ModelConfig {
        centred_geo_media: Centring::PerChannel(vec![true, false]),
        geo_contrasts: true,
        knots: Some(Knots::Count(4)),
        max_lag: 3,
        ..Default::default()
    };
    cfg.priors.eta_m = vec![
        Prior::TruncatedNormal {
            loc: 0.4,
            scale: 0.8,
            low: 0.05,
            high: 2.5,
        },
        Prior::Uniform {
            low: 0.0,
            high: 1.5,
        },
    ];
    out.push(Case {
        name: "centred_bounded_eta",
        input: synthetic_input(SynthSpec::new(4, 24, 2, 1, 23)),
        config: cfg,
    });
    // Count likelihoods (D204).
    out.push(Case {
        name: "poisson_counts",
        input: synthetic_count_input(SynthSpec::new(4, 26, 2, 1, 16), 2e5),
        config: ModelConfig {
            likelihood: Likelihood::Poisson,
            knots: Some(Knots::Count(6)),
            max_lag: 3,
            ..Default::default()
        },
    });
    let mut inp = synthetic_count_input(SynthSpec::new(3, 20, 2, 0, 17), 2e5);
    inp.holdout = Some((0..3 * 20).map(|i| i % 20 >= 17).collect());
    inp.kpi_observed = Some((0..3 * 20).map(|i| i != 5 && i != 33).collect());
    out.push(Case {
        name: "negative_binomial_per_geo_masked",
        input: inp,
        config: ModelConfig {
            likelihood: Likelihood::NegativeBinomial,
            unique_sigma_for_each_geo: true,
            media_effects_dist: MediaEffectsDist::Normal,
            knots: Some(Knots::Count(4)),
            max_lag: 2,
            ..Default::default()
        },
    });
    out.push(Case {
        name: "no_lag_one_knot",
        input: synthetic_input(SynthSpec::new(2, 15, 1, 3, 14)),
        config: ModelConfig {
            max_lag: 0,
            knots: Some(Knots::Count(1)),
            ..Default::default()
        },
    });
    out
}

/// splitmix-based uniform draws for test points.
pub struct TestRng(u64);
impl TestRng {
    pub fn new(seed: u64) -> Self {
        TestRng(seed)
    }
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        lo + (hi - lo) * ((z >> 11) as f64 / (1u64 << 53) as f64)
    }
    pub fn point(&mut self, dim: usize, width: f64) -> Vec<f64> {
        (0..dim).map(|_| self.uniform(-width, width)).collect()
    }

    /// A uniform point where the log density is finite: count likelihoods with
    /// the identity link (D204) have a bounded support (every mean positive),
    /// and the gradient is only defined inside it. Rejection sampling, so the
    /// accepted points are uniform on the support within the box.
    pub fn point_in_support(&mut self, model: &mut MeridianModel, width: f64) -> Vec<f64> {
        for _ in 0..100_000 {
            let u = self.point(model.dim(), width);
            if model.logp(&u).is_finite() {
                return u;
            }
        }
        panic!("no point with finite log density in 100000 draws");
    }
}

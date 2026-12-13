//! Pointwise log-likelihood (for PSIS-LOO and stacking, engine/loo).

use caliper_core::synth::{SynthSpec, synthetic_input};
use caliper_core::{MeridianModel, MmmInput, ModelConfig};

fn points(model: &MeridianModel, n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut s = seed;
    let mut u = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    (0..n)
        .map(|_| {
            let theta: Vec<f64> = (0..model.dim()).map(|_| 4.0 * u() - 2.0).collect();
            model.constrain(&theta)
        })
        .collect()
}

fn prior_sum(model: &MeridianModel, x: &[f64]) -> f64 {
    model
        .layout
        .priors
        .iter()
        .zip(x)
        .map(|(p, &v)| p.lpdf(v).0)
        .sum()
}

fn check_sum(input: &MmmInput, cfg: ModelConfig) {
    let mut model = MeridianModel::new(input, cfg).unwrap();
    let (g, t) = (input.n_geos, input.n_times);
    let mut ll = vec![0.0; g * t];
    for x in points(&model, 25, 3) {
        model.pointwise_log_lik(&x, &mut ll);
        let d = model.data.clone();
        let mut total = 0.0;
        for gi in 0..g {
            for ti in 0..t {
                let i = gi * t + ti;
                if d.observed[i] {
                    total += ll[i] + d.outcome_scale[gi].ln();
                }
            }
        }
        let want = model.logp_constrained(&x) - prior_sum(&model, &x);
        let rel = (total - want).abs() / (1.0 + want.abs());
        assert!(
            rel < 1e-12,
            "sum {total} vs likelihood {want} (rel {rel:e})"
        );
    }
}

#[test]
fn sums_to_the_likelihood_term_of_the_density() {
    let base = synthetic_input(SynthSpec::new(4, 40, 3, 2, 5));
    check_sum(&base, ModelConfig::default());
    let cfg = ModelConfig {
        unique_sigma_for_each_geo: true,
        media_effects_dist: caliper_core::MediaEffectsDist::Normal,
        ..Default::default()
    };
    check_sum(&base, cfg);
    // with a holdout and unobserved cells
    let mut masked = base.clone();
    let mut hold = vec![false; 4 * 40];
    let mut known = vec![true; 4 * 40];
    for g in 0..4 {
        for t in 34..40 {
            hold[g * 40 + t] = true;
        }
    }
    for t in 10..15 {
        known[40 + t] = false;
        masked.kpi[40 + t] = f64::NAN;
    }
    masked.holdout = Some(hold);
    masked.kpi_observed = Some(known);
    check_sum(&masked, ModelConfig::default());
}

#[test]
fn unobserved_cells_are_nan_and_held_out_cells_are_scored() {
    let mut input = synthetic_input(SynthSpec::new(3, 30, 2, 1, 9));
    let mut known = vec![true; 90];
    known[5] = false;
    known[31] = false;
    input.kpi[5] = f64::NAN;
    input.kpi[31] = 1e30; // never read
    input.kpi_observed = Some(known.clone());
    let mut hold = vec![false; 90];
    for g in 0..3 {
        hold[g * 30 + 29] = true;
    }
    let mut with_hold = input.clone();
    with_hold.holdout = Some(hold.clone());

    let cfg = ModelConfig::default();
    let mut a = MeridianModel::new(&input, cfg.clone()).unwrap();
    let mut b = MeridianModel::new(&with_hold, cfg).unwrap();
    let x = points(&a, 1, 1).remove(0);
    let (mut la, mut lb) = (vec![0.0; 90], vec![0.0; 90]);
    a.pointwise_log_lik(&x, &mut la);
    b.pointwise_log_lik(&x, &mut lb);
    for i in 0..90 {
        if known[i] {
            assert!(la[i].is_finite());
            // held-out cells stay in the scaling, so the scores are identical
            assert_eq!(la[i].to_bits(), lb[i].to_bits(), "cell {i}");
        } else {
            assert!(la[i].is_nan() && lb[i].is_nan());
        }
    }
    assert!(!b.data.observed[29] && b.data.kpi_known[29]);
}

#[test]
fn many_draws_match_one_at_a_time() {
    let input = synthetic_input(SynthSpec::new(3, 25, 2, 1, 4));
    let mut model = MeridianModel::new(&input, ModelConfig::default()).unwrap();
    let xs = points(&model, 37, 8);
    let flat: Vec<f64> = xs.iter().flatten().copied().collect();
    let all = model.pointwise_log_lik_draws(&flat, xs.len());
    let mut one = vec![0.0; 75];
    for (k, x) in xs.iter().enumerate() {
        model.pointwise_log_lik(x, &mut one);
        for i in 0..75 {
            assert_eq!(all[k * 75 + i].to_bits(), one[i].to_bits());
        }
    }
}

#[test]
fn density_unchanged_by_the_refactor() {
    // logp after a pointwise call (which runs the forward pass alone) is unchanged
    let input = synthetic_input(SynthSpec::new(3, 25, 2, 1, 4));
    let mut model = MeridianModel::new(&input, ModelConfig::default()).unwrap();
    let mut fresh = model.clone();
    let x = points(&model, 1, 2).remove(0);
    let u = model.unconstrain(&x);
    let mut out = vec![0.0; 75];
    model.pointwise_log_lik(&x, &mut out);
    let (mut g1, mut g2) = (vec![0.0; model.dim()], vec![0.0; model.dim()]);
    let a = model.logp_grad(&u, &mut g1);
    let b = fresh.logp_grad(&u, &mut g2);
    assert_eq!(a.to_bits(), b.to_bits());
    assert_eq!(g1, g2);
}

/// `logp_constrained` is the density of the reported values, so the sampling
/// coordinates (centring D206, contrasts and the knot shear D205) don't change
/// it: a centred config once kept the centring Jacobian, -G ln eta_m per channel.
#[test]
fn logp_constrained_does_not_depend_on_the_sampling_coordinates() {
    use caliper_core::Centring;
    let input = synthetic_input(SynthSpec::new(5, 30, 3, 2, 22));
    let base = ModelConfig::default();
    let variants = [
        ModelConfig {
            centred_geo_media: Centring::All(true),
            ..Default::default()
        },
        ModelConfig {
            centred_geo_media: Centring::PerChannel(vec![false, true, true]),
            geo_contrasts: true,
            knot_contrasts: true,
            knot_relative_intercepts: true,
            ..Default::default()
        },
        ModelConfig {
            media_level_shift: true,
            media_level_shift_per_geo: true,
            geo_contrasts: true,
            knot_contrasts: true,
            ..Default::default()
        },
    ];
    let mut reference = MeridianModel::new(&input, base).unwrap();
    for cfg in variants {
        let mut model = MeridianModel::new(&input, cfg.clone()).unwrap();
        for x in points(&reference, 25, 9) {
            let want = reference.logp_constrained(&x);
            let got = model.logp_constrained(&x);
            let rel = (got - want).abs() / (1.0 + want.abs());
            assert!(rel < 1e-13, "{got} vs {want} (rel {rel:e})");
        }
        check_sum(&input, cfg);
    }
}

#[test]
fn expected_kpi_is_the_normal_mean_in_every_cell() {
    // the pointwise log-likelihood is log N(kpi | expected_kpi, sigma * outcome_scale)
    // in every observed cell, and the expected KPI is defined in held-out cells too
    let mut input = synthetic_input(SynthSpec::new(3, 30, 2, 1, 7));
    let mut hold = vec![false; 3 * 30];
    for g in 0..3 {
        for t in 26..30 {
            hold[g * 30 + t] = true;
        }
    }
    input.holdout = Some(hold);
    let mut model = MeridianModel::new(&input, ModelConfig::default()).unwrap();
    let (g, t) = (input.n_geos, input.n_times);
    let mut ll = vec![0.0; g * t];
    let mut mu = vec![0.0; g * t];
    for x in points(&model, 10, 5) {
        model.pointwise_log_lik(&x, &mut ll);
        model.expected_kpi(&x, &mut mu, None);
        let sigma = x[model.layout.sigma.start];
        let d = model.data.clone();
        for gi in 0..g {
            let sd = sigma * d.outcome_scale[gi];
            for ti in 0..t {
                let i = gi * t + ti;
                assert!(mu[i].is_finite());
                let z = (input.kpi[i] - mu[i]) / sd;
                let want = -0.5 * z * z - sd.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
                assert!(
                    (ll[i] - want).abs() < 1e-8 * (1.0 + want.abs()),
                    "cell {i}: {} vs {want}",
                    ll[i]
                );
            }
        }
        let draws = model.expected_kpi_draws(&x, 1, None);
        assert_eq!(draws, mu);
        // carried forward from period 26: the held-out periods move by the change in the
        // baseline only, the same in every region on the model's scale; earlier periods
        // are untouched
        let mut carried = vec![0.0; g * t];
        model.expected_kpi(&x, &mut carried, Some(26));
        for gi in 0..g {
            let os = model.data.outcome_scale[gi];
            for ti in 0..t {
                let i = gi * t + ti;
                if ti < 26 {
                    assert_eq!(carried[i], mu[i]);
                } else {
                    let a = (carried[i] - mu[i]) / os;
                    let b = (carried[ti] - mu[ti]) / model.data.outcome_scale[0];
                    assert!((a - b).abs() < 1e-9 * (1.0 + a.abs()), "{a} vs {b}");
                }
            }
        }
        assert_eq!(model.expected_kpi_draws(&x, 1, Some(26)), carried);
    }
}

/// The media-level shift (D623) moves the knots and intercepts the sampler sees by a
/// function of the other parameters (a Jacobian of 1): constrained draws round-trip, and
/// the density at a point is the same as without it.
#[test]
fn media_level_shift_round_trips_and_keeps_the_density() {
    use caliper_core::Centring;
    let input = synthetic_input(SynthSpec::new(5, 30, 3, 2, 24));
    let plain = ModelConfig {
        centred_geo_media: Centring::PerChannel(vec![false, true, false]),
        geo_contrasts: true,
        knot_contrasts: true,
        ..Default::default()
    };
    let mut reference = MeridianModel::new(&input, plain.clone()).unwrap();
    for per_geo in [false, true] {
        let cfg = ModelConfig {
            media_level_shift: true,
            media_level_shift_per_geo: per_geo,
            ..plain.clone()
        };
        let mut model = MeridianModel::new(&input, cfg).unwrap();
        for x in points(&reference, 25, 11) {
            let u = model.unconstrain(&x);
            let back = model.constrain(&u);
            for (a, b) in x.iter().zip(&back) {
                assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs()), "{a} vs {b}");
            }
            let ur = reference.unconstrain(&x);
            let mut g = vec![0.0; model.dim()];
            let got = model.logp_grad(&u, &mut g);
            let want = reference.logp_grad(&ur, &mut g);
            let rel = (got - want).abs() / (1.0 + want.abs());
            assert!(
                rel < 1e-11,
                "per_geo {per_geo}: {got} vs {want} (rel {rel:e})"
            );
        }
    }
}

/// The shift moves constrained knots and intercepts, so it refuses bounded priors on
/// them, and the per-geo flag alone (D623).
#[test]
fn media_level_shift_refuses_bounded_level_priors() {
    use caliper_core::Prior;
    let input = synthetic_input(SynthSpec::new(3, 30, 2, 1, 5));
    let shift = ModelConfig {
        media_level_shift: true,
        media_level_shift_per_geo: true,
        ..Default::default()
    };
    assert!(MeridianModel::new(&input, shift.clone()).is_ok());
    let mut knots = shift.clone();
    knots.priors.knot_values = Prior::HalfNormal { scale: 1.0 };
    assert!(MeridianModel::new(&input, knots).is_err());
    let mut tau = shift.clone();
    tau.priors.tau_g_excl_baseline = Prior::HalfNormal { scale: 1.0 };
    assert!(MeridianModel::new(&input, tau.clone()).is_err());
    // Pooled, the intercepts aren't shifted: a bounded intercept prior is fine.
    tau.media_level_shift_per_geo = false;
    assert!(MeridianModel::new(&input, tau).is_ok());
    let alone = ModelConfig {
        media_level_shift_per_geo: true,
        ..Default::default()
    };
    assert!(MeridianModel::new(&input, alone).is_err());
}

/// Far out on eta (exp(eta * dev) overflows), the density is finite since D623's
/// max-subtracted ROI map; the reported quantities must use the same map, so ROI stays
/// what the draw says.
#[test]
fn generated_quantities_survive_huge_eta() {
    use caliper_core::{Prior, generated_quantities};
    let input = synthetic_input(SynthSpec::new(3, 30, 2, 1, 6));
    let mut cfg = ModelConfig::default();
    cfg.priors.eta_m = vec![Prior::Uniform {
        low: 800.0,
        high: 801.0,
    }];
    let mut model = MeridianModel::new(&input, cfg).unwrap();
    let mut x = model.constrain(&vec![0.0; model.dim()]);
    let lay = model.layout.clone();
    for i in lay.eta_m.clone() {
        x[i] = 800.5;
    }
    for i in lay.beta_gm_dev.clone() {
        x[i] = 1.0;
    }
    for i in lay.roi_m.clone() {
        x[i] = 1.0;
    }
    assert!(model.logp_constrained(&x).is_finite());
    let q = generated_quantities(&model, &x);
    for (m, &r) in q.roi.iter().enumerate() {
        assert!((r - 1.0).abs() < 1e-9, "channel {m}: roi {r}");
        assert!(
            q.mroi[m].is_finite() && q.mroi[m] > 0.0,
            "channel {m}: mroi {}",
            q.mroi[m]
        );
        assert!(
            q.beta_m[m].is_finite(),
            "channel {m}: beta_m {}",
            q.beta_m[m]
        );
    }
}

/// Yearly Fourier terms for `geo_seasonality` (D626).
fn yearly(n_times: usize, harmonics: usize) -> caliper_core::GeoSeasonality {
    let p = 2 * harmonics;
    let mut basis = vec![0.0; n_times * p];
    for t in 0..n_times {
        let ph = 2.0 * std::f64::consts::PI * (t as f64 * 7.0) / 365.25;
        for k in 0..harmonics {
            basis[t * p + 2 * k] = ((k + 1) as f64 * ph).sin();
            basis[t * p + 2 * k + 1] = ((k + 1) as f64 * ph).cos();
        }
    }
    caliper_core::GeoSeasonality {
        basis,
        n_terms: p,
        xi: vec![caliper_core::Prior::HalfNormal { scale: 0.5 }],
    }
}

/// Region-specific seasonality (D626) only redistributes the time effect between geos:
/// at any point its part of the expected KPI (on the model's scale) sums to zero over
/// the geos in every period and over the periods in every geo, so the knots keep the
/// shared seasonality and the intercepts the level. Its density sums to its likelihood,
/// and the sampling coordinates (its own contrasts) don't change it.
#[test]
fn geo_seasonality_has_no_level_and_no_shared_part() {
    let (g, t) = (5, 60);
    let input = synthetic_input(SynthSpec::new(g, t, 3, 1, 26));
    let plain = ModelConfig {
        media_level_shift: true,
        media_level_shift_per_geo: true,
        ..Default::default()
    };
    let with = ModelConfig {
        geo_seasonality: Some(yearly(t, 2)),
        ..plain.clone()
    };
    let mut model = MeridianModel::new(&input, with.clone()).unwrap();
    let mut without = MeridianModel::new(&input, plain).unwrap();
    let lay = model.layout.clone();
    assert_eq!(lay.season_xi.len(), 4);
    assert_eq!(lay.season_dev.len(), g * 4);
    assert_eq!(lay.dim, without.dim() + 4 + g * 4);
    let mut a = vec![0.0; g * t];
    let mut b = vec![0.0; g * t];
    for x in points(&model, 10, 13) {
        model.expected_kpi(&x, &mut a, None);
        without.expected_kpi(&x[..without.dim()], &mut b, None);
        let d = model.data.clone();
        let s: Vec<f64> = (0..g * t)
            .map(|i| (a[i] - b[i]) / d.outcome_scale[i / t])
            .collect();
        assert!(s.iter().any(|v| v.abs() > 1e-3), "the term is there");
        for ti in 0..t {
            let tot: f64 = (0..g).map(|gi| s[gi * t + ti]).sum();
            assert!(tot.abs() < 1e-10, "period {ti}: geos sum to {tot}");
        }
        for gi in 0..g {
            let tot: f64 = s[gi * t..(gi + 1) * t].iter().sum();
            assert!(tot.abs() < 1e-9, "geo {gi}: periods sum to {tot}");
        }
    }
    check_sum(&input, with.clone());
    let contrasts = ModelConfig {
        geo_contrasts: true,
        knot_contrasts: true,
        ..with.clone()
    };
    let mut reference = MeridianModel::new(&input, with).unwrap();
    let mut model = MeridianModel::new(&input, contrasts).unwrap();
    for x in points(&reference, 25, 17) {
        let want = reference.logp_constrained(&x);
        let got = model.logp_constrained(&x);
        let rel = (got - want).abs() / (1.0 + want.abs());
        assert!(rel < 1e-13, "{got} vs {want} (rel {rel:e})");
        let u = model.unconstrain(&x);
        let back = model.constrain(&u);
        for (p, q) in x.iter().zip(&back) {
            assert!((p - q).abs() <= 1e-10 * (1.0 + p.abs()), "{p} vs {q}");
        }
    }
}

/// A basis the model can't use is refused, not ignored (D626).
#[test]
fn geo_seasonality_refuses_a_bad_basis() {
    let input = synthetic_input(SynthSpec::new(3, 30, 2, 1, 5));
    let mut short = yearly(30, 1);
    short.basis.pop();
    let mut flat = yearly(30, 1);
    for t in 0..30 {
        flat.basis[t * 2 + 1] = 2.0;
    }
    let mut bad_prior = yearly(30, 1);
    bad_prior.xi = vec![caliper_core::Prior::Normal {
        loc: 0.0,
        scale: 1.0,
    }];
    let mut three = yearly(30, 1);
    three.xi = vec![caliper_core::Prior::HalfNormal { scale: 0.5 }; 3];
    for gs in [short, flat, bad_prior, three] {
        let cfg = ModelConfig {
            geo_seasonality: Some(gs),
            ..Default::default()
        };
        assert!(MeridianModel::new(&input, cfg).is_err());
    }
}

//! Oracle (a): the hand-written gradient against forward-mode dual numbers on
//! an independent naive implementation, and against finite differences.
//!
//! Tolerances (registered in oracles/tolerances.toml as core_dual and core_fd):
//! - value: |logp - ref| <= 1e-12 * (1 + |ref|)
//! - dual numbers: |g - g_dual| <= 1e-12 * (1 + |g_dual|) per component (full
//!   gradients) and for directional derivatives (scaled by the direction norm).
//! - finite differences (central, step 1e-6 along a unit direction):
//!   |fd - g.v| <= 1e-6 * (1 + |g.v|).

mod common;

use caliper_core::MeridianModel;
use common::{TestRng, cases, reference_logp};
use num_dual::Dual64;

const VALUE_RTOL: f64 = 1e-12;
const DUAL_RTOL: f64 = 1e-12;
const FD_RTOL: f64 = 1e-6;

fn directional_dual(model: &MeridianModel, u: &[f64], v: &[f64]) -> (f64, f64) {
    let ud: Vec<Dual64> = u.iter().zip(v).map(|(&a, &b)| Dual64::new(a, b)).collect();
    let r = reference_logp(model, &ud);
    (r.re, r.eps)
}

#[test]
fn value_and_full_gradient_match_dual_numbers() {
    let mut rng = TestRng::new(1);
    for case in cases() {
        let mut model = MeridianModel::new(&case.input, case.config.clone()).unwrap();
        let dim = model.dim();
        let mut worst = 0.0f64;
        for _ in 0..12 {
            let u = rng.point_in_support(&mut model, 2.0);
            let mut g = vec![0.0; dim];
            let lp = model.logp_grad(&u, &mut g);
            let mut e = vec![0.0; dim];
            for j in 0..dim {
                e[j] = 1.0;
                let (val, dj) = directional_dual(&model, &u, &e);
                e[j] = 0.0;
                if j == 0 {
                    assert!(
                        (lp - val).abs() <= VALUE_RTOL * (1.0 + val.abs()),
                        "{}: logp {lp} vs reference {val}",
                        case.name
                    );
                }
                let err = (g[j] - dj).abs() / (1.0 + dj.abs());
                worst = worst.max(err);
                assert!(
                    err <= DUAL_RTOL,
                    "{}: d/d{} = {} vs dual {} (rel {err:.2e})",
                    case.name,
                    model.layout.names[j],
                    g[j],
                    dj
                );
            }
        }
        eprintln!(
            "{}: dim {dim}, worst full-gradient error {worst:.2e}",
            case.name
        );
    }
}

#[test]
fn directional_derivatives_match_dual_numbers_at_thousands_of_points() {
    let mut rng = TestRng::new(2);
    let mut n = 0;
    for case in cases() {
        let mut model = MeridianModel::new(&case.input, case.config.clone()).unwrap();
        let dim = model.dim();
        let mut worst_v = 0.0f64;
        let mut worst_g = 0.0f64;
        for i in 0..1000 {
            // Mostly the typical set, sometimes far out on the unconstrained scale.
            let width = if i % 10 == 0 { 5.0 } else { 2.0 };
            let u = rng.point(dim, width);
            let v = rng.point(dim, 1.0);
            let mut g = vec![0.0; dim];
            let lp = model.logp_grad(&u, &mut g);
            let (val, dv) = directional_dual(&model, &u, &v);
            if !val.is_finite() {
                assert!(
                    !lp.is_finite(),
                    "{}: reference not finite but fast is",
                    case.name
                );
                continue;
            }
            let ev = (lp - val).abs() / (1.0 + val.abs());
            assert!(
                ev <= VALUE_RTOL,
                "{}: logp {lp} vs {val} ({ev:.2e})",
                case.name
            );
            let gv: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
            let vnorm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let gnorm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
            let eg = (gv - dv).abs() / (1.0 + gnorm * vnorm);
            assert!(
                eg <= DUAL_RTOL,
                "{}: g.v {gv} vs dual {dv} ({eg:.2e})",
                case.name
            );
            worst_v = worst_v.max(ev);
            worst_g = worst_g.max(eg);
            n += 1;
        }
        eprintln!(
            "{}: worst value error {worst_v:.2e}, worst directional error {worst_g:.2e}",
            case.name
        );
    }
    assert!(n >= 3900, "too few finite points ({n})");
}

#[test]
fn gradients_match_finite_differences() {
    let mut rng = TestRng::new(3);
    for case in cases() {
        let mut model = MeridianModel::new(&case.input, case.config.clone()).unwrap();
        let dim = model.dim();
        let mut worst = 0.0f64;
        for _ in 0..500 {
            let u = rng.point_in_support(&mut model, 2.0);
            let mut v = rng.point(dim, 1.0);
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            let mut g = vec![0.0; dim];
            model.logp_grad(&u, &mut g);
            let gv: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
            let h = 1e-6;
            let up: Vec<f64> = u.iter().zip(&v).map(|(a, b)| a + h * b).collect();
            let dn: Vec<f64> = u.iter().zip(&v).map(|(a, b)| a - h * b).collect();
            let fd = (model.logp(&up) - model.logp(&dn)) / (2.0 * h);
            let err = (fd - gv).abs() / (1.0 + gv.abs());
            worst = worst.max(err);
            assert!(
                err <= FD_RTOL,
                "{}: fd {fd} vs g.v {gv} ({err:.2e})",
                case.name
            );
        }
        eprintln!("{}: worst finite-difference error {worst:.2e}", case.name);
    }
}

/// Centring divides by eta_m and takes its log (D206), so a centred channel
/// whose eta_m prior allows negative values is refused.
#[test]
fn centring_refuses_an_eta_prior_with_negative_values() {
    use caliper_core::Centring;
    use caliper_core::prior::Prior;
    let input =
        caliper_core::synth::synthetic_input(caliper_core::synth::SynthSpec::new(3, 20, 2, 0, 24));
    let mut cfg = caliper_core::ModelConfig {
        centred_geo_media: Centring::PerChannel(vec![false, true]),
        ..Default::default()
    };
    cfg.priors.eta_m = vec![Prior::Uniform {
        low: -1.0,
        high: 1.0,
    }];
    let err = caliper_core::MeridianModel::new(&input, cfg.clone()).unwrap_err();
    assert!(err.to_string().contains("eta_m"), "{err}");
    cfg.centred_geo_media = Centring::All(false);
    assert!(caliper_core::MeridianModel::new(&input, cfg).is_ok());
}

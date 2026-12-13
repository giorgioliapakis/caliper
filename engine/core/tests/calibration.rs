//! ROI calibration periods (Meridian's `roi_calibration_period`).
//!
//! Gradients for calibrated models are checked against num-dual and finite
//! differences in `gradients.rs` (cases `calibration_*`); this file checks the
//! semantics: an all-true period is the uncalibrated model exactly, and the ROI
//! parameter is the ROI of the calibration period's media while reported ROI
//! stays over the whole window.

mod common;

use caliper_core::config::ModelConfig;
use caliper_core::synth::{SynthSpec, synthetic_input};
use caliper_core::{MeridianModel, generated_quantities};
use common::TestRng;

#[test]
fn all_true_period_is_the_uncalibrated_model_bit_for_bit() {
    let input = synthetic_input(SynthSpec::new(4, 30, 3, 1, 21));
    let plain = ModelConfig::default();
    let all = ModelConfig {
        roi_calibration_period: Some(vec![true; 30 * 3]),
        ..Default::default()
    };
    let mut a = MeridianModel::new(&input, plain).unwrap();
    let mut b = MeridianModel::new(&input, all).unwrap();
    assert_eq!(a.data.roi_denominator, b.data.roi_denominator);
    let mut rng = TestRng::new(7);
    for _ in 0..200 {
        let u = rng.point(a.dim(), 2.0);
        let (mut ga, mut gb) = (vec![0.0; a.dim()], vec![0.0; a.dim()]);
        let la = a.logp_grad(&u, &mut ga);
        let lb = b.logp_grad(&u, &mut gb);
        assert_eq!(la.to_bits(), lb.to_bits());
        assert_eq!(ga, gb);
    }
}

#[test]
fn roi_parameter_is_the_calibration_period_roi() {
    let (g, t, m) = (5, 40, 2);
    let input = synthetic_input(SynthSpec::new(g, t, m, 0, 22));
    // Channel 0 calibrated over periods 10..18, channel 1 over every period.
    let period: Vec<bool> = (0..t * m)
        .map(|i| i % m == 1 || (10..18).contains(&(i / m)))
        .collect();
    let cfg = ModelConfig {
        roi_calibration_period: Some(period),
        ..Default::default()
    };
    let model = MeridianModel::new(&input, cfg).unwrap();
    let d = &*model.data;
    let want_den: f64 = (0..g)
        .flat_map(|gi| (10..18).map(move |ti| (gi, ti)))
        .map(|(gi, ti)| input.spend[(gi * t + ti) * m])
        .sum();
    assert!((d.roi_denominator[0] - want_den).abs() <= 1e-9 * want_den);
    assert_eq!(d.roi_denominator[1], d.spend_total[1]);
    assert_eq!(d.calibrated, vec![true, false]);

    let mut rng = TestRng::new(9);
    for _ in 0..20 {
        let u = rng.point(model.dim(), 1.5);
        let x = model.constrain(&u);
        let q = generated_quantities(&model, &x);
        let roi = &x[model.layout.roi_m.clone()];
        // The incremental outcome of the calibration period's media, from beta_gm
        // and an independent counterfactual: media zeroed in periods 10..18 only.
        let alpha = x[model.layout.alpha_m.start];
        let ec = x[model.layout.ec_m.start];
        let w = d.window;
        let z: f64 = (0..w).map(|i| alpha.powi(i as i32)).sum();
        let mut inc = 0.0;
        for gi in 0..g {
            let off = gi * m * t; // channel 0
            for ti in 0..t {
                let (mut a, mut a_cf) = (0.0, 0.0);
                for i in 0..w.min(ti + 1) {
                    let v = alpha.powi(i as i32) * d.media_scaled[off + ti - i];
                    a += v;
                    if !(10..18).contains(&(ti - i)) {
                        a_cf += v;
                    }
                }
                let (a, a_cf) = (a / z, a_cf / z);
                inc +=
                    q.beta_gm[gi * m] * (a / (a + ec) - a_cf / (a_cf + ec)) * d.outcome_scale[gi];
            }
        }
        let rel = (inc / want_den - roi[0]).abs() / roi[0];
        assert!(
            rel < 1e-10,
            "calibration-period ROI {} vs roi_m {}",
            inc / want_den,
            roi[0]
        );
        // Uncalibrated channel: reported ROI is roi_m, as without calibration.
        assert!((q.roi[1] - roi[1]).abs() <= 1e-10 * roi[1]);
        // Reported ROI of the calibrated channel is over the whole window: not roi_m.
        assert!((q.roi[0] - roi[0]).abs() > 1e-6 * roi[0]);
    }
}

#[test]
fn a_period_without_spend_is_refused() {
    let input = synthetic_input(SynthSpec::new(3, 20, 2, 0, 23));
    let cfg = ModelConfig {
        roi_calibration_period: Some((0..40).map(|i| i % 2 == 1).collect()),
        ..Default::default()
    };
    let err = MeridianModel::new(&input, cfg).unwrap_err().to_string();
    assert!(
        err.contains("no spend in its ROI calibration period"),
        "{err}"
    );
    let cfg = ModelConfig {
        roi_calibration_period: Some(vec![true; 7]),
        ..Default::default()
    };
    assert!(MeridianModel::new(&input, cfg).is_err());
}

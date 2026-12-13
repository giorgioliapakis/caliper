//! Unobserved KPI cells (`kpi_observed = false`): out of the likelihood and the
//! KPI scaling, values ignored, media still flowing (D127).

use caliper_core::synth::{SynthSpec, synthetic_input};
use caliper_core::{MeridianModel, MmmInput, ModelConfig, Prepared, SamplerConfig, fit};

fn base() -> MmmInput {
    synthetic_input(SynthSpec::new(5, 60, 3, 1, 11))
}

/// A dropout: geo 1 weeks 20-31 and geo 3 weeks 50-59, plus one stray cell.
fn mask(input: &MmmInput) -> Vec<bool> {
    let t_n = input.n_times;
    let mut known = vec![true; input.n_geos * t_n];
    for t in 20..32 {
        known[t_n + t] = false;
    }
    for t in 50..60 {
        known[3 * t_n + t] = false;
    }
    known[7] = false;
    known
}

fn with_garbage(mut input: MmmInput, known: &[bool], fill: f64) -> MmmInput {
    for (k, &ok) in input.kpi.iter_mut().zip(known) {
        if !ok {
            *k = fill;
        }
    }
    input.kpi_observed = Some(known.to_vec());
    input
}

#[test]
fn all_observed_mask_is_identical_to_no_mask() {
    let a = base();
    let mut b = base();
    b.kpi_observed = Some(vec![true; a.n_geos * a.n_times]);
    let cfg = ModelConfig::default();
    let (pa, pb) = (
        Prepared::new(&a, &cfg).unwrap(),
        Prepared::new(&b, &cfg).unwrap(),
    );
    assert_eq!(pa.kpi_pop_mean.to_bits(), pb.kpi_pop_mean.to_bits());
    assert_eq!(pa.kpi_pop_std.to_bits(), pb.kpi_pop_std.to_bits());
    assert!(
        pa.kpi_scaled
            .iter()
            .zip(&pb.kpi_scaled)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
}

#[test]
fn scaling_uses_only_observed_cells() {
    let input = base();
    let known = mask(&input);
    let p = Prepared::new(
        &with_garbage(input.clone(), &known, 1e9),
        &ModelConfig::default(),
    )
    .unwrap();
    let t_n = input.n_times;
    let vals: Vec<f64> = (0..known.len())
        .filter(|&i| known[i])
        .map(|i| input.kpi[i] / input.population[i / t_n])
        .collect();
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let sd = (vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
    assert!((p.kpi_pop_mean - mean).abs() <= 1e-12 * mean.abs());
    assert!((p.kpi_pop_std - sd).abs() <= 1e-12 * sd);
    for (i, &k) in known.iter().enumerate() {
        assert_eq!(p.observed[i], k);
        if !k {
            assert_eq!(p.kpi_scaled[i], 0.0);
        }
    }
    assert_eq!(p.n_observed, known.iter().filter(|&&k| k).count());
}

#[test]
fn unobserved_values_never_reach_the_density_or_the_draws() {
    let input = base();
    let known = mask(&input);
    let a = with_garbage(input.clone(), &known, f64::NAN);
    let b = with_garbage(input.clone(), &known, -3.0e7);
    let cfg = ModelConfig::default();
    let mut ma = MeridianModel::new(&a, cfg.clone()).unwrap();
    let mut mb = MeridianModel::new(&b, cfg).unwrap();
    let dim = ma.dim();
    let (mut ga, mut gb) = (vec![0.0; dim], vec![0.0; dim]);
    for k in 0..20 {
        let theta: Vec<f64> = (0..dim)
            .map(|j| ((j * 31 + k * 7) % 17) as f64 / 10.0 - 0.8)
            .collect();
        let la = ma.logp_grad(&theta, &mut ga);
        let lb = mb.logp_grad(&theta, &mut gb);
        assert!(la.is_finite());
        assert_eq!(la.to_bits(), lb.to_bits());
        assert!(ga.iter().zip(&gb).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    let sc = SamplerConfig {
        chains: 2,
        warmup: 200,
        draws: 100,
        seed: 4,
        ..Default::default()
    };
    let (fa, fb) = (fit(&ma, &sc).unwrap(), fit(&mb, &sc).unwrap());
    assert!(
        fa.params
            .iter()
            .zip(&fb.params)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
}

#[test]
fn a_masked_cell_differs_from_a_zero_filled_one() {
    // The silent zero-fill the mask exists to prevent changes the model.
    let input = base();
    let known = mask(&input);
    let masked = Prepared::new(
        &with_garbage(input.clone(), &known, 0.0),
        &ModelConfig::default(),
    )
    .unwrap();
    let mut zero = input.clone();
    for (k, &ok) in zero.kpi.iter_mut().zip(&known) {
        if !ok {
            *k = 0.0;
        }
    }
    let zero = Prepared::new(&zero, &ModelConfig::default()).unwrap();
    assert!(masked.kpi_pop_mean > zero.kpi_pop_mean);
    assert!(zero.n_observed > masked.n_observed);
}

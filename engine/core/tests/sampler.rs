//! End-to-end sampling: convergence on synthetic data and per-seed determinism.

use caliper_core::synth::{SynthSpec, synthetic_input};
use caliper_core::{MeridianModel, ModelConfig, SamplerConfig, fit};

fn small_fit(seed: u64, threads: usize) -> caliper_core::FitResult {
    let input = synthetic_input(SynthSpec::new(4, 52, 2, 1, 5));
    let model = MeridianModel::new(&input, ModelConfig::default()).unwrap();
    let cfg = SamplerConfig {
        chains: 2,
        warmup: 300,
        draws: 200,
        seed,
        threads,
        ..Default::default()
    };
    fit(&model, &cfg).unwrap()
}

#[test]
fn same_seed_gives_bit_identical_draws_regardless_of_threads() {
    let a = small_fit(7, 2);
    let b = small_fit(7, 1);
    assert_eq!(a.params.len(), 2 * 200 * a.param_names.len());
    assert!(
        a.params
            .iter()
            .zip(&b.params)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    let c = small_fit(8, 2);
    assert!(a.params.iter().zip(&c.params).any(|(x, y)| x != y));
}

#[test]
fn roi_equals_roi_parameter_and_draws_are_finite() {
    let r = small_fit(3, 2);
    let dim = r.param_names.len();
    let roi_start = r.param_names.iter().position(|n| n == "roi_m.1").unwrap();
    for (i, q) in r.quantities.iter().enumerate() {
        for m in 0..2 {
            let p = r.params[i * dim + roi_start + m];
            assert!(
                (q.roi[m] - p).abs() <= 1e-9 * p,
                "analyzer ROI {} vs roi_m {}",
                q.roi[m],
                p
            );
            assert!(q.mroi[m].is_finite() && q.mroi[m] > 0.0 && q.mroi[m] < q.roi[m] * 1.0001);
        }
    }
    let div = r.stats.diverging.iter().filter(|&&d| d).count();
    assert!(div < 20, "{div} divergences");
}

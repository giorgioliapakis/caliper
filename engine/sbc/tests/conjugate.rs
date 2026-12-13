//! SBC checked on a model with a known posterior: exact draws pass, at the advertised
//! false-alarm rate, and every deliberately broken posterior is flagged with the right
//! shape.

use caliper_sbc::conjugate::{Conjugate, Posterior};
use caliper_sbc::report::{AnalyzeOptions, QuantityRanks, Verdict, analyze};
use caliper_sbc::uniformity::{EcdfBand, chi_square, default_bins, moments};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const L: usize = 99;

fn verdict(post: Posterior, reps: usize, seed: u64) -> (Verdict, bool) {
    let ranks = Conjugate::default().ranks(reps, L, post, seed);
    let rep = analyze(
        &[QuantityRanks {
            name: "theta".into(),
            ranks,
            mean_post_var: None,
            prior_var: None,
            n_inconclusive: 0,
        }],
        L + 1,
        &AnalyzeOptions {
            ecdf_sims: 4000,
            ..Default::default()
        },
    )
    .unwrap();
    (rep.quantities[0].verdict, rep.quantities[0].flagged)
}

#[test]
fn exact_posterior_passes() {
    for seed in [1, 2, 3] {
        let (v, flagged) = verdict(Posterior::Exact, 500, seed);
        assert!(!flagged, "seed {seed}: exact posterior flagged as {v:?}");
        assert_eq!(v, Verdict::Calibrated);
    }
}

#[test]
fn broken_posteriors_are_flagged_with_their_shape() {
    let cases = [
        (Posterior::Scaled { factor: 0.6 }, Verdict::TooNarrow),
        (Posterior::Scaled { factor: 1.8 }, Verdict::TooWide),
        (Posterior::Shifted { sds: 0.5 }, Verdict::BiasedHigh),
        (Posterior::Shifted { sds: -0.5 }, Verdict::BiasedLow),
        // a prior mean 1.5 prior-sds too high pulls every posterior up
        (Posterior::WrongPrior { delta: 1.5 }, Verdict::BiasedHigh),
    ];
    for (post, want) in cases {
        for seed in [11, 12] {
            let (v, flagged) = verdict(post, 500, seed);
            assert!(flagged, "{post:?} seed {seed}: not flagged");
            assert_eq!(v, want, "{post:?} seed {seed}");
        }
    }
}

/// The tests' false-alarm rates on exact ranks are what they claim (5%), within
/// binomial error over 400 independent SBC runs of 100 replicates each.
#[test]
fn false_alarm_rates_are_nominal() {
    let n = 100;
    let runs = 400;
    let band = EcdfBand::new(n, L + 1, 0.05, 4000, 7).unwrap();
    let (mut ecdf, mut chi, mut bias, mut disp) = (0, 0, 0, 0);
    for r in 0..runs {
        let ranks = Conjugate::default().ranks(n, L, Posterior::Exact, 1000 + r);
        if band.test(&ranks).unwrap().p_value < 0.05 {
            ecdf += 1;
        }
        if chi_square(&ranks, L + 1, default_bins(n, L + 1))
            .unwrap()
            .p_value
            < 0.05
        {
            chi += 1;
        }
        let m = moments(&ranks, L + 1).unwrap();
        bias += usize::from(m.bias_p < 0.05);
        disp += usize::from(m.dispersion_p < 0.05);
    }
    // 5% of 400 = 20; a 99.9% binomial range is about 6..38
    for (name, k) in [("ecdf", ecdf), ("chi", chi), ("bias", bias), ("disp", disp)] {
        assert!((5..=38).contains(&k), "{name}: {k} false alarms in {runs}");
    }
}

/// The band holds the whole ECDF of uniform ranks with probability 1 - alpha
/// (simultaneous coverage), checked on ranks drawn independently of its calibration.
#[test]
fn ecdf_band_is_simultaneous() {
    for (n, n_values) in [(50, 20), (200, 100), (1000, 1000)] {
        let band = EcdfBand::new(n, n_values, 0.05, 4000, 3).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let trials = 2000;
        let mut out = 0;
        for _ in 0..trials {
            let ranks: Vec<usize> = (0..n).map(|_| rng.random_range(0..n_values)).collect();
            if !band.test(&ranks).unwrap().outside.is_empty() {
                out += 1;
            }
        }
        let rate = out as f64 / trials as f64;
        // at most alpha by construction (discreteness makes it a little less)
        assert!(
            (0.02..=0.065).contains(&rate),
            "n {n}, values {n_values}: {rate}"
        );
        // the band is wider than any single pointwise 95% band would be
        assert!(band.gamma < 0.05);
    }
}

#[test]
fn ecdf_p_value_agrees_with_band() {
    let band = EcdfBand::new(300, 100, 0.05, 4000, 5).unwrap();
    for seed in 0..50 {
        let post = if seed % 2 == 0 {
            Posterior::Exact
        } else {
            Posterior::Scaled { factor: 0.8 }
        };
        let ranks = Conjugate::default().ranks(300, 99, post, seed);
        let r = band.test(&ranks).unwrap();
        // leaving the band is the same event as the statistic falling below gamma
        assert_eq!(
            !r.outside.is_empty(),
            r.min_tail < band.gamma,
            "seed {seed}"
        );
    }
}

fn analyse(ranks: Vec<usize>, n_inconclusive: usize) -> caliper_sbc::report::QuantityReport {
    analyze(
        &[QuantityRanks {
            name: "theta".into(),
            ranks,
            mean_post_var: None,
            prior_var: None,
            n_inconclusive,
        }],
        L + 1,
        &AnalyzeOptions {
            ecdf_sims: 4000,
            ..Default::default()
        },
    )
    .unwrap()
    .quantities
    .remove(0)
}

/// A sampler that is right but mixes slowly (bulk ESS about 10 from 4 x 1000 draws)
/// makes evenly thinned ranks look miscalibrated from autocorrelation alone. The rule
/// (ESS at least L, retained draws without lag-1 autocorrelation) calls those fits
/// inconclusive instead, and passes a sampler that mixes well enough.
#[test]
fn slow_mixing_is_inconclusive_not_a_failure() {
    let c = Conjugate::default();
    let slow = Posterior::Autocorrelated {
        rho: 0.995,
        chains: 4,
        draws: 1000,
    };
    let plain = analyse(c.ranks(600, L, slow, 41), 0);
    assert!(
        plain.flagged,
        "autocorrelated ranks should look miscalibrated without the rule"
    );
    let (kept, left) = c.ranks_checked(600, L, slow, 41, 1.0);
    assert!(
        left >= 590,
        "only {left} of 600 slow fits were called inconclusive"
    );
    let q = analyse(kept, left);
    assert_eq!(q.verdict, Verdict::Inconclusive);
    assert!(!q.flagged);

    let fine = Posterior::Autocorrelated {
        rho: 0.9,
        chains: 4,
        draws: 1000,
    };
    let (kept, left) = c.ranks_checked(1000, L, fine, 1, 1.0);
    assert!(
        left <= 20,
        "{left} of 1000 well-mixed fits called inconclusive"
    );
    let q = analyse(kept, left);
    assert_eq!(q.verdict, Verdict::Calibrated, "{}", q.summary);
}

#[test]
fn a_few_inconclusive_replicates_are_left_out_and_said() {
    let ranks = Conjugate::default().ranks(400, L, Posterior::Exact, 5);
    let q = analyse(ranks.clone(), 30);
    assert_eq!(q.verdict, Verdict::Calibrated);
    assert_eq!(q.n_inconclusive, 30);
    assert!(
        q.summary.contains("30 of 430 replicates were inconclusive"),
        "{}",
        q.summary
    );
    let q = analyse(ranks, 120);
    assert_eq!(q.verdict, Verdict::Inconclusive);
}

/// Kept draws that alternate (strong negative lag-1 autocorrelation) are not independent
/// either, whatever their ESS: the check uses the absolute autocorrelation.
#[test]
fn negatively_autocorrelated_kept_draws_are_inconclusive() {
    let (chains, draws) = (4, 400);
    let keep: Vec<usize> = (0..chains)
        .flat_map(|c| (0..100).map(move |d| c * draws + d * 4))
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    // every kept draw flips sign from the last kept one; the rest are independent noise
    let mut col: Vec<f64> = (0..chains * draws)
        .map(|_| rng.random::<f64>() - 0.5)
        .collect();
    for (k, &i) in keep.iter().enumerate() {
        col[i] = if k % 2 == 0 { 1.0 } else { -1.0 } + 0.01 * (rng.random::<f64>() - 0.5);
    }
    assert!(!caliper_sbc::mmm::conclusive(
        &col, chains, draws, &keep, 99.0
    ));
    // independent draws pass
    let col: Vec<f64> = (0..chains * draws).map(|_| rng.random::<f64>()).collect();
    assert!(caliper_sbc::mmm::conclusive(
        &col, chains, draws, &keep, 99.0
    ));
}

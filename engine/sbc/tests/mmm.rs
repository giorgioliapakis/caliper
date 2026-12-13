//! SBC on the MMM core: the simulator agrees with the density, the fixed scaling is
//! the core's own, a small SBC run passes, and a fit under the wrong prior is caught.

use caliper_core::config::{Knots, Likelihood};
use caliper_core::synth::{SynthSpec, synthetic_count_input, synthetic_input};
use caliper_core::{MeridianModel, MmmInput, ModelConfig, Prepared, Prior, SamplerConfig};
use caliper_sbc::mmm::{Design, SbcSettings, draw_truth, run};
use caliper_sbc::report::{AnalyzeOptions, QuantityRanks, Verdict, analyze};
use caliper_sbc::simulate::{linear_predictor, with_kpi};

const LN_2PI: f64 = 1.837_877_066_409_345_5;

fn tiny(seed: u64) -> MmmInput {
    synthetic_input(SynthSpec::new(3, 40, 1, 1, seed))
}

/// Priors under which the tiny design's data say something about the media.
fn informative() -> ModelConfig {
    let mut c = ModelConfig {
        max_lag: 3,
        knots: Some(Knots::Count(2)),
        ..Default::default()
    };
    c.priors.sigma = Prior::HalfNormal { scale: 0.3 };
    c.priors.knot_values = Prior::Normal {
        loc: 0.0,
        scale: 1.0,
    };
    c.priors.tau_g_excl_baseline = Prior::Normal {
        loc: 0.0,
        scale: 0.5,
    };
    c.priors.gamma_c = vec![Prior::Normal {
        loc: 0.0,
        scale: 0.5,
    }];
    c.priors.xi_c = vec![Prior::HalfNormal { scale: 0.3 }];
    c.priors.eta_m = vec![Prior::HalfNormal { scale: 0.3 }];
    c
}

fn settings(model: ModelConfig) -> SbcSettings {
    SbcSettings {
        model,
        sampler: SamplerConfig {
            chains: 2,
            warmup: 300,
            draws: 200,
            threads: 1,
            ..Default::default()
        },
        n_post: 39,
        ..Default::default()
    }
}

#[test]
fn simulated_kpi_matches_the_core_density() {
    for (lik, input) in [
        (
            Likelihood::Normal,
            synthetic_input(SynthSpec::new(4, 30, 2, 1, 3)),
        ),
        (
            Likelihood::Poisson,
            synthetic_count_input(SynthSpec::new(4, 30, 2, 1, 3), 2.0),
        ),
    ] {
        let mut cfg = informative();
        cfg.likelihood = lik;
        let s = settings(cfg.clone());
        let design = Design::new(&input, &s).unwrap();
        for idx in 0..5 {
            let (x, kpi, _) = draw_truth(&design, &s, 42, idx).unwrap();
            let data = with_kpi(&design.base, &kpi, lik);
            let mut m = MeridianModel::from_prepared(data, cfg.clone()).unwrap();
            let pred = linear_predictor(&m, &x);
            let mut cells = vec![0.0; 4 * 30];
            m.pointwise_log_lik(&x, &mut cells);
            let core: f64 = cells.iter().sum();
            let d = &*m.data;
            let mut mine = 0.0;
            for g in 0..4 {
                for t in 0..30 {
                    let i = g * 30 + t;
                    mine += match lik {
                        Likelihood::Normal => {
                            let sigma = x[m.layout.sigma.start];
                            let r = (d.kpi_scaled[i] - pred[i]) / sigma;
                            -0.5 * r * r - sigma.ln() - 0.5 * LN_2PI - d.outcome_scale[g].ln()
                        }
                        _ => {
                            let lam =
                                d.outcome_scale[g] * (pred[i] + d.kpi_pop_mean / d.kpi_pop_std);
                            let y = d.kpi_count[i];
                            y * lam.ln() - lam - caliper_core::special::lgamma(y + 1.0)
                        }
                    };
                }
            }
            let tol = 1e-9 * (1.0 + core.abs());
            assert!(
                (core - mine).abs() < tol,
                "{lik:?} rep {idx}: core {core} vs simulator {mine}"
            );
        }
    }
}

#[test]
fn fixed_scaling_is_the_cores_own_on_the_designs_kpi() {
    let input = synthetic_input(SynthSpec::new(4, 30, 2, 1, 9));
    let cfg = informative();
    let base = Prepared::new(&input, &cfg).unwrap();
    let again = with_kpi(&base, &input.kpi, Likelihood::Normal);
    for (a, b) in again.kpi_scaled.iter().zip(&base.kpi_scaled) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    assert!((again.total_outcome - base.total_outcome).abs() < 1e-9 * base.total_outcome.abs());
}

fn headline_report(
    reps: &[caliper_sbc::Replicate],
    names: &[String],
    n_values: usize,
) -> caliper_sbc::Report {
    let ok: Vec<_> = reps.iter().filter(|r| r.status == "ok").collect();
    let q: Vec<QuantityRanks> = names
        .iter()
        .enumerate()
        .filter(|(_, n)| caliper_sbc::report::is_headline(n))
        .map(|(j, n)| QuantityRanks {
            name: n.clone(),
            ranks: ok
                .iter()
                .filter(|r| r.conclusive[j])
                .map(|r| r.ranks[j])
                .collect(),
            mean_post_var: None,
            prior_var: None,
            n_inconclusive: ok.iter().filter(|r| !r.conclusive[j]).count(),
        })
        .collect();
    analyze(
        &q,
        n_values,
        &AnalyzeOptions {
            ecdf_sims: 2000,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn small_sbc_run_passes_and_a_wrong_prior_is_caught() {
    let input = tiny(4);
    let good = settings(informative());
    let design = Design::new(&input, &good).unwrap();
    let names = design.names();
    let reps = run(&design, &good, 7, 0, 60);
    let failed = reps.iter().filter(|r| r.status != "ok").count();
    assert!(failed <= 2, "{failed} failed fits");
    for r in reps.iter().filter(|r| r.status == "ok") {
        assert_eq!(r.conclusive.len(), names.len());
        assert!(r.draws >= good.sampler.draws);
        // a rank counts only with ESS at least the ranked draws
        for (j, &c) in r.conclusive.iter().enumerate() {
            assert!(!c || r.ess_bulk[j] >= good.n_post as f64);
        }
    }
    let rep = headline_report(&reps, &names, good.n_post + 1);
    assert!(
        rep.quantities
            .iter()
            .all(|q| q.verdict != Verdict::Inconclusive),
        "{:?}",
        rep.summary
    );
    assert!(
        rep.flagged.is_empty(),
        "flagged on the right model: {:?}",
        rep.summary
    );

    // fit under an ROI prior centred well above the one the data came from (same spread)
    let mut wrong = informative();
    wrong.priors.roi_m = vec![Prior::LogNormal {
        mu: 1.4,
        sigma: 0.9,
    }];
    let bad = SbcSettings {
        fit_model: Some(wrong),
        ..good.clone()
    };
    let design = Design::new(&input, &bad).unwrap();
    let reps = run(&design, &bad, 7, 0, 60);
    let rep = headline_report(&reps, &names, bad.n_post + 1);
    let roi = rep.quantities.iter().find(|q| q.name == "roi_m.1").unwrap();
    assert!(roi.flagged, "wrong ROI prior not caught: {}", roi.summary);
    assert_eq!(roi.verdict, Verdict::BiasedHigh, "{}", roi.summary);
}

//! Per-parameter summary with the columns of arviz-stats `summary(kind="all")`.

use serde::{Deserialize, Serialize};

use crate::draws::{DiagError, Draws, Mat, not_valid, per_param, split_chains};
use crate::ess::{DEFAULT_TAIL_PROBS, ess_core, ess_tail_sorted};
use crate::mcse::mcse_sd;
use crate::rhat::rhat_from_split;
use crate::stats::{hdi_nearest_sorted, mean, quantile_sorted, sorted, var, z_scale};

/// Kind of credible interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CiKind {
    /// Equal-tailed interval: the `(1-p)/2` and `(1+p)/2` quantiles.
    Eti,
    /// Highest density interval, arviz-stats' "nearest" method.
    Hdi,
}

/// Options for [`summary`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SummaryOptions {
    /// Probability mass of the credible interval. Default 0.9 (5% to 95%).
    pub ci_prob: f64,
    pub ci_kind: CiKind,
    /// Quantiles for tail ESS. Default (0.05, 0.95) as in Vehtari et al.
    /// (2021) and posterior.
    pub tail_probs: (f64, f64),
}

impl Default for SummaryOptions {
    fn default() -> Self {
        Self {
            ci_prob: 0.9,
            ci_kind: CiKind::Eti,
            tail_probs: DEFAULT_TAIL_PROBS,
        }
    }
}

/// arviz-stats' default `rcParams["stats.ci_prob"]`.
pub const ARVIZ_DEFAULT_CI_PROB: f64 = 0.89;

impl SummaryOptions {
    /// Exactly what `arviz_stats.summary(ci_prob=p, ci_kind=kind)` computes
    /// with default rcParams. arviz-stats 1.3 computes the summary's tail ESS
    /// at the quantiles `(1 - c, c)` where `c = rcParams["stats.ci_prob"]`
    /// (0.89), whatever `ci_prob` the summary was given: 0.11 and 0.89, not
    /// the 0.05 and 0.95 of Vehtari et al. (2021).
    pub fn arviz(ci_prob: f64, ci_kind: CiKind) -> Self {
        let c = ARVIZ_DEFAULT_CI_PROB;
        // sorted((c, 1 - c)) in arviz `_ess_tail`
        let other = 1.0 - c;
        let tail_probs = if other < c { (other, c) } else { (c, other) };
        Self {
            ci_prob,
            ci_kind,
            tail_probs,
        }
    }
}

/// One row of the summary table.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub mean: f64,
    /// Standard deviation (ddof = 1, as arviz-stats).
    pub sd: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
    pub r_hat: f64,
    pub mcse_mean: f64,
    pub mcse_sd: f64,
}

/// Summarise one parameter.
pub fn summary(d: Draws<'_>, opts: &SummaryOptions) -> Summary {
    let x = d.data();
    let s = sorted(x);
    let (ci_lower, ci_upper) = match opts.ci_kind {
        CiKind::Eti => {
            let edge = (1.0 - opts.ci_prob) / 2.0;
            (quantile_sorted(&s, edge), quantile_sorted(&s, 1.0 - edge))
        }
        CiKind::Hdi => hdi_nearest_sorted(&s, opts.ci_prob),
    };
    let sd = var(x, 1).sqrt();
    let nan = f64::NAN;
    // Same results as ess_bulk, ess_tail, rhat and mcse_mean, sharing the
    // sorted draws, the split chains and their rank normalisation.
    let (ess_bulk, ess_tail, r_hat, mcse_mean) = if not_valid(d, 1) {
        (nan, nan, nan, nan)
    } else {
        let split = split_chains(&Mat::from(d));
        let z = z_scale(&split);
        let r_hat = if d.n_chains() >= 2 {
            rhat_from_split(&split, &z)
        } else {
            nan
        };
        (
            ess_core(&z),
            ess_tail_sorted(d, &s, opts.tail_probs),
            r_hat,
            sd / ess_core(&split).sqrt(),
        )
    };
    Summary {
        mean: mean(x),
        sd,
        ci_lower,
        ci_upper,
        ess_bulk,
        ess_tail,
        r_hat,
        mcse_mean,
        mcse_sd: mcse_sd(d),
    }
}

/// Summarise every parameter of a row-major `(chain, draw, param)` array,
/// in parallel.
pub fn summary_many(
    data: &[f64],
    n_chains: usize,
    n_draws: usize,
    n_params: usize,
    opts: &SummaryOptions,
) -> Result<Vec<Summary>, DiagError> {
    for p in [opts.ci_prob, opts.tail_probs.0, opts.tail_probs.1] {
        if !(0.0..=1.0).contains(&p) {
            return Err(DiagError::Prob(p));
        }
    }
    per_param(data, n_chains, n_draws, n_params, |d| summary(d, opts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arviz_options_match_its_convention() {
        let o = SummaryOptions::arviz(0.9, CiKind::Eti);
        assert_eq!(o.ci_prob, 0.9);
        assert_eq!(o.tail_probs.1, 0.89);
        assert!((o.tail_probs.0 - 0.11).abs() < 1e-15);
    }

    #[test]
    fn summary_equals_individual_diagnostics() {
        let x: Vec<f64> = (0..4 * 50)
            .map(|i| (((i * 7919) % 211) as f64).sqrt() + (i % 50) as f64 * 0.01)
            .collect();
        for (c, n) in [(4, 50), (1, 200), (2, 3)] {
            let d = Draws::new(&x[..c * n], c, n).unwrap();
            let o = SummaryOptions::default();
            let s = summary(d, &o);
            let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
            assert!(same(s.ess_bulk, crate::ess_bulk(d)));
            assert!(same(s.ess_tail, crate::ess_tail(d, o.tail_probs)));
            assert!(same(s.r_hat, crate::rhat(d)));
            assert!(same(s.mcse_mean, crate::mcse_mean(d)));
        }
    }

    #[test]
    fn summary_many_is_per_param_summary() {
        // (chain=2, draw=6, param=2), param 1 = 10 * param 0
        let mut data = vec![0.0; 24];
        for i in 0..12 {
            let v = ((i * 37) % 11) as f64;
            data[2 * i] = v;
            data[2 * i + 1] = 10.0 * v;
        }
        let rows = summary_many(&data, 2, 6, 2, &SummaryOptions::default()).unwrap();
        assert_eq!(rows.len(), 2);
        assert!((rows[1].mean - 10.0 * rows[0].mean).abs() < 1e-12);
        assert_eq!(rows[1].r_hat, rows[0].r_hat, "R-hat is rank based");
        assert!(
            summary_many(
                &data,
                2,
                6,
                2,
                &SummaryOptions {
                    ci_prob: 1.5,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}

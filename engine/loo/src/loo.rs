//! PSIS-LOO: pointwise and total elpd, p_loo, looic and the Pareto k
//! diagnostics (Vehtari, Gelman and Gabry 2017; Vehtari et al. 2024).
//!
//! Ported from arviz-stats 1.3.3 (`base/diagnostics.py::_loo` and
//! `_summary`, `loo/loo_helper.py::_warn_pareto_k`), Apache-2.0. The
//! per-observation effective sample size and the k-hat categories follow the
//! PSIS paper (section 3 and table 1).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::LooError;
use crate::psis::{TailRule, logsumexp, psis};

/// Options for [`loo`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LooOptions {
    /// Relative efficiency of the draws (ESS / S): one value for every
    /// observation, or one per observation. Empty means 1 (independent draws).
    pub r_eff: Vec<f64>,
    pub tail: TailRule,
}

/// Pointwise PSIS-LOO values.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Pointwise {
    pub elpd_loo: Vec<f64>,
    pub p_loo: Vec<f64>,
    /// Log pointwise predictive density using the full posterior.
    pub lppd: Vec<f64>,
    pub k_hat: Vec<f64>,
    /// PSIS effective sample size: `r_eff / sum(w^2)` for normalised weights `w`.
    pub n_eff: Vec<f64>,
    pub tail_len: Vec<usize>,
}

/// Counts of observations per k-hat category (PSIS paper, table 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct KhatCounts {
    /// k <= threshold: reliable.
    pub good: usize,
    /// threshold < k <= 1: unreliable, but the estimate is finite-variance-ish.
    pub bad: usize,
    /// k > 1 (including `inf`, a tail that couldn't be fitted): unusable.
    pub very_bad: usize,
}

/// PSIS-LOO estimates and diagnostics.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Loo {
    pub n_samples: usize,
    pub n_obs: usize,
    pub elpd_loo: f64,
    pub se_elpd_loo: f64,
    pub p_loo: f64,
    pub se_p_loo: f64,
    /// `-2 * elpd_loo` (the deviance scale).
    pub looic: f64,
    pub se_looic: f64,
    pub lppd: f64,
    /// `min(1 - 1 / log10(S), 0.7)`.
    pub khat_threshold: f64,
    pub khat_counts: KhatCounts,
    pub pointwise: Pointwise,
}

/// Sample-size dependent k-hat threshold, `min(1 - 1/log10(S), 0.7)`
/// (PSIS paper, section 3.2.4; arviz-stats `_warn_pareto_k`).
pub fn khat_threshold(n_samples: usize) -> f64 {
    if n_samples > 1 {
        (1.0 - 1.0 / (n_samples as f64).log10()).min(0.7)
    } else {
        0.7
    }
}

/// Smallest sample size for which PSIS with shape `k` is expected to be
/// reliable, `10^(1 / (1 - max(0, k)))` (inf for k >= 1).
pub fn min_sample_size(k: f64) -> f64 {
    if k < 1.0 {
        10f64.powf(1.0 / (1.0 - k.max(0.0)))
    } else {
        f64::INFINITY
    }
}

pub fn khat_counts(k_hat: &[f64], n_samples: usize) -> KhatCounts {
    let thr = khat_threshold(n_samples);
    let mut c = KhatCounts::default();
    for &k in k_hat {
        if k <= thr {
            c.good += 1;
        } else if k <= 1.0 {
            c.bad += 1;
        } else {
            c.very_bad += 1; // includes inf and NaN
        }
    }
    c
}

fn check(log_lik: &[f64], n_samples: usize, n_obs: usize) -> Result<(), LooError> {
    if n_samples.checked_mul(n_obs) != Some(log_lik.len()) {
        return Err(LooError::Shape {
            len: log_lik.len(),
            n_samples,
            n_obs,
        });
    }
    if n_samples < 2 {
        return Err(LooError::TooFew {
            what: "samples",
            min: 2,
            got: n_samples,
        });
    }
    if n_obs < 1 {
        return Err(LooError::TooFew {
            what: "observations",
            min: 1,
            got: n_obs,
        });
    }
    if let Some(index) = log_lik.iter().position(|v| !v.is_finite()) {
        return Err(LooError::NonFinite {
            what: "log_lik",
            index,
            value: log_lik[index],
        });
    }
    Ok(())
}

fn r_eff_for(opts: &LooOptions, n_obs: usize) -> Result<Vec<f64>, LooError> {
    let r = match opts.r_eff.len() {
        0 => vec![1.0; n_obs],
        1 => vec![opts.r_eff[0]; n_obs],
        k if k == n_obs => opts.r_eff.clone(),
        k => return Err(LooError::REffLen { n_obs, got: k }),
    };
    if let Some(&bad) = r.iter().find(|&&v| !(v > 0.0 && v.is_finite())) {
        return Err(LooError::REff(bad));
    }
    Ok(r)
}

fn column(log_lik: &[f64], n_samples: usize, n_obs: usize, i: usize) -> Vec<f64> {
    (0..n_samples).map(|s| log_lik[s * n_obs + i]).collect()
}

/// Pointwise PSIS-LOO for `log_lik` (row-major `n_samples × n_obs`),
/// in parallel over observations.
pub fn loo_pointwise(
    log_lik: &[f64],
    n_samples: usize,
    n_obs: usize,
    opts: &LooOptions,
) -> Result<Pointwise, LooError> {
    check(log_lik, n_samples, n_obs)?;
    let r_eff = r_eff_for(opts, n_obs)?;
    let ln_s = (n_samples as f64).ln();
    let rows: Vec<(f64, f64, f64, f64, usize)> = (0..n_obs)
        .into_par_iter()
        .map(|i| {
            let ll = column(log_lik, n_samples, n_obs, i);
            let neg: Vec<f64> = ll.iter().map(|&v| -v).collect();
            let p = psis(&neg, r_eff[i], opts.tail);
            let sum: Vec<f64> = p.log_weights.iter().zip(&ll).map(|(w, l)| w + l).collect();
            let elpd = logsumexp(&sum);
            let lppd = logsumexp(&ll) - ln_s;
            let sum_w2: f64 = p.log_weights.iter().map(|&w| (2.0 * w).exp()).sum();
            (elpd, lppd, p.k_hat, r_eff[i] / sum_w2, p.tail_len)
        })
        .collect();
    let mut out = Pointwise::default();
    for (elpd, lppd, k, ne, tl) in rows {
        out.elpd_loo.push(elpd);
        out.p_loo.push(lppd - elpd);
        out.lppd.push(lppd);
        out.k_hat.push(k);
        out.n_eff.push(ne);
        out.tail_len.push(tl);
    }
    Ok(out)
}

/// `sqrt(n * var(x, ddof = 1))`, 0 for one value.
fn se_of_sum(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mean = x.iter().sum::<f64>() / nf;
    let ss: f64 = x.iter().map(|v| (v - mean) * (v - mean)).sum();
    (nf * ss / (nf - 1.0)).sqrt()
}

/// PSIS-LOO totals, standard errors and diagnostics.
pub fn loo(
    log_lik: &[f64],
    n_samples: usize,
    n_obs: usize,
    opts: &LooOptions,
) -> Result<Loo, LooError> {
    let pw = loo_pointwise(log_lik, n_samples, n_obs, opts)?;
    let elpd: f64 = pw.elpd_loo.iter().sum();
    let p_loo: f64 = pw.p_loo.iter().sum();
    let se = se_of_sum(&pw.elpd_loo);
    Ok(Loo {
        n_samples,
        n_obs,
        elpd_loo: elpd,
        se_elpd_loo: se,
        p_loo,
        se_p_loo: se_of_sum(&pw.p_loo),
        looic: -2.0 * elpd,
        se_looic: 2.0 * se,
        lppd: elpd + p_loo,
        khat_threshold: khat_threshold(n_samples),
        khat_counts: khat_counts(&pw.k_hat, n_samples),
        pointwise: pw,
    })
}

/// Relative efficiency per observation: the ESS of the likelihood values
/// `exp(log_lik)` divided by the number of draws (Vehtari et al. 2017,
/// section 3.1; the ESS is caliper-diag's basic split-chain ESS, arviz's
/// `ess(method="mean")`). `log_lik` is row-major `(chains, draws, obs)`.
/// An observation whose likelihood is constant gets 1.
pub fn relative_eff(
    log_lik: &[f64],
    n_chains: usize,
    n_draws: usize,
    n_obs: usize,
) -> Result<Vec<f64>, LooError> {
    let n_samples = n_chains * n_draws;
    check(log_lik, n_samples, n_obs)?;
    Ok((0..n_obs)
        .into_par_iter()
        .map(|i| {
            let ll = column(log_lik, n_samples, n_obs, i);
            let mx = ll.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lik: Vec<f64> = ll.iter().map(|&v| (v - mx).exp()).collect();
            if lik.iter().all(|&v| v == lik[0]) {
                return 1.0;
            }
            let d = caliper_diag::Draws::new(&lik, n_chains, n_draws).expect("shape checked");
            let ess = caliper_diag::ess_mean(d);
            if ess.is_finite() && ess > 0.0 {
                ess / n_samples as f64
            } else {
                1.0
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normal_ll(n_samples: usize, y: &[f64], seed: u64) -> Vec<f64> {
        // posterior draws of a mean, crude normal via sum of uniforms; ll of y_i ~ N(mu, 1)
        let mut s = seed;
        let mut u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut out = Vec::with_capacity(n_samples * y.len());
        let n = y.len() as f64;
        let ybar = y.iter().sum::<f64>() / n;
        for _ in 0..n_samples {
            let z: f64 = (0..12).map(|_| u()).sum::<f64>() - 6.0;
            let mu = ybar + z / n.sqrt();
            for &yi in y {
                out.push(-0.5 * (yi - mu) * (yi - mu) - 0.5 * (2.0 * std::f64::consts::PI).ln());
            }
        }
        out
    }

    #[test]
    fn totals_are_sums_and_identities_hold() {
        let y: Vec<f64> = (0..40)
            .map(|i| ((i * 37 % 17) as f64 - 8.0) / 4.0)
            .collect();
        let ll = normal_ll(2000, &y, 11);
        let r = loo(&ll, 2000, y.len(), &LooOptions::default()).unwrap();
        let s: f64 = r.pointwise.elpd_loo.iter().sum();
        assert!((r.elpd_loo - s).abs() < 1e-9);
        assert!((r.looic + 2.0 * r.elpd_loo).abs() < 1e-12);
        assert!((r.lppd - (r.elpd_loo + r.p_loo)).abs() < 1e-9);
        // one parameter: p_loo close to 1, elpd below lppd
        assert!(r.p_loo > 0.5 && r.p_loo < 1.6, "{}", r.p_loo);
        assert!(r.pointwise.p_loo.iter().all(|&p| p > -1e-12));
        assert_eq!(r.khat_counts.good, y.len());
        assert!((r.khat_threshold - (1.0 - 1.0 / 2000f64.log10())).abs() < 1e-15);
    }

    #[test]
    fn exact_for_constant_log_lik() {
        let ll = vec![-2.5; 300 * 3];
        let r = loo(&ll, 300, 3, &LooOptions::default()).unwrap();
        for i in 0..3 {
            assert!((r.pointwise.elpd_loo[i] + 2.5).abs() < 1e-12);
            assert!(r.pointwise.p_loo[i].abs() < 1e-12);
            assert_eq!(r.pointwise.k_hat[i], f64::INFINITY);
        }
        assert_eq!(r.khat_counts.very_bad, 3);
    }

    #[test]
    fn thresholds() {
        assert!((khat_threshold(100) - 0.5).abs() < 1e-15);
        assert_eq!(khat_threshold(4000), 0.7);
        assert!((min_sample_size(0.5) - 100.0).abs() < 1e-9);
        assert_eq!(min_sample_size(-0.2), 10.0);
        assert_eq!(min_sample_size(1.2), f64::INFINITY);
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(matches!(
            loo(&[0.0; 5], 2, 3, &LooOptions::default()),
            Err(LooError::Shape { .. })
        ));
        assert!(matches!(
            loo(&[0.0, f64::NAN], 2, 1, &LooOptions::default()),
            Err(LooError::NonFinite { .. })
        ));
        let o = LooOptions {
            r_eff: vec![1.0, 1.0],
            ..Default::default()
        };
        assert!(matches!(
            loo(&[0.0; 9], 3, 3, &o),
            Err(LooError::REffLen { .. })
        ));
        let o = LooOptions {
            r_eff: vec![0.0],
            ..Default::default()
        };
        assert!(matches!(loo(&[0.0; 9], 3, 3, &o), Err(LooError::REff(_))));
    }

    #[test]
    fn relative_eff_of_iid_is_near_one_and_constant_is_one() {
        let y = [0.3, -1.0];
        let ll = normal_ll(4000, &y, 5);
        let r = relative_eff(&ll, 4, 1000, 2).unwrap();
        for v in r {
            assert!((v - 1.0).abs() < 0.15, "{v}");
        }
        let r = relative_eff(&vec![1.0; 8 * 4], 2, 4, 4).unwrap();
        assert_eq!(r, vec![1.0; 4]);
    }
}

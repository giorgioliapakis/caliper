//! Monte Carlo standard errors.
//!
//! Ported from arviz-stats 1.3.3 `_mcse_mean`, `_mcse_sd`, `_mcse_quantile`
//! (Apache-2.0) and posterior `mcse_mean`, `mcse_sd`, `mcse_quantile`
//! (BSD-3-Clause); method from Vehtari et al. (2021), section 4.

use crate::draws::{Draws, not_valid};
use crate::ess::{ess_mean, ess_quantile};
use crate::special::beta_ppf;
use crate::stats::{mean, pairwise_sum_by, sorted, var};

/// MCSE of the posterior mean: sd / sqrt(ESS of the mean).
pub fn mcse_mean(d: Draws<'_>) -> f64 {
    if not_valid(d, 1) {
        return f64::NAN;
    }
    var(d.data(), 1).sqrt() / ess_mean(d).sqrt()
}

/// MCSE of the posterior standard deviation, from the ESS of the squared
/// centred draws and a delta-method variance of the variance.
pub fn mcse_sd(d: Draws<'_>) -> f64 {
    if not_valid(d, 1) {
        return f64::NAN;
    }
    let x = d.data();
    let m = mean(x);
    let sq: Vec<f64> = x
        .iter()
        .map(|&v| {
            let c = v - m;
            c * c
        })
        .collect();
    let ess = ess_mean(Draws::new(&sq, d.n_chains(), d.n_draws()).expect("same shape"));
    let n = x.len() as f64;
    let evar = pairwise_sum_by(sq.len(), &|i| sq[i]) / n;
    // numpy evaluates sims_c**4 with libm pow
    let e4 = pairwise_sum_by(x.len(), &|i| (x[i] - m).powf(4.0)) / n;
    let varvar = (e4 - evar * evar) / ess;
    let varsd = varvar / evar / 4.0;
    varsd.sqrt()
}

/// MCSE of the quantile at `prob`: half the width of a ±1 sd interval for
/// the quantile, read off the sorted draws via Beta quantiles of the
/// quantile ESS.
pub fn mcse_quantile(d: Draws<'_>, prob: f64) -> f64 {
    if not_valid(d, 1) {
        return f64::NAN;
    }
    let ess = ess_quantile(d, prob);
    let a = ess * prob + 1.0;
    let b = ess * (1.0 - prob) + 1.0;
    let p_lo = beta_ppf(0.158_655_3, a, b);
    let p_hi = beta_ppf(0.841_344_7, a, b);
    let s = sorted(d.data());
    let size = s.len() as f64;
    // np.nanmax / np.nanmin: a NaN ppf falls back to the array ends
    let lo = p_lo * size - 1.0;
    let hi = p_hi * size - 1.0;
    let lo = if lo.is_nan() { 0.0 } else { lo.max(0.0) };
    let hi = if hi.is_nan() {
        size - 1.0
    } else {
        hi.min(size - 1.0)
    };
    let th1 = s[lo.floor() as usize];
    let th2 = s[hi.ceil() as usize];
    (th2 - th1) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    #[test]
    fn iid_normal_mcse_matches_theory() {
        // sd/sqrt(N) for the mean, sd/sqrt(2N) for the sd
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let (c, n) = (4, 5000);
        let x: Vec<f64> = (0..c * n)
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        let d = Draws::new(&x, c, n).unwrap();
        let total = (c * n) as f64;
        assert!((mcse_mean(d) * total.sqrt() - 1.0).abs() < 0.05);
        assert!((mcse_sd(d) * (2.0 * total).sqrt() - 1.0).abs() < 0.08);
        // quantile MCSE at the median: sqrt(p(1-p)/N) / density(0)
        let theory = (0.25 / total).sqrt() * (2.0 * std::f64::consts::PI).sqrt();
        assert!((mcse_quantile(d, 0.5) / theory - 1.0).abs() < 0.15);
    }

    #[test]
    fn constant_draws() {
        let x = vec![2.0; 40];
        let d = Draws::new(&x, 2, 20).unwrap();
        assert_eq!(mcse_mean(d), 0.0);
        assert!(mcse_sd(d).is_nan());
        assert_eq!(mcse_quantile(d, 0.05), 0.0);
    }
}

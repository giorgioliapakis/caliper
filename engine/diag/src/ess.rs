//! Effective sample size.
//!
//! Ported from arviz-stats 1.3.3 `_DiagnosticsBase._ess`, `_ess_bulk`,
//! `_ess_tail`, `_ess_mean`, `_ess_quantile` (Apache-2.0) and posterior's
//! `.ess` (BSD-3-Clause); method from Vehtari et al. (2021) and Geyer (1992),
//! "Practical Markov chain Monte Carlo", *Statistical Science* 7(4).

use crate::acov::mean_autocov;
use crate::draws::{Draws, Mat, not_valid, split_chains};
use crate::stats::{quantile_sorted, sorted, sum, var, z_scale};

/// Quantiles used for tail ESS: 5% and 95% (Vehtari et al. 2021, R
/// `posterior::ess_tail`). Note arviz-stats' `summary` instead uses
/// `(1 - ci_prob, ci_prob)`; pass those explicitly to reproduce it.
pub const DEFAULT_TAIL_PROBS: (f64, f64) = (0.05, 0.95);

/// ESS of a (chains × draws) matrix: autocorrelations combined across
/// chains, truncated with Geyer's initial positive sequence and made
/// monotone (Geyer's initial monotone sequence). A literal port of
/// arviz-stats `_ess`, including its handling of very short chains.
pub(crate) fn ess_core(m: &Mat) -> f64 {
    let (n_chain, n_draw) = (m.rows, m.cols);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in &m.data {
        if x.is_nan() {
            lo = f64::NAN;
            hi = f64::NAN;
            break;
        }
        lo = lo.min(x);
        hi = hi.max(x);
    }
    // numpy's float resolution (1e-15): a constant input has ESS = size
    if hi - lo < 1e-15 {
        return (n_chain * n_draw) as f64;
    }
    let acov = mean_autocov(m);
    let nd = n_draw as f64;
    let chain_mean: Vec<f64> = (0..n_chain).map(|r| crate::stats::mean(m.row(r))).collect();
    let mean_var = acov[0] * nd / (nd - 1.0);
    let mut var_plus = mean_var * (nd - 1.0) / nd;
    if n_chain > 1 {
        var_plus += var(&chain_mean, 1);
    }

    let mut rho = vec![0.0; n_draw];
    let mut rho_even = 1.0;
    rho[0] = rho_even;
    let mut rho_odd = 1.0 - (mean_var - acov[1]) / var_plus;
    rho[1] = rho_odd;

    // Geyer's initial positive sequence
    let mut t = 1usize;
    while t + 3 < n_draw && (rho_even + rho_odd) > 0.0 {
        rho_even = 1.0 - (mean_var - acov[t + 1]) / var_plus;
        rho_odd = 1.0 - (mean_var - acov[t + 2]) / var_plus;
        if (rho_even + rho_odd) >= 0.0 {
            rho[t + 1] = rho_even;
            rho[t + 2] = rho_odd;
        }
        t += 2;
    }
    // max_t can be -1 for very short chains; arviz relies on Python slicing there
    let max_t = t as isize - 2;
    let tail_idx = (max_t + 1) as usize;
    if rho_even > 0.0 {
        rho[tail_idx] = rho_even;
    }
    // Geyer's initial monotone sequence
    let mut t = 1isize;
    while t <= max_t - 2 {
        let u = t as usize;
        if (rho[u + 1] + rho[u + 2]) > (rho[u - 1] + rho[u]) {
            rho[u + 1] = (rho[u - 1] + rho[u]) / 2.0;
            rho[u + 2] = rho[u + 1];
        }
        t += 2;
    }

    let ess = (n_chain * n_draw) as f64;
    let mut tau = -1.0 + 2.0 * sum(&rho[..tail_idx]) + rho[tail_idx];
    let bound = 1.0 / ess.log10();
    if bound > tau {
        tau = bound;
    }
    if rho.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    ess / tau
}

/// Bulk ESS: ESS of the rank-normalised split chains. NaN if any draw is NaN
/// or there are fewer than 4 draws per chain.
pub fn ess_bulk(d: Draws<'_>) -> f64 {
    if not_valid(d, 1) {
        return f64::NAN;
    }
    ess_core(&z_scale(&split_chains(&Mat::from(d))))
}

/// Basic ESS of the split chains (`ess(method="mean")`, posterior
/// `ess_mean`/`ess_basic`): the ESS that governs the MCSE of the mean.
pub fn ess_mean(d: Draws<'_>) -> f64 {
    if not_valid(d, 1) {
        return f64::NAN;
    }
    ess_core(&split_chains(&Mat::from(d)))
}

/// ESS for the quantile at `prob`: basic ESS of the indicator
/// `draw <= quantile(draws, prob)` over the split chains.
pub fn ess_quantile(d: Draws<'_>, prob: f64) -> f64 {
    if not_valid(d, 1) {
        return f64::NAN;
    }
    ess_quantile_sorted(d, &sorted(d.data()), prob)
}

/// [`ess_quantile`] given the sorted draws, without the validity check.
pub(crate) fn ess_quantile_sorted(d: Draws<'_>, s: &[f64], prob: f64) -> f64 {
    let q = quantile_sorted(s, prob);
    let ind = Mat::from(d).map(|x| if x <= q { 1.0 } else { 0.0 });
    ess_core(&split_chains(&ind))
}

/// [`ess_tail`] given the sorted draws, without the validity check.
pub(crate) fn ess_tail_sorted(d: Draws<'_>, s: &[f64], probs: (f64, f64)) -> f64 {
    let lo = ess_quantile_sorted(d, s, probs.0);
    let hi = ess_quantile_sorted(d, s, probs.1);
    // Python's min(a, b): returns a unless b < a
    if hi < lo { hi } else { lo }
}

/// Tail ESS: the smaller of the quantile ESS at `probs.0` and `probs.1`
/// (usually [`DEFAULT_TAIL_PROBS`]).
pub fn ess_tail(d: Draws<'_>, probs: (f64, f64)) -> f64 {
    if not_valid(d, 1) {
        return f64::NAN;
    }
    ess_tail_sorted(d, &sorted(d.data()), probs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    fn normal(seed: u64, n: usize) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..n).map(|_| StandardNormal.sample(&mut rng)).collect()
    }

    fn ar1(seed: u64, chains: usize, draws: usize, rho: f64) -> Vec<f64> {
        let e = normal(seed, chains * draws);
        let s = (1.0 - rho * rho).sqrt();
        let mut x = vec![0.0; chains * draws];
        for c in 0..chains {
            // start from the stationary distribution
            x[c * draws] = e[c * draws];
            for t in 1..draws {
                x[c * draws + t] = rho * x[c * draws + t - 1] + s * e[c * draws + t];
            }
        }
        x
    }

    #[test]
    fn iid_normal_ess_is_about_n() {
        let (c, n) = (4, 5000);
        let x = normal(1, c * n);
        let d = Draws::new(&x, c, n).unwrap();
        let total = (c * n) as f64;
        for e in [ess_bulk(d), ess_mean(d)] {
            assert!((e / total - 1.0).abs() < 0.05, "ess {e} vs {total}");
        }
        // indicator ESS at the 5% quantile is noisier
        assert!((ess_tail(d, DEFAULT_TAIL_PROBS) / total - 1.0).abs() < 0.1);
    }

    #[test]
    fn ar1_ess_matches_closed_form() {
        // ESS of the mean of a stationary AR(1) is N (1 - rho) / (1 + rho)
        let (c, n) = (4, 20_000);
        for (seed, rho) in [(2, 0.5), (3, 0.9), (4, -0.3)] {
            let x = ar1(seed, c, n, rho);
            let d = Draws::new(&x, c, n).unwrap();
            let expected = (c * n) as f64 * (1.0 - rho) / (1.0 + rho);
            let got = ess_mean(d);
            assert!(
                (got / expected - 1.0).abs() < 0.08,
                "rho={rho}: ess {got} vs {expected}"
            );
            // rank normalisation doesn't change this for a Gaussian process much
            let bulk = ess_bulk(d);
            assert!(
                (bulk / expected - 1.0).abs() < 0.1,
                "rho={rho}: bulk {bulk}"
            );
        }
    }

    #[test]
    fn edge_cases_follow_arviz() {
        // constant: ESS equals the number of (split) draws
        let x = vec![3.0; 40];
        let d = Draws::new(&x, 2, 20).unwrap();
        assert_eq!(ess_bulk(d), 40.0);
        assert_eq!(ess_tail(d, DEFAULT_TAIL_PROBS), 40.0);
        // fewer than 4 draws or any NaN: NaN
        let d = Draws::new(&x[..6], 2, 3).unwrap();
        assert!(ess_bulk(d).is_nan());
        let mut y = normal(5, 40);
        y[7] = f64::NAN;
        assert!(ess_bulk(Draws::new(&y, 2, 20).unwrap()).is_nan());
        // four draws in one chain: max_t == -1 branch
        let z = [0.1, 0.4, -0.3, 0.2];
        let e = ess_bulk(Draws::new(&z, 1, 4).unwrap());
        assert!(e.is_finite() && e > 0.0);
    }
}

//! Pareto-smoothed importance sampling (Vehtari et al. 2024).
//!
//! Ported from arviz-stats 1.3.3 (`base/diagnostics.py`: `_psislw`,
//! `_get_ps_tails`, `_ps_tail`, `_gpdfit`, `_gpinv`), Apache-2.0. The
//! generalised Pareto fit is Zhang and Stephens (2009) with the weakly
//! informative prior on k of Vehtari et al. (2024, appendix C).
//!
//! Two documented departures from arviz-stats, both following the paper (and
//! matching R loo, which was used as a black-box oracle only):
//!
//! * the tail length is `ceil(min(0.2 S, 3 sqrt(S / r_eff)))` (paper, eq. 8);
//!   arviz takes the floor. [`TailRule::ArvizFloor`] reproduces arviz.
//! * when the tail can't be fitted (fewer than 5 tail draws, a tail of
//!   identical values, a first quartile equal to the minimum, or a scale
//!   estimate that isn't a positive number) the raw importance weights are
//!   kept and `k_hat` is `+inf`, flagging the observation as unreliable.
//!   arviz raises an error, returns NaN for k, or (for a NaN scale) returns
//!   NaN weights there.

/// How many draws form the Pareto tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TailRule {
    /// `ceil(min(0.2 S, 3 sqrt(S / r_eff)))`: the PSIS paper and R loo.
    #[default]
    Paper,
    /// `floor` of the same: arviz-stats 1.3.3 (`_get_ps_tails`).
    ArvizFloor,
}

/// Number of tail draws for `n_samples` draws with relative efficiency `r_eff`.
pub fn tail_length(n_samples: usize, r_eff: f64, rule: TailRule) -> usize {
    let s = n_samples as f64;
    let m = (0.2 * s).min(3.0 * (s / r_eff).sqrt());
    let m = match rule {
        TailRule::Paper => m.ceil(),
        TailRule::ArvizFloor => {
            // arviz: floor(3 sqrt(S / r)) if S r > 225 else floor(S / 5); the
            // branch picks the smaller of the two, as min() does.
            if s * r_eff > 225.0 {
                (3.0 * (s / r_eff).sqrt()).floor()
            } else {
                (s / 5.0).floor()
            }
        }
    };
    (m.max(0.0) as usize).min(n_samples.saturating_sub(1))
}

/// Numerically stable `log(sum(exp(x)))` (scipy's convention: a non-finite
/// maximum is replaced by 0 before shifting).
pub fn logsumexp(x: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in x {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        m = 0.0;
    }
    let s: f64 = x.iter().map(|&v| (v - m).exp()).sum();
    s.ln() + m
}

/// Generalised Pareto fit to `x`, sorted ascending and positive (exceedances
/// over a threshold). Returns `(k, sigma)` with the prior-adjusted k.
/// Returns `(NaN, NaN)` when the first quartile does not exceed the minimum
/// (the data are far from a generalised Pareto), and `(inf, NaN)` when the
/// estimate is not a number.
pub fn gpd_fit(x: &[f64]) -> (f64, f64) {
    const PRIOR_BS: f64 = 3.0;
    const PRIOR_K: f64 = 10.0;
    let n = x.len();
    let nf = n as f64;
    let m_est = 30 + (nf.sqrt() as usize);
    let xstar = x[((nf / 4.0 + 0.5) - 1.0) as usize];
    if xstar <= x[0] {
        return (f64::NAN, f64::NAN);
    }
    let x_max = x[n - 1];
    let mut b: Vec<f64> = (1..=m_est)
        .map(|j| {
            let v = 1.0 - (m_est as f64 / (j as f64 - 0.5)).sqrt();
            v / (PRIOR_BS * xstar) + 1.0 / x_max
        })
        .collect();
    let mean_log1p = |bj: f64| -> f64 { x.iter().map(|&xi| (-bj * xi).ln_1p()).sum::<f64>() / nf };
    let len_scale: Vec<f64> = b
        .iter()
        .map(|&bj| {
            let k = mean_log1p(bj);
            nf * ((-bj / k).ln() - k - 1.0)
        })
        .collect();
    let lse = logsumexp(&len_scale);
    let mut w: Vec<f64> = len_scale.iter().map(|&l| (l - lse).exp()).collect();
    // remove negligible weights (as arviz does)
    let eps10 = 10.0 * f64::EPSILON;
    if w.iter().any(|&wi| wi.is_nan() || wi < eps10) {
        let keep: Vec<usize> = (0..w.len()).filter(|&i| w[i] >= eps10).collect();
        w = keep.iter().map(|&i| w[i]).collect();
        b = keep.iter().map(|&i| b[i]).collect();
    }
    let wsum: f64 = w.iter().sum();
    w.iter_mut().for_each(|wi| *wi /= wsum);
    let b_post: f64 = b.iter().zip(&w).map(|(bi, wi)| bi * wi).sum();
    let kappa = mean_log1p(b_post);
    let sigma = -kappa / b_post;
    let kappa = (nf * kappa + PRIOR_K * 0.5) / (nf + PRIOR_K);
    if kappa.is_nan() {
        return (f64::INFINITY, f64::NAN);
    }
    (kappa, sigma)
}

/// Quantile of the generalised Pareto distribution with shape `k`, scale
/// `sigma` and location `mu` at probability `p`.
pub fn gpd_quantile(p: f64, k: f64, sigma: f64, mu: f64) -> f64 {
    if sigma.is_nan() || sigma <= 0.0 {
        return f64::NAN;
    }
    if k == 0.0 {
        mu - sigma * (-p).ln_1p()
    } else {
        mu + sigma * (-k * (-p).ln_1p()).exp_m1() / k
    }
}

/// Smoothed, normalised log weights for one set of log importance ratios.
#[derive(Debug, Clone, PartialEq)]
pub struct Psis {
    /// Normalised so that `logsumexp(log_weights) == 0`.
    pub log_weights: Vec<f64>,
    /// Pareto shape of the weight tail; `+inf` when the tail couldn't be fitted.
    pub k_hat: f64,
    /// Number of tail draws used for the fit.
    pub tail_len: usize,
    /// Whether the tail was replaced by Pareto quantiles.
    pub smoothed: bool,
}

/// PSIS for log importance ratios `log_ratios` (for LOO: minus the
/// log-likelihood of the left-out observation at each draw).
///
/// The caller guarantees the ratios are finite (see `loo`).
pub fn psis(log_ratios: &[f64], r_eff: f64, rule: TailRule) -> Psis {
    let n = log_ratios.len();
    let mut lw: Vec<f64> = log_ratios.to_vec();
    let mx = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    lw.iter_mut().for_each(|v| *v -= mx);
    let tail_len = tail_length(n, r_eff, rule);
    let mut k_hat = f64::INFINITY;
    let mut smoothed = false;
    if tail_len >= 5 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| lw[a].total_cmp(&lw[b]));
        let first = n - tail_len;
        let tail: Vec<f64> = order[first..].iter().map(|&i| lw[i]).collect();
        let cutoff = lw[order[first - 1]];
        let max_tail = tail[tail_len - 1];
        let min_tail = tail[0];
        if (max_tail - min_tail).abs() >= f64::MIN_POSITIVE {
            let exp_cut = cutoff.exp();
            let exceed: Vec<f64> = tail.iter().map(|&v| v.exp() - exp_cut).collect();
            let (k, sigma) = gpd_fit(&exceed);
            // A non-finite scale (e.g. a first quartile so small that the grid
            // overflows) can't be smoothed either; arviz smooths with it and
            // returns NaN weights.
            if k.is_finite() && sigma.is_finite() && sigma > 0.0 {
                k_hat = k;
                let m = tail_len as f64;
                for (j, &i) in order[first..].iter().enumerate() {
                    let p = (j as f64 + 0.5) / m;
                    let mut v = gpd_quantile(p, k, sigma, exp_cut).ln();
                    if v > max_tail {
                        v = max_tail;
                    }
                    lw[i] = v;
                }
                smoothed = true;
            }
            // k NaN (first quartile at the minimum) or inf: keep raw weights, k_hat = inf.
        }
    }
    let lse = logsumexp(&lw);
    lw.iter_mut().for_each(|v| *v -= lse);
    Psis {
        log_weights: lw,
        k_hat,
        tail_len,
        smoothed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64)
            })
            .collect()
    }

    #[test]
    fn tail_rules_differ_only_by_rounding() {
        assert_eq!(tail_length(1000, 1.0, TailRule::Paper), 95);
        assert_eq!(tail_length(1000, 1.0, TailRule::ArvizFloor), 94);
        assert_eq!(tail_length(100, 1.0, TailRule::Paper), 20);
        assert_eq!(tail_length(100, 1.0, TailRule::ArvizFloor), 20);
        assert_eq!(tail_length(20, 1.0, TailRule::Paper), 4);
        for s in [10usize, 50, 226, 400, 1000, 4000, 10_000] {
            for r in [0.1, 0.5, 1.0, 1.7] {
                let a = tail_length(s, r, TailRule::Paper);
                let b = tail_length(s, r, TailRule::ArvizFloor);
                assert!(a == b || a == b + 1, "{s} {r}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn gpd_fit_recovers_shape() {
        // Exact GPD quantiles at k = 0.5, sigma = 1: the fit should land near 0.5
        // (the prior pulls slightly towards 0.5 anyway).
        let n = 2000;
        let x: Vec<f64> = (0..n)
            .map(|i| gpd_quantile((i as f64 + 0.5) / n as f64, 0.5, 1.0, 0.0))
            .collect();
        let (k, sigma) = gpd_fit(&x);
        assert!((k - 0.5).abs() < 0.02, "{k}");
        assert!((sigma - 1.0).abs() < 0.05, "{sigma}");
        let x: Vec<f64> = (0..n)
            .map(|i| gpd_quantile((i as f64 + 0.5) / n as f64, -0.3, 2.0, 0.0))
            .collect();
        let (k, _) = gpd_fit(&x);
        assert!((k + 0.3).abs() < 0.05, "{k}");
    }

    #[test]
    fn weights_normalised_and_tail_capped() {
        let u = lcg(7, 1000);
        let lr: Vec<f64> = u.iter().map(|&v| 3.0 * (v - 0.5)).collect();
        let p = psis(&lr, 1.0, TailRule::Paper);
        assert!(p.smoothed);
        assert!(logsumexp(&p.log_weights).abs() < 1e-12);
        // the largest smoothed weight never exceeds the largest raw weight
        let raw_max = lr.iter().copied().fold(f64::NEG_INFINITY, f64::max) - logsumexp(&lr);
        let sm_max = p
            .log_weights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(sm_max <= raw_max + 1e-12);
        // light tails: uniform ratios give a negative shape
        assert!(p.k_hat < 0.3, "{}", p.k_hat);
    }

    #[test]
    fn unfittable_tails_keep_raw_weights_and_flag_inf() {
        // constant ratios
        let p = psis(&vec![-1.3; 400], 1.0, TailRule::Paper);
        assert!(!p.smoothed && p.k_hat == f64::INFINITY);
        for w in &p.log_weights {
            assert!((w + (400f64).ln()).abs() < 1e-12);
        }
        // too few draws for a tail of 5
        let u = lcg(3, 20);
        let p = psis(&u, 1.0, TailRule::Paper);
        assert_eq!(p.tail_len, 4);
        assert!(!p.smoothed && p.k_hat == f64::INFINITY);
        let lse = logsumexp(&u);
        for (w, r) in p.log_weights.iter().zip(&u) {
            assert!((w - (r - lse)).abs() < 1e-12);
        }
    }

    #[test]
    fn logsumexp_handles_infinities() {
        assert_eq!(
            logsumexp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
        assert!((logsumexp(&[0.0, 0.0]) - 2f64.ln()).abs() < 1e-15);
        assert!((logsumexp(&[1000.0, 1000.0]) - (1000.0 + 2f64.ln())).abs() < 1e-12);
    }
}

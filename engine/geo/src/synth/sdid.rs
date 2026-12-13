// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Synthetic Difference-in-Differences (SDID; Arkhangelsky et al. 2021, *AER*,
//! "Synthetic Difference-in-Differences", BSD-3-Clause reference `synth-inference/synthdid`).
//!
//! Combines synthetic-control unit weights `omega` (matching treated units' pre-test
//! trajectory up to a level shift) with difference-in-differences time weights `lambda`
//! (matching control units' post-test average up to a time shift), solving both exact
//! simplex QPs via [`super::qp::simplex_qp`].
//!
//! Uncertainty comes from Algorithm 4 of Arkhangelsky et al. (placebo variance by
//! resampling `n_treated` pseudo-treated units from the control pool without replacement)
//! when `n_control > n_treated`, falling back to leave-one-unit-out jackknife variance
//! otherwise.

use serde::{Deserialize, Serialize};

use super::qp::simplex_qp;

/// Result of a Synthetic Difference-in-Differences readout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdidReadout {
    /// Average treatment effect on the treated (per treated unit, per post-period).
    pub att: f64,
    /// Total cumulative lift across all treated units and post-periods (`att * n_treated * n_post`).
    pub total_lift: f64,
    /// Standard error of `att` (placebo or jackknife).
    pub se_att: f64,
    /// Standard error of `total_lift` (`se_att * n_treated * n_post`).
    pub se_total: f64,
    /// Which SE method was used (`"placebo"` or `"jackknife"`).
    pub se_method: String,
    /// Number of placebo / jackknife replicates actually evaluated.
    pub n_replicates: usize,
    /// Control-unit weights `omega` (length `n_control`, on the simplex).
    pub omega: Vec<f64>,
    /// Pre-period time weights `lambda` (length `n_pre`, on the simplex).
    pub lambda: Vec<f64>,
    /// Daily (per-post-period) cumulative lift across all treated units (length `n_post`).
    pub cumulative_lift: Vec<f64>,
    /// Noise scale `sigma_hat` (SD of control first differences in the pre-period).
    pub sigma: f64,
}

/// Compute `sigma_hat`: sample SD of first-differenced control outcomes in the pre-period.
fn noise_scale(y: &[f64], t_total: usize, control: &[usize], t0: usize) -> f64 {
    let mut diffs = Vec::with_capacity(control.len() * t0.saturating_sub(1));
    if t0 >= 2 {
        for &i in control {
            let row = &y[i * t_total..i * t_total + t0];
            for t in 0..(t0 - 1) {
                diffs.push(row[t + 1] - row[t]);
            }
        }
    } else {
        for &i in control {
            diffs.push(y[i * t_total]);
        }
    }
    let n = diffs.len();
    if n < 2 {
        return 1e-6;
    }
    let mean = diffs.iter().sum::<f64>() / n as f64;
    let var = diffs.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1) as f64;
    var.sqrt().max(1e-12)
}

/// Solve SDID unit weights `omega` (length `n0`) and time weights `lambda` (length `t0`).
fn solve_weights(
    y: &[f64],
    t_total: usize,
    control: &[usize],
    treated: &[usize],
    t0: usize,
    t1: usize,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n0 = control.len();
    let n1 = treated.len();
    let sigma = noise_scale(y, t_total, control, t0);

    // --- 1. Unit weights omega (n0) ---
    // Eliminate free intercept omega_0 by centering each unit's pre-period series over t in 0..t0.
    let zeta_omega = ((n1 * t1) as f64).powf(0.25) * sigma;
    let ridge_omega = zeta_omega * zeta_omega * (t0 as f64);

    let mut a = vec![0.0; t0 * n0]; // row t, col j
    for (j, &i) in control.iter().enumerate() {
        let row = &y[i * t_total..i * t_total + t0];
        let mean = row.iter().sum::<f64>() / t0 as f64;
        for t in 0..t0 {
            a[t * n0 + j] = row[t] - mean;
        }
    }
    let mut b = vec![0.0; t0];
    for t in 0..t0 {
        let mut s = 0.0;
        for &i in treated {
            s += y[i * t_total + t];
        }
        b[t] = s / n1 as f64;
    }
    let b_mean = b.iter().sum::<f64>() / t0 as f64;
    for v in &mut b {
        *v -= b_mean;
    }

    let mut h_omega = vec![0.0; n0 * n0];
    let mut c_omega = vec![0.0; n0];
    for t in 0..t0 {
        let at = &a[t * n0..(t + 1) * n0];
        let bt = b[t];
        for j in 0..n0 {
            let aj = at[j];
            c_omega[j] += aj * bt;
            for k in j..n0 {
                h_omega[j * n0 + k] += aj * at[k];
            }
        }
    }
    for j in 0..n0 {
        h_omega[j * n0 + j] += ridge_omega;
        for k in (j + 1)..n0 {
            h_omega[k * n0 + j] = h_omega[j * n0 + k];
        }
    }
    let omega = simplex_qp(&h_omega, &c_omega, n0, None);

    // --- 2. Time weights lambda (t0) ---
    // Eliminate free intercept lambda_0 by centering each period over control units j in 0..n0.
    let zeta_lambda = 1e-6 * sigma;
    let ridge_lambda = zeta_lambda * zeta_lambda * (n0 as f64);

    let mut bm = vec![0.0; n0 * t0]; // row j, col t
    for t in 0..t0 {
        let mut mean = 0.0;
        for &i in control {
            mean += y[i * t_total + t];
        }
        mean /= n0 as f64;
        for (j, &i) in control.iter().enumerate() {
            bm[j * t0 + t] = y[i * t_total + t] - mean;
        }
    }
    let mut d = vec![0.0; n0];
    for (j, &i) in control.iter().enumerate() {
        let post = &y[i * t_total + t0..i * t_total + t0 + t1];
        d[j] = post.iter().sum::<f64>() / t1 as f64;
    }
    let d_mean = d.iter().sum::<f64>() / n0 as f64;
    for v in &mut d {
        *v -= d_mean;
    }

    let mut h_lam = vec![0.0; t0 * t0];
    let mut c_lam = vec![0.0; t0];
    for j in 0..n0 {
        let bj = &bm[j * t0..(j + 1) * t0];
        let dj = d[j];
        for t in 0..t0 {
            let bjt = bj[t];
            c_lam[t] += bjt * dj;
            for s in t..t0 {
                h_lam[t * t0 + s] += bjt * bj[s];
            }
        }
    }
    for t in 0..t0 {
        h_lam[t * t0 + t] += ridge_lambda;
        for s in (t + 1)..t0 {
            h_lam[s * t0 + t] = h_lam[t * t0 + s];
        }
    }
    let lambda = simplex_qp(&h_lam, &c_lam, t0, None);

    (omega, lambda, sigma)
}

/// Evaluate SDID ATT and daily treated-unit lift trajectory given weights.
fn eval_att(
    y: &[f64],
    t_total: usize,
    control: &[usize],
    treated: &[usize],
    t0: usize,
    omega: &[f64],
    lambda: &[f64],
) -> (f64, Vec<f64>) {
    let t1 = t_total - t0;
    let n1 = treated.len() as f64;

    // Pre-period weighted averages: y_tr_pre(lambda) and y_co_pre(omega, lambda).
    let mut y_tr_pre = 0.0;
    for (t, &lt) in lambda.iter().enumerate() {
        let mut tr_t = 0.0;
        for &i in treated {
            tr_t += y[i * t_total + t];
        }
        y_tr_pre += lt * (tr_t / n1);
    }

    let mut y_co_pre = 0.0;
    for (j, &i) in control.iter().enumerate() {
        let wj = omega[j];
        if wj == 0.0 {
            continue;
        }
        let mut s = 0.0;
        for (t, &lt) in lambda.iter().enumerate() {
            s += lt * y[i * t_total + t];
        }
        y_co_pre += wj * s;
    }

    let mut daily_cum = Vec::with_capacity(t1);
    let mut running = 0.0;
    let mut sum_att = 0.0;
    for k in 0..t1 {
        let t = t0 + k;
        let mut tr_t = 0.0;
        for &i in treated {
            tr_t += y[i * t_total + t];
        }
        tr_t /= n1;

        let mut co_t = 0.0;
        for (j, &i) in control.iter().enumerate() {
            co_t += omega[j] * y[i * t_total + t];
        }
        let tau_k = (tr_t - y_tr_pre) - (co_t - y_co_pre);
        sum_att += tau_k;
        running += tau_k * n1;
        daily_cum.push(running);
    }
    (sum_att / t1 as f64, daily_cum)
}

/// Simple deterministic splitmix64 PRNG for placebo sampling.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Run Synthetic Difference-in-Differences on a `(n_units, t_total)` row-major panel `y`.
///
/// `treated_mask` has length `n_units` (`true` for treated geos).
/// `t0` is the number of pre-treatment periods (`1..t_total`).
/// `n_placebo` is the number of placebo replicates for Algorithm 4 SE (default 200).
pub fn synthdid_readout(
    y: &[f64],
    n_units: usize,
    t_total: usize,
    treated_mask: &[bool],
    t0: usize,
    n_placebo: usize,
    seed: u64,
) -> Result<SdidReadout, String> {
    if y.len() != n_units * t_total {
        return Err(format!(
            "y length {} does not match n_units ({n_units}) * t_total ({t_total})",
            y.len()
        ));
    }
    if treated_mask.len() != n_units {
        return Err("treated_mask length must equal n_units".into());
    }
    if t0 < 2 || t0 >= t_total {
        return Err(format!(
            "need 2 <= t0 < t_total, got t0={t0}, t_total={t_total}"
        ));
    }
    let t1 = t_total - t0;
    let mut treated = Vec::new();
    let mut control = Vec::new();
    for (i, &is_tr) in treated_mask.iter().enumerate() {
        if is_tr {
            treated.push(i);
        } else {
            control.push(i);
        }
    }
    if treated.is_empty() || control.len() < 2 {
        return Err("need at least 1 treated unit and 2 control units".into());
    }

    let (omega, lambda, sigma) = solve_weights(y, t_total, &control, &treated, t0, t1);
    let (att, cumulative_lift) = eval_att(y, t_total, &control, &treated, t0, &omega, &lambda);
    let scale = (treated.len() * t1) as f64;
    let total_lift = att * scale;

    // Variance estimation: Algorithm 4 placebo when control.len() > treated.len(), else jackknife.
    let (se_att, se_method, n_replicates) = if control.len() > treated.len() && n_placebo >= 2 {
        let mut rng = SplitMix64(seed ^ 0x5d1d_2026);
        let n0 = control.len();
        let n1 = treated.len();
        let mut idx: Vec<usize> = (0..n0).collect();
        let mut reps = Vec::with_capacity(n_placebo);
        for _ in 0..n_placebo {
            // Partial Fisher-Yates shuffle to pick n1 placebo treated units from control.
            for k in 0..n1 {
                let swap_idx = k + rng.gen_range(n0 - k);
                idx.swap(k, swap_idx);
            }
            let p_tr: Vec<usize> = idx[..n1].iter().map(|&k| control[k]).collect();
            let p_co: Vec<usize> = idx[n1..].iter().map(|&k| control[k]).collect();
            let (pw, pl, _) = solve_weights(y, t_total, &p_co, &p_tr, t0, t1);
            let (p_att, _) = eval_att(y, t_total, &p_co, &p_tr, t0, &pw, &pl);
            if p_att.is_finite() {
                reps.push(p_att);
            }
        }
        let m = reps.len();
        let se = if m >= 2 {
            let mean = reps.iter().sum::<f64>() / m as f64;
            let var = reps.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (m - 1) as f64;
            var.sqrt()
        } else {
            f64::NAN
        };
        (se, "placebo".to_string(), m)
    } else {
        // Leave-one-unit-out jackknife (holding weights fixed per Arkhangelsky et al. Algorithm 3).
        let n_all = control.len() + treated.len();
        let mut reps = Vec::with_capacity(n_all);
        if treated.len() >= 2 {
            for drop_k in 0..treated.len() {
                let sub_tr: Vec<usize> = treated
                    .iter()
                    .enumerate()
                    .filter(|&(idx, _)| idx != drop_k)
                    .map(|(_, &u)| u)
                    .collect();
                let (j_att, _) = eval_att(y, t_total, &control, &sub_tr, t0, &omega, &lambda);
                reps.push(j_att);
            }
        }
        for drop_j in 0..control.len() {
            let sub_co: Vec<usize> = control
                .iter()
                .enumerate()
                .filter(|&(idx, _)| idx != drop_j)
                .map(|(_, &u)| u)
                .collect();
            let mut sub_w: Vec<f64> = omega
                .iter()
                .enumerate()
                .filter(|&(idx, _)| idx != drop_j)
                .map(|(_, &w)| w)
                .collect();
            let ws: f64 = sub_w.iter().sum();
            if ws > 0.0 {
                for w in &mut sub_w {
                    *w /= ws;
                }
                let (j_att, _) = eval_att(y, t_total, &sub_co, &treated, t0, &sub_w, &lambda);
                reps.push(j_att);
            }
        }
        let m = reps.len();
        let se = if m >= 2 {
            let mean = reps.iter().sum::<f64>() / m as f64;
            let var = ((m - 1) as f64 / m as f64)
                * reps.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>();
            var.sqrt()
        } else {
            f64::NAN
        };
        (se, "jackknife".to_string(), m)
    };

    Ok(SdidReadout {
        att,
        total_lift,
        se_att,
        se_total: se_att * scale,
        se_method,
        n_replicates,
        omega,
        lambda,
        cumulative_lift,
        sigma,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_exact_effect_under_two_way_fixed_effects() {
        // Y_{i,t} = alpha_i + beta_t + tau * 1_{i in tr, t >= t0}
        let n_units = 12;
        let t0 = 20;
        let t1 = 10;
        let t_total = t0 + t1;
        let true_tau = 42.5;
        let treated_mask: Vec<bool> = (0..n_units).map(|i| i < 3).collect();

        let mut y = vec![0.0; n_units * t_total];
        for i in 0..n_units {
            let alpha_i = 100.0 + 15.0 * (i as f64);
            for t in 0..t_total {
                let beta_t = 20.0 * (t as f64 * 0.2).sin() + 1.5 * (t as f64);
                let eff = if treated_mask[i] && t >= t0 {
                    true_tau
                } else {
                    0.0
                };
                y[i * t_total + t] = alpha_i + beta_t + eff;
            }
        }
        let res = synthdid_readout(&y, n_units, t_total, &treated_mask, t0, 50, 7).unwrap();
        assert!((res.att - true_tau).abs() < 1e-8, "att={}", res.att);
        assert!((res.total_lift - true_tau * 30.0).abs() < 1e-6);
        assert!((res.omega.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((res.lambda.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(res.omega.iter().all(|&w| w >= -1e-12));
        assert!(res.lambda.iter().all(|&l| l >= -1e-12));
        assert_eq!(res.cumulative_lift.len(), t1);
        assert!((res.cumulative_lift[t1 - 1] - res.total_lift).abs() < 1e-6);
        assert_eq!(res.se_method, "placebo");
    }

    #[test]
    fn placebo_se_is_positive_on_noisy_panel() {
        let n_units = 15;
        let t0 = 30;
        let t1 = 10;
        let t_total = t0 + t1;
        let treated_mask: Vec<bool> = (0..n_units).map(|i| i < 3).collect();
        let mut rng = SplitMix64(123);
        let mut y = vec![0.0; n_units * t_total];
        for i in 0..n_units {
            let level = 500.0 + 30.0 * (i as f64);
            for t in 0..t_total {
                let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                let eff = if treated_mask[i] && t >= t0 {
                    25.0
                } else {
                    0.0
                };
                y[i * t_total + t] = level + 2.0 * (t as f64) + 20.0 * u + eff;
            }
        }
        let res = synthdid_readout(&y, n_units, t_total, &treated_mask, t0, 80, 9).unwrap();
        assert!((res.att - 25.0).abs() < 5.0, "att={}", res.att);
        assert!(res.se_att.is_finite() && res.se_att > 0.0);
        assert_eq!(res.n_replicates, 80);
    }
}

//! Model weights from pointwise elpd: stacking (Yao et al. 2018, eq. 4) and
//! pseudo-BMA with and without the Bayesian bootstrap (Yao et al. 2018,
//! section 3.4). The formulas follow arviz-stats 1.3.3 `compare`
//! (Apache-2.0); the stacking optimiser is Caliper's own.
//!
//! # Stacking
//!
//! Maximise the log score `F(w) = sum_i log sum_k w_k exp(lpd[i, k])` over
//! the simplex (w >= 0, sum w = 1). F is concave, so a point satisfying the
//! KKT conditions is a global maximum:
//!
//! ```text
//! g_k = sum_i exp(lpd[i,k]) / sum_j w_j exp(lpd[i,j])   (the gradient)
//! g_k = n  where w_k > 0,   g_k <= n  where w_k = 0      (since sum_k w_k g_k = n)
//! ```
//!
//! arviz-stats hands the problem to scipy's SLSQP and R loo to `constrOptim`;
//! both stop early (weights off by up to ~1e-6 and ~1e-3 respectively on the
//! oracle fixtures). Caliper warm-starts with multiplicative (EM) updates, then
//! runs an active-set Newton method until the KKT residual
//! `max(|g_k / n - 1| over free k, max(g_k / n - 1, 0) over bound k)` is
//! below `tol`. The solution is therefore checked by its optimality
//! conditions, not by agreement with another optimiser.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::LooError;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StackingOptions {
    /// Multiplicative (EM) iterations before Newton.
    pub em_iters: usize,
    /// Newton iterations at most.
    pub max_iters: usize,
    /// KKT residual to stop at.
    pub tol: f64,
}

impl Default for StackingOptions {
    fn default() -> Self {
        StackingOptions {
            em_iters: 50,
            max_iters: 500,
            tol: 1e-12,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stacking {
    pub weights: Vec<f64>,
    /// `sum_i log sum_k w_k exp(lpd[i, k])` at the weights (higher is better).
    pub log_score: f64,
    /// KKT residual at the weights (see the module docs).
    pub kkt_residual: f64,
    pub iterations: usize,
    pub converged: bool,
}

fn check_matrix(lpd: &[f64], n: usize, k: usize) -> Result<(), LooError> {
    if n.checked_mul(k) != Some(lpd.len()) {
        return Err(LooError::Invalid(format!(
            "lpd has {} values, expected {n} observations x {k} models",
            lpd.len()
        )));
    }
    if k == 0 || n == 0 {
        return Err(LooError::TooFew {
            what: if k == 0 { "models" } else { "observations" },
            min: 1,
            got: 0,
        });
    }
    if let Some(index) = lpd.iter().position(|v| !v.is_finite()) {
        return Err(LooError::NonFinite {
            what: "pointwise elpd",
            index,
            value: lpd[index],
        });
    }
    Ok(())
}

/// Row-shifted likelihoods: `e[i,k] = exp(lpd[i,k] - max_k lpd[i,k])` and the shifts.
fn shifted(lpd: &[f64], n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut e = vec![0.0; n * k];
    let mut m = vec![0.0; n];
    for i in 0..n {
        let row = &lpd[i * k..(i + 1) * k];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        m[i] = mx;
        for j in 0..k {
            e[i * k + j] = (row[j] - mx).exp();
        }
    }
    (e, m)
}

fn mix(e: &[f64], w: &[f64], n: usize, k: usize, s: &mut [f64]) {
    for i in 0..n {
        let row = &e[i * k..(i + 1) * k];
        s[i] = row.iter().zip(w).map(|(a, b)| a * b).sum();
    }
}

fn score(s: &[f64], shift: &[f64]) -> f64 {
    s.iter().zip(shift).map(|(v, m)| v.ln() + m).sum()
}

fn grad(e: &[f64], s: &[f64], n: usize, k: usize, g: &mut [f64]) {
    g.iter_mut().for_each(|v| *v = 0.0);
    for i in 0..n {
        let inv = 1.0 / s[i];
        for j in 0..k {
            g[j] += e[i * k + j] * inv;
        }
    }
}

fn kkt(g: &[f64], w: &[f64], free: &[bool], n: usize) -> f64 {
    let nf = n as f64;
    let mut r: f64 = 0.0;
    for j in 0..g.len() {
        let v = g[j] / nf - 1.0;
        if free[j] && w[j] > 0.0 {
            r = r.max(v.abs());
        } else {
            r = r.max(v.max(0.0));
        }
    }
    r
}

/// Solve `a x = b` for symmetric positive definite `a` (dimension `p`) by
/// Cholesky, adding a ridge if needed.
fn spd_solve(a: &[f64], p: usize, rhs: &[&[f64]]) -> Vec<Vec<f64>> {
    let maxdiag = (0..p).map(|i| a[i * p + i]).fold(0.0, f64::max).max(1e-300);
    let mut ridge = 1e-14 * maxdiag;
    loop {
        let mut l = vec![0.0; p * p];
        let mut ok = true;
        'outer: for i in 0..p {
            for j in 0..=i {
                let mut sum = a[i * p + j] + if i == j { ridge } else { 0.0 };
                for q in 0..j {
                    sum -= l[i * p + q] * l[j * p + q];
                }
                if i == j {
                    if sum.is_nan() || sum <= 0.0 {
                        ok = false;
                        break 'outer;
                    }
                    l[i * p + i] = sum.sqrt();
                } else {
                    l[i * p + j] = sum / l[j * p + j];
                }
            }
        }
        if ok {
            return rhs
                .iter()
                .map(|b| {
                    let mut y = vec![0.0; p];
                    for i in 0..p {
                        let mut s = b[i];
                        for q in 0..i {
                            s -= l[i * p + q] * y[q];
                        }
                        y[i] = s / l[i * p + i];
                    }
                    let mut x = vec![0.0; p];
                    for i in (0..p).rev() {
                        let mut s = y[i];
                        for q in i + 1..p {
                            s -= l[q * p + i] * x[q];
                        }
                        x[i] = s / l[i * p + i];
                    }
                    x
                })
                .collect();
        }
        ridge = if ridge == 0.0 { 1e-300 } else { ridge * 100.0 };
    }
}

/// The stacking log score `sum_i log sum_k w_k exp(lpd[i, k])`.
pub fn stacking_objective(lpd: &[f64], n: usize, k: usize, w: &[f64]) -> Result<f64, LooError> {
    check_matrix(lpd, n, k)?;
    if w.len() != k {
        return Err(LooError::Invalid(format!(
            "{} weights for {k} models",
            w.len()
        )));
    }
    let (e, m) = shifted(lpd, n, k);
    let mut s = vec![0.0; n];
    mix(&e, w, n, k, &mut s);
    Ok(score(&s, &m))
}

/// Stacking weights for pointwise elpds `lpd` (row-major `n × k`: n
/// observations, k models).
pub fn stacking(
    lpd: &[f64],
    n: usize,
    k: usize,
    opts: &StackingOptions,
) -> Result<Stacking, LooError> {
    check_matrix(lpd, n, k)?;
    let (e, m) = shifted(lpd, n, k);
    let nf = n as f64;
    let mut w = vec![1.0 / k as f64; k];
    let mut s = vec![0.0; n];
    let mut g = vec![0.0; k];
    if k == 1 {
        mix(&e, &w, n, k, &mut s);
        return Ok(Stacking {
            weights: w,
            log_score: score(&s, &m),
            kkt_residual: 0.0,
            iterations: 0,
            converged: true,
        });
    }
    // EM warm start: w_k <- w_k g_k / n keeps w on the simplex and never lowers F.
    for _ in 0..opts.em_iters {
        mix(&e, &w, n, k, &mut s);
        grad(&e, &s, n, k, &mut g);
        for j in 0..k {
            w[j] *= g[j] / nf;
        }
        let t: f64 = w.iter().sum();
        w.iter_mut().for_each(|v| *v /= t);
    }
    let mut free: Vec<bool> = w.iter().map(|&v| v > 0.0).collect();
    let mut iterations = 0;
    let mut converged = false;
    let mut s_new = vec![0.0; n];
    let mut stalled = 0;
    while iterations < opts.max_iters {
        iterations += 1;
        mix(&e, &w, n, k, &mut s);
        grad(&e, &s, n, k, &mut g);
        let res = kkt(&g, &w, &free, n);
        if res < opts.tol {
            converged = true;
            break;
        }
        // Free variables are at a stationary point on their face: release the
        // most violating bound variable.
        let free_res = (0..k)
            .filter(|&j| free[j])
            .map(|j| (g[j] / nf - 1.0).abs())
            .fold(0.0, f64::max);
        if free_res < opts.tol || stalled > 2 {
            let add = (0..k)
                .filter(|&j| !free[j])
                .max_by(|&a, &b| g[a].total_cmp(&g[b]));
            match add {
                Some(j) if g[j] / nf - 1.0 >= opts.tol => {
                    free[j] = true;
                    stalled = 0;
                }
                _ => break,
            }
        }
        let idx: Vec<usize> = (0..k).filter(|&j| free[j]).collect();
        let p = idx.len();
        // H = sum_i e_i e_i^T / s_i^2 on the free set (minus the Hessian of F).
        let mut h = vec![0.0; p * p];
        for i in 0..n {
            let inv2 = 1.0 / (s[i] * s[i]);
            for a in 0..p {
                let ea = e[i * k + idx[a]] * inv2;
                if ea == 0.0 {
                    continue;
                }
                for b in 0..=a {
                    h[a * p + b] += ea * e[i * k + idx[b]];
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                h[b * p + a] = h[a * p + b];
            }
        }
        let gf: Vec<f64> = idx.iter().map(|&j| g[j] / nf).collect();
        let ones = vec![1.0; p];
        // scale H by 1/n with g so the system is O(1)
        let hs: Vec<f64> = h.iter().map(|v| v / nf).collect();
        let sol = spd_solve(&hs, p, &[&gf, &ones]);
        let (u, v) = (&sol[0], &sol[1]);
        let mu = u.iter().sum::<f64>() / v.iter().sum::<f64>();
        let d: Vec<f64> = u.iter().zip(v).map(|(a, b)| a - mu * b).collect();
        // longest feasible step
        let mut amax = f64::INFINITY;
        let mut block = None;
        for a in 0..p {
            if d[a] < 0.0 {
                let r = -w[idx[a]] / d[a];
                if r < amax {
                    amax = r;
                    block = Some(a);
                }
            }
        }
        let f0 = score(&s, &m);
        let slope: f64 = (0..p).map(|a| g[idx[a]] * d[a]).sum();
        let mut alpha = amax.min(1.0);
        let mut wt = w.clone();
        let mut accepted = false;
        for _ in 0..80 {
            for a in 0..p {
                wt[idx[a]] = (w[idx[a]] + alpha * d[a]).max(0.0);
            }
            if alpha == amax
                && let Some(b) = block
            {
                wt[idx[b]] = 0.0;
            }
            let t: f64 = wt.iter().sum();
            wt.iter_mut().for_each(|x| *x /= t);
            mix(&e, &wt, n, k, &mut s_new);
            let f1 = score(&s_new, &m);
            if f1.is_finite() && f1 >= f0 + 1e-4 * alpha * slope.max(0.0) {
                accepted = true;
                break;
            }
            // Near the optimum the gain (~ slope) is below the rounding of F:
            // accept the step if it lowers the KKT residual instead.
            if f1.is_finite() && alpha * slope.abs() <= 1e-12 * (1.0 + f0.abs()) {
                let mut gt = vec![0.0; k];
                grad(&e, &s_new, n, k, &mut gt);
                let ft: Vec<bool> = wt.iter().zip(&free).map(|(&x, &f)| f && x > 0.0).collect();
                if kkt(&gt, &wt, &ft, n) < res {
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if accepted {
            if alpha == amax
                && let Some(b) = block
            {
                free[idx[b]] = false;
            }
            let change = wt
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            stalled = if change < 1e-16 { stalled + 1 } else { 0 };
            w = wt;
        } else {
            stalled += 1;
        }
        for j in 0..k {
            if w[j] == 0.0 {
                free[j] = false;
            }
        }
    }
    mix(&e, &w, n, k, &mut s);
    grad(&e, &s, n, k, &mut g);
    let res = kkt(&g, &w, &free, n);
    Ok(Stacking {
        weights: w,
        log_score: score(&s, &m),
        kkt_residual: res,
        iterations,
        converged: converged || res < opts.tol,
    })
}

/// Pseudo-BMA weights from total elpds: `exp(elpd_k - max) / sum` (Yao et al.
/// 2018, eq. 8 without the bootstrap).
pub fn pseudo_bma(elpd: &[f64]) -> Result<Vec<f64>, LooError> {
    if elpd.is_empty() {
        return Err(LooError::TooFew {
            what: "models",
            min: 1,
            got: 0,
        });
    }
    if let Some(index) = elpd.iter().position(|v| !v.is_finite()) {
        return Err(LooError::NonFinite {
            what: "elpd",
            index,
            value: elpd[index],
        });
    }
    let mx = elpd.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let z: Vec<f64> = elpd.iter().map(|v| (v - mx).exp()).collect();
    let t: f64 = z.iter().sum();
    Ok(z.iter().map(|v| v / t).collect())
}

/// Bayesian-bootstrap draws: `n_boot` rows of Dirichlet(1, ..., 1) weights
/// over `n` observations (normalised standard exponentials from ChaCha8).
pub fn dirichlet_weights(n_boot: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n_boot * n);
    for _ in 0..n_boot {
        let row: Vec<f64> = (0..n).map(|_| -(1.0 - rng.random::<f64>()).ln()).collect();
        let t: f64 = row.iter().sum();
        out.extend(row.iter().map(|v| v / t));
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BbPseudoBma {
    pub weights: Vec<f64>,
    /// Bootstrap sd of each model's `n * sum_i b_i lpd[i, k]` (arviz's `se`
    /// column for this method; `ddof = 0`).
    pub se: Vec<f64>,
    pub n_boot: usize,
}

/// Pseudo-BMA+ (Bayesian-bootstrap pseudo-BMA) with given bootstrap weights
/// `b` (row-major `n_boot × n`, rows summing to 1): for each row,
/// `z_k = n sum_i b_i lpd[i, k]`, weights `softmax(z)`; the result is their
/// mean over rows.
pub fn bb_pseudo_bma_with(
    lpd: &[f64],
    n: usize,
    k: usize,
    b: &[f64],
) -> Result<BbPseudoBma, LooError> {
    check_matrix(lpd, n, k)?;
    if b.is_empty() || !b.len().is_multiple_of(n) {
        return Err(LooError::Invalid(format!(
            "bootstrap weights have {} values, not a multiple of {n} observations",
            b.len()
        )));
    }
    let n_boot = b.len() / n;
    let nf = n as f64;
    let mut wsum = vec![0.0; k];
    let mut zs = vec![0.0; n_boot * k];
    for r in 0..n_boot {
        let br = &b[r * n..(r + 1) * n];
        let z = &mut zs[r * k..(r + 1) * k];
        for i in 0..n {
            let bi = br[i];
            for j in 0..k {
                z[j] += bi * lpd[i * k + j] * nf;
            }
        }
        let mx = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let u: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let t: f64 = u.iter().sum();
        for j in 0..k {
            wsum[j] += u[j] / t;
        }
    }
    let rb = n_boot as f64;
    let se = (0..k)
        .map(|j| {
            let mean = (0..n_boot).map(|r| zs[r * k + j]).sum::<f64>() / rb;
            let ss: f64 = (0..n_boot)
                .map(|r| (zs[r * k + j] - mean) * (zs[r * k + j] - mean))
                .sum();
            (ss / rb).sqrt()
        })
        .collect();
    Ok(BbPseudoBma {
        weights: wsum.iter().map(|v| v / rb).collect(),
        se,
        n_boot,
    })
}

/// Pseudo-BMA+ with Caliper's own reproducible bootstrap draws.
pub fn bb_pseudo_bma(
    lpd: &[f64],
    n: usize,
    k: usize,
    n_boot: usize,
    seed: u64,
) -> Result<BbPseudoBma, LooError> {
    check_matrix(lpd, n, k)?;
    if n_boot == 0 {
        return Err(LooError::TooFew {
            what: "bootstrap draws",
            min: 1,
            got: 0,
        });
    }
    bb_pseudo_bma_with(lpd, n, k, &dirichlet_weights(n_boot, n, seed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn matrix(n: usize, k: usize, seed: u64) -> Vec<f64> {
        let mut u = lcg(seed);
        let mut out = vec![0.0; n * k];
        for i in 0..n {
            let base = -1.0 + (u() - 0.5);
            for j in 0..k {
                out[i * k + j] =
                    base + 0.6 * (u() - 0.5) * (1.0 + j as f64 * 0.3) - 0.01 * j as f64;
            }
        }
        out
    }

    #[test]
    fn kkt_holds_and_beats_em() {
        for seed in 0..20 {
            let (n, k) = (150, 5);
            let lpd = matrix(n, k, seed);
            let st = stacking(&lpd, n, k, &StackingOptions::default()).unwrap();
            assert!(st.converged, "seed {seed}: kkt {}", st.kkt_residual);
            assert!(st.kkt_residual < 1e-12);
            let s: f64 = st.weights.iter().sum();
            assert!((s - 1.0).abs() < 1e-14);
            assert!(st.weights.iter().all(|&w| w >= 0.0));
            // a long EM run never beats it
            let em = StackingOptions {
                em_iters: 20_000,
                max_iters: 0,
                tol: 0.0,
            };
            let e = stacking(&lpd, n, k, &em).unwrap();
            assert!(
                st.log_score >= e.log_score - 1e-10,
                "{} {}",
                st.log_score,
                e.log_score
            );
        }
    }

    #[test]
    fn dominant_model_gets_all_weight() {
        let (n, k) = (50, 3);
        let mut lpd = matrix(n, k, 3);
        for i in 0..n {
            lpd[i * k] += 2.0; // model 0 better everywhere
        }
        let st = stacking(&lpd, n, k, &StackingOptions::default()).unwrap();
        assert_eq!(st.weights[0], 1.0);
        assert_eq!(st.weights[1], 0.0);
        assert!(st.converged);
    }

    #[test]
    fn complementary_models_share_weight() {
        // model 0 predicts the first half well, model 1 the second half
        let n = 100;
        let mut lpd = vec![0.0; n * 2];
        for i in 0..n {
            let (a, b) = if i < n / 2 {
                (-1.0, -3.0)
            } else {
                (-3.0, -1.0)
            };
            lpd[i * 2] = a;
            lpd[i * 2 + 1] = b;
        }
        let st = stacking(&lpd, n, 2, &StackingOptions::default()).unwrap();
        assert!((st.weights[0] - 0.5).abs() < 1e-12);
        // pseudo-BMA sees equal totals too
        let tot: Vec<f64> = (0..2)
            .map(|j| (0..n).map(|i| lpd[i * 2 + j]).sum())
            .collect();
        let pb = pseudo_bma(&tot).unwrap();
        assert!((pb[0] - 0.5).abs() < 1e-15);
    }

    #[test]
    fn identical_models_converge() {
        let (n, k) = (80, 3);
        let base = matrix(n, k, 9);
        let mut lpd = base.clone();
        for i in 0..n {
            lpd[i * k + 2] = lpd[i * k + 1];
        }
        let st = stacking(&lpd, n, k, &StackingOptions::default()).unwrap();
        assert!(st.converged, "{}", st.kkt_residual);
    }

    #[test]
    fn single_model() {
        let st = stacking(&[-1.0, -2.0], 2, 1, &StackingOptions::default()).unwrap();
        assert_eq!(st.weights, vec![1.0]);
        assert!((st.log_score + 3.0).abs() < 1e-15);
    }

    #[test]
    fn pseudo_bma_and_bootstrap() {
        let w = pseudo_bma(&[-10.0, -11.0]).unwrap();
        assert!((w[0] - 1.0 / (1.0 + (-1f64).exp())).abs() < 1e-15);
        let b = dirichlet_weights(10, 4, 1);
        for r in 0..10 {
            let s: f64 = b[r * 4..(r + 1) * 4].iter().sum();
            assert!((s - 1.0).abs() < 1e-14);
        }
        assert_eq!(b, dirichlet_weights(10, 4, 1));
        assert_ne!(b, dirichlet_weights(10, 4, 2));
        let (n, k) = (60, 3);
        let lpd = matrix(n, k, 4);
        let bb = bb_pseudo_bma(&lpd, n, k, 500, 7).unwrap();
        let s: f64 = bb.weights.iter().sum();
        assert!((s - 1.0).abs() < 1e-12);
        // uniform bootstrap weights reproduce plain pseudo-BMA
        let uni = vec![1.0 / n as f64; n];
        let bb1 = bb_pseudo_bma_with(&lpd, n, k, &uni).unwrap();
        let tot: Vec<f64> = (0..k)
            .map(|j| (0..n).map(|i| lpd[i * k + j]).sum())
            .collect();
        let pb = pseudo_bma(&tot).unwrap();
        for j in 0..k {
            assert!((bb1.weights[j] - pb[j]).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_bad_input() {
        assert!(stacking(&[0.0; 5], 2, 3, &StackingOptions::default()).is_err());
        assert!(stacking(&[0.0, f64::NAN], 1, 2, &StackingOptions::default()).is_err());
        assert!(pseudo_bma(&[]).is_err());
        assert!(bb_pseudo_bma_with(&[0.0; 4], 2, 2, &[0.5; 3]).is_err());
    }
}

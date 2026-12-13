//! Ridge regression with coefficient limits, with glmnet's semantics
//! (`glmnet(x, y, family = "gaussian", alpha = 0, lambda, lower.limits,
//! upper.limits, intercept)`, `standardize = TRUE`), as Robyn calls it.
//!
//! Clean-room: written from Friedman, Hastie and Tibshirani (2010),
//! "Regularization Paths for Generalized Linear Models via Coordinate
//! Descent", J. Stat. Software 33(1), and glmnet's documentation. glmnet's
//! source (GPL-2) was not read or copied; glmnet 5.1 was used only as a
//! black-box oracle (DECISIONS D151).
//!
//! The problem, in glmnet's documented terms:
//!
//! * columns are standardised to unit population variance (`xs`, centred
//!   when there is an intercept); the response is scaled by `ys` (its
//!   population sd with an intercept, its root mean square without), and the
//!   penalty applies to the standardised coefficients, so on the original
//!   scale the ridge penalty is `lambda / ys`:
//!   `min 1/(2n) |y - b0 - X b|^2 + lambda / (2 ys) sum (xs_j b_j)^2`;
//! * limits apply to the coefficients on the original scale;
//! * the intercept is not penalised.
//!
//! Two solvers:
//!
//! * [`Solver::Glmnet`] reproduces glmnet's iterates, so it matches what
//!   Robyn gets, convergence error included: cyclic coordinate descent from
//!   zero, a full pass followed by passes over the active set (variables in
//!   the order they first moved) until the largest weighted squared change
//!   `v_j (delta b_j)^2` is below `thresh` (glmnet's default 1e-7, relative
//!   to the null deviance, which standardisation makes 1), then another full
//!   pass, until a full pass converges. On ill-conditioned designs this stops
//!   far from the optimum (coefficients off by tens of percent), which is why
//!   matching Robyn needs glmnet's iterates and not just the optimum.
//! * [`Solver::Exact`] finds the exact minimiser (coordinate descent, then an
//!   active-set solve of the KKT conditions).

use crate::error::{Result, ScreenError};
use crate::rmath;
use serde::{Deserialize, Serialize};

/// Ridge solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Solver {
    /// glmnet's iterates and stopping rule (default `thresh = 1e-7`,
    /// `maxit = 100000` passes): what Robyn computes.
    Glmnet { thresh: f64, maxit: usize },
    /// The exact minimiser: coordinate descent (relative change below 1e-15,
    /// at most 2000 passes) to find which limits bind, then an active-set
    /// solve of the KKT conditions (Cholesky with compensated refinement).
    Exact,
}

impl Default for Solver {
    fn default() -> Self {
        Solver::Glmnet {
            thresh: 1e-7,
            maxit: 100_000,
        }
    }
}

/// A ridge fit on the original scale.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeFit {
    pub intercept: f64,
    pub coefs: Vec<f64>,
    /// Coordinate passes used.
    pub passes: usize,
}

impl RidgeFit {
    /// `b0 + X b` for a row-major matrix.
    pub fn predict(&self, x: &[f64], n: usize) -> Vec<f64> {
        let p = self.coefs.len();
        (0..n)
            .map(|i| {
                let row = &x[i * p..(i + 1) * p];
                self.intercept + rmath::sum(row.iter().zip(&self.coefs).map(|(a, b)| a * b))
            })
            .collect()
    }
}

/// Fit the ridge on `x` (row-major, `n` rows, `p` columns).
#[allow(clippy::too_many_arguments)]
pub fn fit(
    x: &[f64],
    n: usize,
    y: &[f64],
    lambda: f64,
    lower: &[f64],
    upper: &[f64],
    intercept: bool,
    solver: Solver,
) -> Result<RidgeFit> {
    let p = lower.len();
    if x.len() != n * p || y.len() != n || upper.len() != p {
        return Err(ScreenError::Input("ridge: dimension mismatch".into()));
    }
    if n == 0 {
        return Err(ScreenError::Input("ridge: no rows".into()));
    }
    let nf = n as f64;
    // Standardisation.
    let mut xm = vec![0.0; p];
    let mut xs = vec![0.0; p];
    let mut col = vec![0.0; n];
    for j in 0..p {
        for i in 0..n {
            col[i] = x[i * p + j];
        }
        let m = rmath::mean(&col);
        xs[j] = (rmath::sum(col.iter().map(|v| (v - m) * (v - m))) / nf).sqrt();
        if intercept {
            xm[j] = m;
        }
    }
    let ym = if intercept { rmath::mean(y) } else { 0.0 };
    let ys = if intercept {
        rmath::sd_pop(y)
    } else {
        (rmath::sum(y.iter().map(|v| v * v)) / nf).sqrt()
    };
    if !ys.is_finite() || ys <= 0.0 {
        // A constant response: every coefficient is 0 and the intercept its mean.
        return Ok(RidgeFit {
            intercept: ym,
            coefs: vec![0.0; p],
            passes: 0,
        });
    }
    let active: Vec<bool> = xs.iter().map(|&s| s > 0.0 && s.is_finite()).collect();
    // Standardised design z and response r, column-major for the updates.
    let mut z = vec![0.0; n * p];
    for j in 0..p {
        if !active[j] {
            continue;
        }
        for i in 0..n {
            z[j * n + i] = (x[i * p + j] - xm[j]) / xs[j];
        }
    }
    let yy: Vec<f64> = y.iter().map(|v| (v - ym) / ys).collect();
    // Covariance updates: G = z'z / n, c = z'y / n, q = G b.
    let mut gram = vec![0.0; p * p];
    let mut c = vec![0.0; p];
    for j in 0..p {
        if !active[j] {
            continue;
        }
        let zj = &z[j * n..(j + 1) * n];
        c[j] = rmath::sum(zj.iter().zip(&yy).map(|(a, b)| a * b)) / nf;
        for k in 0..=j {
            if !active[k] {
                continue;
            }
            let zk = &z[k * n..(k + 1) * n];
            let g = rmath::sum(zj.iter().zip(zk).map(|(a, b)| a * b)) / nf;
            gram[j * p + k] = g;
            gram[k * p + j] = g;
        }
    }
    let v: Vec<f64> = (0..p).map(|j| gram[j * p + j]).collect();
    let pen = lambda / ys;
    let lo: Vec<f64> = (0..p).map(|j| lower[j] * xs[j] / ys).collect();
    let hi: Vec<f64> = (0..p).map(|j| upper[j] * xs[j] / ys).collect();
    let mut b = vec![0.0; p];
    let mut q = vec![0.0; p];
    let mut order: Vec<usize> = Vec::with_capacity(p);
    let mut entered = vec![false; p];
    let (thresh, maxit) = match solver {
        Solver::Glmnet { thresh, maxit } => (thresh, maxit),
        Solver::Exact => (0.0, EXACT_CD_PASSES),
    };
    let mut passes = 0usize;
    let mut update = |j: usize, b: &mut [f64], q: &mut [f64], order: &mut Vec<usize>| -> f64 {
        let old = b[j];
        let u = c[j] - q[j] + v[j] * old;
        let new = (u / (v[j] + pen)).max(lo[j]).min(hi[j]);
        let d = new - old;
        if d != 0.0 {
            if !entered[j] {
                entered[j] = true;
                order.push(j);
            }
            b[j] = new;
            for k in 0..p {
                q[k] += d * gram[k * p + j];
            }
        }
        v[j] * d * d
    };
    let converged = |dlx: f64, b: &[f64]| -> bool {
        match solver {
            Solver::Glmnet { .. } => dlx < thresh,
            Solver::Exact => {
                let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-300);
                dlx.sqrt() <= 1e-15 * scale || dlx == 0.0
            }
        }
    };
    let exact = matches!(solver, Solver::Exact);
    'outer: loop {
        passes += 1;
        if passes > maxit {
            if exact {
                break; // the active-set step below finishes the job
            }
            return Err(ScreenError::NoConvergence(maxit));
        }
        let mut dlx = 0.0f64;
        for (j, _) in active.iter().enumerate().filter(|(_, a)| **a) {
            dlx = dlx.max(update(j, &mut b, &mut q, &mut order));
        }
        if converged(dlx, &b) {
            break;
        }
        loop {
            passes += 1;
            if passes > maxit {
                if exact {
                    break 'outer;
                }
                return Err(ScreenError::NoConvergence(maxit));
            }
            let mut dlx = 0.0f64;
            for idx in 0..order.len() {
                let j = order[idx];
                dlx = dlx.max(update(j, &mut b, &mut q, &mut order));
            }
            if converged(dlx, &b) {
                break;
            }
        }
    }
    let _ = thresh;
    if exact {
        // Finish on the KKT conditions: coordinate descent crawls on
        // ill-conditioned designs, an active-set solve doesn't.
        let idx: Vec<usize> = (0..p).filter(|&j| active[j]).collect();
        let m = idx.len();
        let mut h = vec![0.0; m * m];
        for (a, &j) in idx.iter().enumerate() {
            for (bb, &k) in idx.iter().enumerate() {
                h[a * m + bb] = gram[j * p + k] + if a == bb { pen } else { 0.0 };
            }
        }
        let cc: Vec<f64> = idx.iter().map(|&j| c[j]).collect();
        let l: Vec<f64> = idx.iter().map(|&j| lo[j]).collect();
        let u: Vec<f64> = idx.iter().map(|&j| hi[j]).collect();
        let x0: Vec<f64> = idx.iter().map(|&j| b[j]).collect();
        let sol = box_qp(&h, &cc, &l, &u, &x0)?;
        for (a, &j) in idx.iter().enumerate() {
            b[j] = sol[a];
        }
    }
    let coefs: Vec<f64> = (0..p)
        .map(|j| if active[j] { b[j] * ys / xs[j] } else { 0.0 })
        .collect();
    let b0 = if intercept {
        ym - rmath::sum((0..p).map(|j| xm[j] * coefs[j]))
    } else {
        0.0
    };
    Ok(RidgeFit {
        intercept: b0,
        coefs,
        passes,
    })
}

/// Coordinate-descent passes the exact solver makes before its active-set
/// step (which is exact whatever the starting point; the passes only give it
/// a good first guess of which limits bind).
const EXACT_CD_PASSES: usize = 2_000;

/// `x' y` with a compensated (twice-the-working-precision) sum: Ogita, Rump
/// and Oishi (2005), "Accurate sum and dot product", Algorithm Dot2.
fn dot2(x: &[f64], y: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for (&a, &b) in x.iter().zip(y) {
        let p = a * b;
        let pe = a.mul_add(b, -p);
        let t = s + p;
        let z = t - s;
        let se = (s - (t - z)) + (p - z);
        s = t;
        c += se + pe;
    }
    s + c
}

/// Solve `A x = r` for symmetric positive definite `A` (`m x m`, row-major)
/// by Cholesky, then refine twice with compensated residuals.
fn spd_solve(a: &[f64], m: usize, r: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            let s = a[i * m + j] - dot2(&l[i * m..i * m + j], &l[j * m..j * m + j]);
            if i == j {
                if s.is_nan() || s <= 0.0 {
                    return None;
                }
                l[i * m + i] = s.sqrt();
            } else {
                l[i * m + j] = s / l[j * m + j];
            }
        }
    }
    let solve = |rhs: &[f64]| -> Vec<f64> {
        let mut z = vec![0.0; m];
        for i in 0..m {
            z[i] = (rhs[i] - dot2(&l[i * m..i * m + i], &z[..i])) / l[i * m + i];
        }
        let mut x = vec![0.0; m];
        for i in (0..m).rev() {
            let mut s = z[i];
            for k in i + 1..m {
                s -= l[k * m + i] * x[k];
            }
            x[i] = s / l[i * m + i];
        }
        x
    };
    let mut x = solve(r);
    for _ in 0..3 {
        let res: Vec<f64> = (0..m)
            .map(|i| {
                let ax = dot2(&a[i * m..(i + 1) * m], &x);
                r[i] - ax
            })
            .collect();
        let dx = solve(&res);
        for i in 0..m {
            x[i] += dx[i];
        }
    }
    Some(x)
}

/// Primal active-set method for `min 1/2 x'Hx - c'x` subject to
/// `lo <= x <= hi`, `H` positive definite (Nocedal and Wright, "Numerical
/// Optimization", 2nd ed., section 16.5), started from `x0` (clamped).
fn box_qp(h: &[f64], c: &[f64], lo: &[f64], hi: &[f64], x0: &[f64]) -> Result<Vec<f64>> {
    let m = c.len();
    let mut x: Vec<f64> = (0..m).map(|i| x0[i].max(lo[i]).min(hi[i])).collect();
    // Working set: variables held at a limit.
    let mut fixed: Vec<bool> = (0..m).map(|i| x[i] == lo[i] || x[i] == hi[i]).collect();
    for _ in 0..(50 * m + 100) {
        let free: Vec<usize> = (0..m).filter(|&i| !fixed[i]).collect();
        let k = free.len();
        let mut target = x.clone();
        if k > 0 {
            let mut a = vec![0.0; k * k];
            let mut r = vec![0.0; k];
            for (ai, &i) in free.iter().enumerate() {
                for (bi, &j) in free.iter().enumerate() {
                    a[ai * k + bi] = h[i * m + j];
                }
                let fx: Vec<f64> = (0..m).map(|j| if fixed[j] { x[j] } else { 0.0 }).collect();
                r[ai] = c[i] - dot2(&h[i * m..(i + 1) * m], &fx);
            }
            let sol = spd_solve(&a, k, &r)
                .ok_or_else(|| ScreenError::Input("ridge: singular system".into()))?;
            for (ai, &i) in free.iter().enumerate() {
                target[i] = sol[ai];
            }
        }
        // Step towards the target until a limit blocks.
        let mut step = 1.0f64;
        let mut block = None;
        for &i in &free {
            let d = target[i] - x[i];
            let room = if d > 0.0 {
                hi[i] - x[i]
            } else if d < 0.0 {
                lo[i] - x[i]
            } else {
                continue;
            };
            let t = room / d;
            if t < step {
                step = t.max(0.0);
                block = Some((i, d > 0.0));
            }
        }
        for &i in &free {
            x[i] += step * (target[i] - x[i]);
        }
        if let Some((i, up)) = block {
            x[i] = if up { hi[i] } else { lo[i] };
            fixed[i] = true;
            continue;
        }
        // At the working-set optimum: release the limit whose multiplier has
        // the wrong sign the most.
        let scale = c.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-300);
        let mut worst = 1e-14 * scale;
        let mut release = None;
        for i in 0..m {
            if !fixed[i] || lo[i] == hi[i] {
                continue;
            }
            let g = dot2(&h[i * m..(i + 1) * m], &x) - c[i];
            let viol = if x[i] == lo[i] { -g } else { g };
            if viol > worst {
                worst = viol;
                release = Some(i);
            }
        }
        match release {
            Some(i) => fixed[i] = false,
            None => return Ok(x),
        }
    }
    Err(ScreenError::NoConvergence(50 * m + 100))
}

/// Robyn's `lambda_seq` (`R/model.R`): 100 log-spaced values from
/// `lambda_max = max |colSums(scale(x) * y)| / (0.001 n)` down to
/// `lambda_max * lambda_min_ratio`, `x` row-major over every row of the
/// modelling data (not only the window), constant columns zeroed.
pub fn lambda_seq(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    seq_len: usize,
    ratio: f64,
) -> Vec<f64> {
    let mut best = 0.0f64;
    let mut col = vec![0.0; n];
    for j in 0..p {
        for i in 0..n {
            col[i] = x[i * p + j];
        }
        let m = rmath::mean(&col);
        let sd = rmath::sd_pop(&col);
        let s = if sd == 0.0 || !sd.is_finite() {
            0.0
        } else {
            rmath::sum((0..n).map(|i| (col[i] - m) / sd * y[i]))
        };
        best = best.max(s.abs());
    }
    let lmax = best / (0.001 * n as f64);
    let logs = rmath::seq_len_out(lmax.ln(), (lmax * ratio).ln(), seq_len);
    logs.into_iter().map(f64::exp).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problem() -> (Vec<f64>, usize, Vec<f64>) {
        // 6 x 2 design
        let x = vec![1.0, 2.0, 2.0, 1.0, 3.0, 5.0, 4.0, 3.0, 5.0, 8.0, 6.0, 4.0];
        let y = vec![3.0, 4.0, 9.0, 8.0, 14.0, 11.0];
        (x, 6, y)
    }

    #[test]
    fn exact_matches_normal_equations() {
        let (x, n, y) = problem();
        let lam = 0.3;
        let f = fit(
            &x,
            n,
            &y,
            lam,
            &[f64::NEG_INFINITY; 2],
            &[f64::INFINITY; 2],
            true,
            Solver::Exact,
        )
        .unwrap();
        // closed form on the standardised scale with penalty lambda / ys
        let p = 2;
        let mean = |j: usize| (0..n).map(|i| x[i * p + j]).sum::<f64>() / n as f64;
        let xm = [mean(0), mean(1)];
        let sd = |j: usize| {
            ((0..n).map(|i| (x[i * p + j] - xm[j]).powi(2)).sum::<f64>() / n as f64).sqrt()
        };
        let xs = [sd(0), sd(1)];
        let ym = y.iter().sum::<f64>() / n as f64;
        let ys = (y.iter().map(|v| (v - ym).powi(2)).sum::<f64>() / n as f64).sqrt();
        let z = |i: usize, j: usize| (x[i * p + j] - xm[j]) / xs[j];
        let g = |a: usize, b: usize| (0..n).map(|i| z(i, a) * z(i, b)).sum::<f64>() / n as f64;
        let c = |a: usize| (0..n).map(|i| z(i, a) * (y[i] - ym)).sum::<f64>() / n as f64;
        let pen = lam / ys;
        let (a11, a12, a22) = (g(0, 0) + pen, g(0, 1), g(1, 1) + pen);
        let det = a11 * a22 - a12 * a12;
        let b1 = (a22 * c(0) - a12 * c(1)) / det;
        let b2 = (a11 * c(1) - a12 * c(0)) / det;
        assert!((f.coefs[0] - b1 / xs[0]).abs() < 1e-12);
        assert!((f.coefs[1] - b2 / xs[1]).abs() < 1e-12);
    }

    #[test]
    fn limits_hold_on_the_original_scale() {
        let (x, n, y) = problem();
        let f = fit(
            &x,
            n,
            &y,
            0.01,
            &[0.0, 0.0],
            &[0.5, f64::INFINITY],
            true,
            Solver::Exact,
        )
        .unwrap();
        assert!(f.coefs[0] <= 0.5 + 1e-15);
        assert!(f.coefs[1] >= 0.0);
    }
}

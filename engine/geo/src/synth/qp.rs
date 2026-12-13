// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! The synthetic control weights: least squares on the simplex.
//!
//! augsynth's `synth_qp` minimises `||Z0 w - z1||^2` over weights that are at least
//! zero and sum to one, with OSQP (an ADMM solver, `eps_abs = eps_rel = 1e-8`). This
//! module solves the same problem exactly, with a primal active-set method in Gram
//! form (`H = Z0' Z0`, `c = Z0' z1`): on the current support it solves the equality
//! constrained problem by Cholesky, steps back to feasibility when a weight would go
//! negative, and frees the bound weight whose multiplier is most negative, until the
//! KKT conditions hold. When `Z0` has full column rank the solution is unique and
//! OSQP converges to it; Caliper's answer is the exact one (DECISIONS D433).

use super::linalg::{chol_solve, cholesky};

/// The weights minimising `1/2 w'Hw - c'w` subject to `w >= 0` and `sum(w) = 1`.
/// `h` is the `n x n` Gram matrix (row-major), `c` the cross products. `warm`, if
/// given, is a support to try first (for refits of nearby problems).
pub fn simplex_qp(h: &[f64], c: &[f64], n: usize, warm: Option<&[bool]>) -> Vec<f64> {
    assert_eq!(h.len(), n * n);
    assert_eq!(c.len(), n);
    if n == 1 {
        return vec![1.0];
    }
    let hscale = (0..n).map(|i| h[i * n + i].abs()).fold(0.0, f64::max);
    let cscale = c.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let tol = 1e-12 * (hscale + cscale).max(f64::MIN_POSITIVE);

    let mut free = vec![false; n];
    let mut w = vec![0.0; n];
    let mut started = false;
    if let Some(ws) = warm
        && ws.len() == n
        && ws.iter().any(|&b| b)
    {
        let z = eqp(h, c, n, ws);
        if let Some(z) = z
            && (0..n).all(|i| !ws[i] || z[i] > 0.0)
        {
            w = z;
            free.copy_from_slice(ws);
            started = true;
        }
    }
    if !started {
        // the best vertex
        let mut k = 0;
        let mut best = f64::INFINITY;
        for i in 0..n {
            let v = 0.5 * h[i * n + i] - c[i];
            if v < best {
                best = v;
                k = i;
            }
        }
        w[k] = 1.0;
        free[k] = true;
    }
    let mut last_removed: Option<usize> = None;
    let max_iter = 50 * n + 200;
    for _ in 0..max_iter {
        let z = match eqp(h, c, n, &free) {
            Some(z) => z,
            None => break,
        };
        let feasible = (0..n).all(|i| !free[i] || z[i] >= 0.0);
        if feasible {
            w = z;
            // multipliers of the bounds: mu_i = g_i - nu, nu the free gradient mean
            let g = grad(h, c, &w, n);
            let nf = free.iter().filter(|&&b| b).count() as f64;
            let nu = (0..n).filter(|&i| free[i]).map(|i| g[i]).sum::<f64>() / nf;
            let mut j = None;
            let mut most = -tol;
            for i in 0..n {
                if !free[i] {
                    let mu = g[i] - nu;
                    if mu < most && Some(i) != last_removed {
                        most = mu;
                        j = Some(i);
                    }
                }
            }
            match j {
                Some(j) => {
                    free[j] = true;
                    last_removed = None;
                }
                None => break,
            }
        } else {
            // step from w towards z until the first free weight hits zero
            let mut alpha = 1.0;
            for i in 0..n {
                if free[i] && z[i] < 0.0 {
                    let a = w[i] / (w[i] - z[i]);
                    if a < alpha {
                        alpha = a;
                    }
                }
            }
            for i in 0..n {
                if free[i] {
                    w[i] += alpha * (z[i] - w[i]);
                }
            }
            let mut removed = false;
            for i in 0..n {
                if free[i] && (w[i] <= 0.0 || (z[i] < 0.0 && w[i] <= 1e-15)) {
                    free[i] = false;
                    w[i] = 0.0;
                    last_removed = Some(i);
                    removed = true;
                }
            }
            if !removed {
                // the blocking weight lands a rounding error above zero
                let mut k = None;
                let mut best = f64::INFINITY;
                for i in 0..n {
                    if free[i] && z[i] < 0.0 {
                        let a = w[i] / (w[i] - z[i]).max(f64::MIN_POSITIVE);
                        if a < best {
                            best = a;
                            k = Some(i);
                        }
                    }
                }
                if let Some(k) = k {
                    free[k] = false;
                    w[k] = 0.0;
                    last_removed = Some(k);
                }
            }
            if !free.iter().any(|&b| b) {
                // can't happen with exact arithmetic; restart from the best vertex
                let k = (0..n)
                    .min_by(|&a, &b| {
                        (0.5 * h[a * n + a] - c[a])
                            .partial_cmp(&(0.5 * h[b * n + b] - c[b]))
                            .unwrap()
                    })
                    .unwrap();
                w = vec![0.0; n];
                w[k] = 1.0;
                free[k] = true;
            }
            // renormalise the rounding drift of the steps
            let s: f64 = w.iter().sum();
            if s > 0.0 {
                for v in w.iter_mut() {
                    *v /= s;
                }
            }
        }
    }
    w
}

fn grad(h: &[f64], c: &[f64], w: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let row = &h[i * n..(i + 1) * n];
            row.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() - c[i]
        })
        .collect()
}

/// The equality-constrained minimiser on the support `free` (zeros elsewhere):
/// `w_F = H_F^-1 (c_F + nu 1)` with `nu` making the weights sum to one. A tiny
/// diagonal jitter is added only if `H_F` is singular to working precision.
fn eqp(h: &[f64], c: &[f64], n: usize, free: &[bool]) -> Option<Vec<f64>> {
    let idx: Vec<usize> = (0..n).filter(|&i| free[i]).collect();
    let k = idx.len();
    if k == 0 {
        return None;
    }
    let mut hf = vec![0.0; k * k];
    for (a, &i) in idx.iter().enumerate() {
        for (b, &j) in idx.iter().enumerate() {
            hf[a * k + b] = h[i * n + j];
        }
    }
    let cf: Vec<f64> = idx.iter().map(|&i| c[i]).collect();
    let trace: f64 = (0..k).map(|a| hf[a * k + a]).sum::<f64>() / k as f64;
    let mut jitter = 0.0;
    let l = loop {
        if let Some(l) = cholesky(&hf, k) {
            break l;
        }
        jitter = if jitter == 0.0 {
            1e-13 * trace.max(f64::MIN_POSITIVE)
        } else {
            jitter * 10.0
        };
        if jitter > 1e-4 * trace.max(f64::MIN_POSITIVE) {
            return None;
        }
        for a in 0..k {
            hf[a * k + a] = h[idx[a] * n + idx[a]] + jitter;
        }
    };
    let a = chol_solve(&l, k, &cf);
    let b = chol_solve(&l, k, &vec![1.0; k]);
    let sa: f64 = a.iter().sum();
    let sb: f64 = b.iter().sum();
    let nu = (1.0 - sa) / sb;
    let mut z = vec![0.0; n];
    for (t, &i) in idx.iter().enumerate() {
        z[i] = a[t] + nu * b[t];
    }
    Some(z)
}

/// The KKT residual of `w` for the problem of [`simplex_qp`]: the largest violation
/// among negative weights, the sum constraint, negative bound multipliers and
/// unequal gradients on the support, relative to the gradient's scale.
pub fn kkt_residual(h: &[f64], c: &[f64], w: &[f64], n: usize) -> f64 {
    let g = grad(h, c, w, n);
    let scale = g.iter().map(|v| v.abs()).fold(1e-300, f64::max);
    let support: Vec<usize> = (0..n).filter(|&i| w[i] > 0.0).collect();
    let nu = support.iter().map(|&i| g[i]).sum::<f64>() / support.len().max(1) as f64;
    let mut r: f64 = (w.iter().sum::<f64>() - 1.0).abs();
    for i in 0..n {
        r = r.max((-w[i]).max(0.0));
        if w[i] > 0.0 {
            r = r.max((g[i] - nu).abs() / scale);
        } else {
            r = r.max((nu - g[i]).max(0.0) / scale);
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::stream;
    use crate::synth::linalg::gram_rows;
    use rand::Rng;

    fn problem(seed: u64, n: usize, t: usize) -> (Vec<f64>, Vec<f64>) {
        let mut r = stream(seed, &[99]);
        // donors x times, target a noisy mix of a few donors
        let x: Vec<f64> = (0..n * t).map(|_| r.random::<f64>() * 10.0 + 5.0).collect();
        let z1: Vec<f64> = (0..t)
            .map(|j| 0.5 * x[j] + 0.3 * x[t + j] + 0.2 * x[2 * t + j] + r.random::<f64>())
            .collect();
        let h = gram_rows(&x, n, t);
        let c: Vec<f64> = (0..n)
            .map(|a| (0..t).map(|j| x[a * t + j] * z1[j]).sum())
            .collect();
        (h, c)
    }

    #[test]
    fn satisfies_kkt_on_random_problems() {
        for seed in 0..40 {
            let (n, t) = (5 + (seed as usize % 30), 40 + seed as usize);
            let (h, c) = problem(seed, n, t);
            let w = simplex_qp(&h, &c, n, None);
            assert!(kkt_residual(&h, &c, &w, n) < 1e-10, "seed {seed}");
            assert!(w.iter().all(|&v| v >= 0.0));
        }
    }

    #[test]
    fn warm_start_gives_the_same_answer() {
        let (h, c) = problem(7, 20, 60);
        let w = simplex_qp(&h, &c, 20, None);
        let support: Vec<bool> = w.iter().map(|&v| v > 0.0).collect();
        let w2 = simplex_qp(&h, &c, 20, Some(&support));
        for (a, b) in w.iter().zip(&w2) {
            assert!((a - b).abs() < 1e-12);
        }
        let wrong = vec![true; 20];
        let w3 = simplex_qp(&h, &c, 20, Some(&wrong));
        for (a, b) in w.iter().zip(&w3) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn target_inside_the_hull_is_matched_exactly() {
        // z1 = 0.25 x0 + 0.75 x2: the unique minimiser, objective zero
        let t = 30;
        let mut r = stream(3, &[1]);
        let x: Vec<f64> = (0..4 * t).map(|_| r.random::<f64>()).collect();
        let z1: Vec<f64> = (0..t).map(|j| 0.25 * x[j] + 0.75 * x[2 * t + j]).collect();
        let h = gram_rows(&x, 4, t);
        let c: Vec<f64> = (0..4)
            .map(|a| (0..t).map(|j| x[a * t + j] * z1[j]).sum())
            .collect();
        let w = simplex_qp(&h, &c, 4, None);
        assert!(
            (w[0] - 0.25).abs() < 1e-10 && (w[2] - 0.75).abs() < 1e-10,
            "{w:?}"
        );
    }
}

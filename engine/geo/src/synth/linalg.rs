// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Small dense linear algebra and R numerics for the synthetic control port.
//!
//! Matrices are row-major `Vec<f64>`. The problems are small (donors x donors),
//! so plain Cholesky and cyclic Jacobi are accurate and fast enough.

/// Cholesky factor `L` (lower, row-major) of the symmetric `n x n` matrix `a`, or
/// `None` when a pivot is not positive (the matrix is not positive definite to
/// working precision).
pub fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    debug_assert_eq!(a.len(), n * n);
    let mut l = vec![0.0; n * n];
    let scale = (0..n).map(|i| a[i * n + i].abs()).fold(0.0, f64::max);
    let tiny = scale * 1e-15;
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if d.is_nan() || d <= tiny {
            return None;
        }
        let djj = d.sqrt();
        l[j * n + j] = djj;
        for i in (j + 1)..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / djj;
        }
    }
    Some(l)
}

/// Solve `L L' x = b` with a factor from [`cholesky`].
pub fn chol_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = b.to_vec();
    for i in 0..n {
        let mut s = y[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    y
}

/// Eigenvalues of the symmetric `n x n` matrix `a` by cyclic Jacobi rotations,
/// in no particular order. Accurate to a few ulps of the largest.
pub fn sym_eigenvalues(a: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    for _sweep in 0..100 {
        let mut off = 0.0;
        let mut diag = 0.0;
        for i in 0..n {
            diag += m[i * n + i] * m[i * n + i];
            for j in (i + 1)..n {
                off += m[i * n + j] * m[i * n + j];
            }
        }
        if off <= 1e-32 * diag || off == 0.0 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = m[k * n + p];
                    let akq = m[k * n + q];
                    m[k * n + p] = c * akp - s * akq;
                    m[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = m[p * n + k];
                    let aqk = m[q * n + k];
                    m[p * n + k] = c * apk - s * aqk;
                    m[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|i| m[i * n + i]).collect()
}

/// `X X'` for a row-major `rows x cols` matrix.
pub fn gram_rows(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut g = vec![0.0; rows * rows];
    for a in 0..rows {
        let xa = &x[a * cols..(a + 1) * cols];
        for b in a..rows {
            let xb = &x[b * cols..(b + 1) * cols];
            let s: f64 = xa.iter().zip(xb).map(|(u, v)| u * v).sum();
            g[a * rows + b] = s;
            g[b * rows + a] = s;
        }
    }
    g
}

/// R's `quantile(x, p, type = 7)` (the default), as R computes it.
pub fn quantile7(x: &[f64], p: f64) -> f64 {
    let n = x.len();
    if n == 0 || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let index = 1.0 + (n as f64 - 1.0) * p;
    let lo = index.floor();
    let hi = index.ceil();
    let qs = s[lo as usize - 1];
    let xh = s[hi as usize - 1];
    if index > lo && xh != qs {
        let h = index - lo;
        (1.0 - h) * qs + h * xh
    } else {
        qs
    }
}

/// R's sample standard deviation (`sd`, n - 1 denominator).
pub fn sd(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1.0)).sqrt()
}

/// R's `round(x, digits)` (R >= 4.0.0, `src/nmath/fround.c`): the closer of the two
/// candidates `floor(x 10^d) / 10^d` and `ceil(x 10^d) / 10^d`, ties to the even one.
pub fn r_round(x: f64, digits: i32) -> f64 {
    if x.is_nan() || !x.is_finite() || x == 0.0 {
        return x;
    }
    if digits == 0 {
        return x.round_ties_even();
    }
    if x < 0.0 {
        return -r_round_pos(-x, digits);
    }
    r_round_pos(x, digits)
}

fn r_round_pos(x: f64, dig: i32) -> f64 {
    const DBL_DIG: f64 = 15.0;
    let l10x = std::f64::consts::LOG10_2 * (0.5 + x.log2().floor());
    if l10x + dig as f64 > DBL_DIG {
        return x;
    }
    let pow10 = 10f64.powi(dig);
    let x10 = pow10 * x;
    let i10 = x10.floor();
    let xd = i10 / pow10;
    let xu = x10.ceil() / pow10;
    let du = xu - x;
    let dd = x - xd;
    if du < dd || (du == dd && i10 % 2.0 == 1.0) {
        xu
    } else {
        xd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves() {
        let a = vec![4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let l = cholesky(&a, 3).unwrap();
        let x = chol_solve(&l, 3, &[1.0, 2.0, 3.0]);
        for i in 0..3 {
            let r: f64 = (0..3).map(|j| a[i * 3 + j] * x[j]).sum();
            assert!((r - [1.0, 2.0, 3.0][i]).abs() < 1e-13);
        }
        assert!(cholesky(&[1.0, 1.0, 1.0, 1.0], 2).is_none());
    }

    #[test]
    fn jacobi_eigenvalues() {
        let a = vec![2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0];
        let mut e = sym_eigenvalues(&a, 3);
        e.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let s2 = 2f64.sqrt();
        for (got, want) in e.iter().zip([2.0 - s2, 2.0, 2.0 + s2]) {
            assert!((got - want).abs() < 1e-14, "{got} {want}");
        }
    }

    #[test]
    fn quantile_type7() {
        let x = [3.0, 1.0, 4.0, 1.0, 5.0];
        assert_eq!(quantile7(&x, 0.0), 1.0);
        assert_eq!(quantile7(&x, 1.0), 5.0);
        assert!((quantile7(&x, 0.3) - 1.4).abs() < 1e-15);
    }

    #[test]
    fn rounds_like_r() {
        assert_eq!(r_round(0.15, 1), 0.1); // 0.15 is 0.1499999...
        assert_eq!(r_round(2.5, 0), 2.0);
        assert_eq!(r_round(0.123456, 3), 0.123);
    }
}

//! Geometric adstock exactly as Meridian defines it, computed in O(T).
//!
//! Meridian (google/meridian, `meridian/model/adstock_hill.py`, Apache-2.0)
//! uses a *normalised, windowed* geometric adstock:
//!
//! ```text
//! A[t] = sum_{i=0}^{W-1} alpha^i x[t-i] / sum_{i=0}^{W-1} alpha^i,   W = min(max_lag + 1, T)
//! ```
//!
//! with `x` zero-padded before the first period (the normaliser does not
//! shrink near the start). The windowed sum `S[t] = sum_{i<W} alpha^i x[t-i]`
//! satisfies the exact recursion `S[t] = alpha S[t-1] + x[t] - alpha^W x[t-W]`,
//! so the whole series costs O(T) instead of O(T W). Its derivative in
//! `alpha`, `P[t] = dS[t]/dalpha`, follows
//! `P[t] = S[t-1] + alpha P[t-1] - W alpha^(W-1) x[t-W]` (forward mode: alpha is
//! one scalar per channel, so one tangent series is the cheapest gradient).

/// Normaliser `Z = sum_{i<W} alpha^i` and `dZ/dalpha`, summed directly (safe at alpha = 1).
#[inline]
pub fn normaliser(alpha: f64, window: usize) -> (f64, f64) {
    let mut z = 0.0;
    let mut dz = 0.0;
    let mut p = 1.0; // alpha^i
    let mut pm1 = 0.0; // alpha^(i-1), times i handled below
    for i in 0..window {
        z += p;
        if i > 0 {
            dz += i as f64 * pm1;
        }
        pm1 = p;
        p *= alpha;
    }
    (z, dz)
}

/// Adstocked series `a` and its alpha-derivative `adot`, by recursion.
#[inline]
pub fn adstock_with_tangent(x: &[f64], alpha: f64, window: usize, a: &mut [f64], adot: &mut [f64]) {
    let n = x.len();
    debug_assert!(a.len() == n && adot.len() == n && window >= 1);
    let (z, dz) = normaliser(alpha, window);
    let inv_z = 1.0 / z;
    let dz_over_z2 = dz * inv_z * inv_z;
    let aw = alpha.powi(window as i32);
    let daw = window as f64 * alpha.powi(window as i32 - 1);
    let mut s = 0.0;
    let mut p = 0.0;
    // Before the window fills, nothing leaves it.
    let head = window.min(n);
    for t in 0..head {
        let s_new = alpha * s + x[t];
        p = s + alpha * p;
        s = s_new;
        a[t] = s * inv_z;
        adot[t] = p * inv_z - s * dz_over_z2;
    }
    // Count of non-zero inputs in the window: when the window holds only zeros
    // the exact sums are zero, so reset them rather than keep the rounding
    // residue of the subtraction (which can be slightly negative, and a
    // negative adstock breaks the Hill power).
    let mut nonzero = x[..head].iter().filter(|&&v| v != 0.0).count();
    for t in head..n {
        let old = x[t - window];
        nonzero = nonzero + usize::from(x[t] != 0.0) - usize::from(old != 0.0);
        if nonzero == 0 {
            s = 0.0;
            p = 0.0;
        } else {
            let s_new = alpha * s + x[t] - aw * old;
            p = s + alpha * p - daw * old;
            s = s_new.max(0.0);
        }
        a[t] = s * inv_z;
        adot[t] = p * inv_z - s * dz_over_z2;
    }
}

/// Adstocked series only (for generated quantities).
#[inline]
pub fn adstock(x: &[f64], alpha: f64, window: usize, a: &mut [f64]) {
    let n = x.len();
    let (z, _) = normaliser(alpha, window);
    let inv_z = 1.0 / z;
    let aw = alpha.powi(window as i32);
    let mut s = 0.0;
    let mut nonzero = 0usize;
    for t in 0..n {
        let old = if t >= window { x[t - window] } else { 0.0 };
        nonzero = nonzero + usize::from(x[t] != 0.0) - usize::from(old != 0.0);
        s = if nonzero == 0 {
            0.0
        } else {
            (alpha * s + x[t] - aw * old).max(0.0)
        };
        a[t] = s * inv_z;
    }
}

/// Direct O(T W) evaluation of Meridian's definition. Reference for tests.
pub fn adstock_direct(x: &[f64], alpha: f64, window: usize) -> Vec<f64> {
    let (z, _) = normaliser(alpha, window);
    (0..x.len())
        .map(|t| {
            let mut s = 0.0;
            for i in 0..window.min(t + 1) {
                s += alpha.powi(i as i32) * x[t - i];
            }
            s / z
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn series(n: usize, seed: u64) -> Vec<f64> {
        // Small LCG so the test needs no RNG crate.
        let mut s = seed;
        (0..n)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                if i % 7 == 3 { 0.0 } else { 3.0 * u }
            })
            .collect()
    }

    #[test]
    fn recursion_equals_direct_window() {
        for &(n, w) in &[
            (1usize, 1usize),
            (5, 9),
            (52, 9),
            (104, 1),
            (104, 9),
            (300, 57),
        ] {
            let x = series(n, n as u64 + w as u64);
            for &alpha in &[0.0, 1e-9, 0.3, 0.7, 0.95, 0.999_999, 1.0] {
                let mut a = vec![0.0; n];
                let mut ad = vec![0.0; n];
                adstock_with_tangent(&x, alpha, w, &mut a, &mut ad);
                let d = adstock_direct(&x, alpha, w);
                let mut b = vec![0.0; n];
                adstock(&x, alpha, w, &mut b);
                for t in 0..n {
                    assert_relative_eq!(a[t], d[t], epsilon = 1e-12, max_relative = 1e-11);
                    assert_relative_eq!(b[t], d[t], epsilon = 1e-12, max_relative = 1e-11);
                }
            }
        }
    }

    #[test]
    fn tangent_matches_finite_difference() {
        let x = series(80, 3);
        for &w in &[1usize, 4, 9, 30] {
            for &alpha in &[0.05, 0.4, 0.8, 0.97] {
                let mut a = vec![0.0; 80];
                let mut ad = vec![0.0; 80];
                adstock_with_tangent(&x, alpha, w, &mut a, &mut ad);
                let h = 1e-6;
                let up = adstock_direct(&x, alpha + h, w);
                let dn = adstock_direct(&x, alpha - h, w);
                for t in 0..80 {
                    let fd = (up[t] - dn[t]) / (2.0 * h);
                    assert_relative_eq!(ad[t], fd, epsilon = 1e-7, max_relative = 1e-6);
                }
            }
        }
    }

    #[test]
    fn empty_window_is_exactly_zero_never_negative() {
        // Large then small values, then a run of zeros: subtracting the
        // values that leave the window must not leave a negative residue.
        let mut x = vec![0.0; 40];
        x[3] = 1234.567;
        x[4] = 0.001;
        x[5] = 3.3;
        x[20] = 7.0;
        for &w in &[2usize, 3, 5] {
            for &alpha in &[0.3, 0.81, 0.99] {
                let mut a = vec![0.0; 40];
                let mut ad = vec![0.0; 40];
                let mut b = vec![0.0; 40];
                adstock_with_tangent(&x, alpha, w, &mut a, &mut ad);
                adstock(&x, alpha, w, &mut b);
                let direct = adstock_direct(&x, alpha, w);
                for t in 0..40 {
                    assert!(a[t] >= 0.0 && b[t] >= 0.0);
                    if direct[t] == 0.0 {
                        assert_eq!(a[t], 0.0);
                        assert_eq!(ad[t], 0.0);
                        assert_eq!(b[t], 0.0);
                    }
                }
            }
        }
    }
}

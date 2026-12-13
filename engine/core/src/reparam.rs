//! Volume-preserving linear reparametrisations for sampling (D205).
//!
//! The sampler sees `z`; the model's unconstrained vector is `u = A z` with
//! |det A| = 1, so the density in `z` is the model's density at `A z` with no
//! Jacobian term, the gradient is `A^T` times the model's, and constrained
//! draws (computed from `A z`) mean exactly what they mean without it. Two maps,
//! each targeting a direction the demo's posterior is long and thin in
//! (measured: `bench/core/bench_mixing.py`):
//!
//! - geo contrasts: per channel, `beta_gm_dev[., m] = H z`, H the orthonormal
//!   Helmert basis (first column 1/sqrt(G)). The common shift of a channel's
//!   geo deviations is cancelled by the ROI-to-beta map, so it is identified only
//!   by its N(0, 1) prior while the contrasts are pinned by the data: in z they
//!   are separate coordinates. The prior is rotation invariant, so it is unchanged.
//!   The same for `gamma_gc_dev` per control, and for `season_dev` per seasonal term,
//!   whose common shift never reaches the likelihood at all (D626).
//! - knot contrasts: `knot_values = H z`, so the knots' common level (which
//!   trades off against every geo intercept) is one coordinate. The knots' prior
//!   is i.i.d. normal with one mean, so in z it is still i.i.d. normal (the first
//!   coordinate's mean is sqrt(K) times the knots' mean).
//! - knot-relative intercepts: `tau_g = z_tau_g - mean(knot_values)`. Shifting
//!   every knot by d and every non-baseline intercept by -d only moves the
//!   baseline geo, so that ridge becomes the knot coordinates alone (a shear,
//!   det 1).

use std::ops::Range;

use crate::layout::Layout;

/// Which reparametrisations are on, and where they act.
#[derive(Debug, Clone, Default)]
pub struct LinearReparam {
    /// (start, stride, n): a Helmert block over `n` entries `start + k * stride`.
    helmert: Vec<(usize, usize, usize)>,
    /// Intercepts and knots for the shear.
    shear: Option<(Range<usize>, Range<usize>)>,
}

impl LinearReparam {
    pub fn new(
        layout: &Layout,
        n_geos: usize,
        geo_contrasts: bool,
        knot_contrasts: bool,
        knot_relative: bool,
    ) -> Self {
        let mut helmert = Vec::new();
        if knot_contrasts && layout.knot_values.len() > 1 {
            helmert.push((layout.knot_values.start, 1, layout.knot_values.len()));
        }
        if geo_contrasts && n_geos > 1 {
            for (block, width) in [
                (&layout.beta_gm_dev, layout.beta_gm_dev.len() / n_geos),
                (&layout.gamma_gc_dev, layout.gamma_gc_dev.len() / n_geos),
                (&layout.season_dev, layout.season_dev.len() / n_geos),
            ] {
                for j in 0..width {
                    helmert.push((block.start + j, width, n_geos));
                }
            }
        }
        let shear = (knot_relative && !layout.tau_g_excl_baseline.is_empty()).then(|| {
            (
                layout.tau_g_excl_baseline.clone(),
                layout.knot_values.clone(),
            )
        });
        LinearReparam { helmert, shear }
    }

    pub fn is_identity(&self) -> bool {
        self.helmert.is_empty() && self.shear.is_none()
    }

    /// u = A z (in place).
    pub fn to_model(&self, v: &mut [f64]) {
        for &(start, stride, n) in &self.helmert {
            helmert_apply(v, start, stride, n);
        }
        if let Some((tau, knots)) = &self.shear {
            let mean = v[knots.clone()].iter().sum::<f64>() / knots.len() as f64;
            v[tau.clone()].iter_mut().for_each(|t| *t -= mean);
        }
    }

    /// z = A^-1 u (in place).
    pub fn from_model(&self, v: &mut [f64]) {
        if let Some((tau, knots)) = &self.shear {
            let mean = v[knots.clone()].iter().sum::<f64>() / knots.len() as f64;
            v[tau.clone()].iter_mut().for_each(|t| *t += mean);
        }
        for &(start, stride, n) in &self.helmert {
            helmert_transpose(v, start, stride, n);
        }
    }

    /// The gradient in z from the gradient in u: A^T g (in place).
    pub fn grad_to_sampler(&self, g: &mut [f64]) {
        if let Some((tau, knots)) = &self.shear {
            let s = g[tau.clone()].iter().sum::<f64>() / knots.len() as f64;
            g[knots.clone()].iter_mut().for_each(|k| *k -= s);
        }
        for &(start, stride, n) in &self.helmert {
            helmert_transpose(g, start, stride, n);
        }
    }
}

/// x = H z over the strided block, H's columns: 1/sqrt(n), then for j = 1..n-1
/// ones in rows 0..j and -j in row j, over sqrt(j (j + 1)).
fn helmert_apply(v: &mut [f64], start: usize, stride: usize, n: usize) {
    let at = |i: usize| start + i * stride;
    let z0 = v[at(0)] / (n as f64).sqrt();
    // x_i = z0 + sum_{j > i} z_j c_j - i z_i c_i, c_j = 1 / sqrt(j (j + 1)).
    let mut tail = 0.0;
    let mut out = vec![0.0; n];
    for i in (0..n).rev() {
        let own = if i > 0 {
            let c = 1.0 / ((i * (i + 1)) as f64).sqrt();
            -(i as f64) * v[at(i)] * c
        } else {
            0.0
        };
        out[i] = z0 + tail + own;
        if i > 0 {
            tail += v[at(i)] / ((i * (i + 1)) as f64).sqrt();
        }
    }
    for (i, x) in out.into_iter().enumerate() {
        v[at(i)] = x;
    }
}

/// z = H^T x over the strided block.
fn helmert_transpose(v: &mut [f64], start: usize, stride: usize, n: usize) {
    let at = |i: usize| start + i * stride;
    let mut out = vec![0.0; n];
    let mut prefix = 0.0; // sum of x_0..x_{j-1}
    let mut total = 0.0;
    for i in 0..n {
        total += v[at(i)];
    }
    out[0] = total / (n as f64).sqrt();
    for (j, o) in out.iter_mut().enumerate().skip(1) {
        prefix += v[at(j - 1)];
        *o = (prefix - j as f64 * v[at(j)]) / ((j * (j + 1)) as f64).sqrt();
    }
    for (i, x) in out.into_iter().enumerate() {
        v[at(i)] = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helmert_is_orthonormal() {
        for n in [2usize, 3, 7, 51] {
            // Columns of H via H e_j; check H^T H = I and H^T (H z) = z.
            let mut h = vec![0.0; n * n];
            for j in 0..n {
                let mut e = vec![0.0; n];
                e[j] = 1.0;
                helmert_apply(&mut e, 0, 1, n);
                for i in 0..n {
                    h[i * n + j] = e[i];
                }
            }
            for a in 0..n {
                for b in 0..n {
                    let dot: f64 = (0..n).map(|i| h[i * n + a] * h[i * n + b]).sum();
                    let want = if a == b { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1e-13, "n={n} ({a},{b}) {dot}");
                }
            }
            assert!((h[0] - 1.0 / (n as f64).sqrt()).abs() < 1e-15);
            let mut z: Vec<f64> = (0..2 * n).map(|i| (i as f64 * 0.37).sin()).collect();
            let z0 = z.clone();
            helmert_apply(&mut z, 1, 2, n);
            helmert_transpose(&mut z, 1, 2, n);
            for i in 0..2 * n {
                assert!((z[i] - z0[i]).abs() < 1e-13);
            }
        }
    }
}

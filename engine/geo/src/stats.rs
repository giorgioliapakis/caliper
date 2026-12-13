//! Small statistics helpers with numpy/JAX semantics.

pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// Population variance (`ddof = 0`, as `jnp.var` and `jnp.std`).
pub fn var(x: &[f64]) -> f64 {
    let m = mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64
}

pub fn std(x: &[f64]) -> f64 {
    var(x).sqrt()
}

/// `jnp.quantile(x, q)` with the default linear method: NaN if any value is
/// NaN, else `low * (1 - w) + high * w` on the sorted values.
pub fn quantile(x: &[f64], q: f64) -> f64 {
    let mut s = x.to_vec();
    quantile_in_place(&mut s, q)
}

/// [`quantile`] that sorts `x` in place.
pub fn quantile_in_place(x: &mut [f64], q: f64) -> f64 {
    if x.is_empty() || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    x.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    quantile_sorted(x, q)
}

/// Linear-interpolation quantile of already sorted, NaN-free values.
pub fn quantile_sorted(s: &[f64], q: f64) -> f64 {
    let n = s.len() as f64;
    let h = q * (n - 1.0);
    let low = h.floor();
    let high = h.ceil();
    let hw = h - low;
    let lw = 1.0 - hw;
    let lo = low.clamp(0.0, n - 1.0) as usize;
    let hi = high.clamp(0.0, n - 1.0) as usize;
    s[lo] * lw + s[hi] * hw
}

/// numpy `percentile` (linear): numpy's own lerp, which differs from JAX's
/// formula in the last bit.
pub fn percentile_numpy(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    let h = q * (n as f64 - 1.0);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let t = h - lo as f64;
    let (a, b) = (sorted[lo], sorted[hi]);
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// Least-squares line `y ~ a + b x`: returns `(slope, intercept)`, as
/// `np.polyfit(x, y, 1)`.
pub fn ols_line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let mx = mean(x);
    let my = mean(y);
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&a, &b) in x.iter().zip(y) {
        sxx += (a - mx) * (a - mx);
        sxy += (a - mx) * (b - my);
    }
    let slope = sxy / sxx;
    (slope, my - slope * mx)
}

/// Indices that sort `x` ascending, stably, with NaN last (`jnp.argsort`).
pub fn argsort_nan_last(x: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&i, &j| cmp_nan_last(x[i], x[j]));
    idx
}

pub(crate) fn cmp_nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => a.partial_cmp(&b).unwrap(),
    }
}

/// `jnp.argsort(x)[::-1]`: descending, NaN first, ties in reverse index order.
pub fn argsort_desc_like_jax(x: &[f64]) -> Vec<usize> {
    let mut idx = argsort_nan_last(x);
    idx.reverse();
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_match_numpy() {
        let x = [3.0, 1.0, 2.0, 10.0];
        assert_eq!(quantile(&x, 0.5), 2.5);
        assert_eq!(quantile(&x, 0.0), 1.0);
        assert_eq!(quantile(&x, 1.0), 10.0);
        assert!((quantile(&x, 0.95) - 8.95).abs() < 1e-12);
        assert!(quantile(&[1.0, f64::NAN], 0.5).is_nan());
    }

    #[test]
    fn argsort_desc_reverses_ties() {
        assert_eq!(
            argsort_desc_like_jax(&[1.0, 2.0, 2.0, f64::NAN]),
            vec![3, 2, 1, 0]
        );
    }
}

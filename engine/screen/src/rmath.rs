//! Small pieces of R semantics that Robyn's results depend on.
//!
//! R accumulates `sum`, `mean`, `rowSums` and `colSums` in long double (80-bit
//! on x86-64, where the reference runs). Caliper sums with Neumaier's
//! compensated summation, which is at least as accurate, so totals agree with
//! R's to the last bit or two rather than drifting with naive f64 order.

/// Compensated (Neumaier) sum.
pub fn sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut s = 0.0f64;
    let mut c = 0.0f64;
    for x in xs {
        let t = s + x;
        if s.abs() >= x.abs() {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    s + c
}

/// R's `mean`: the sum over n, refined by the mean residual.
pub fn mean(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let m = sum(xs.iter().copied()) / n;
    if !m.is_finite() {
        return m;
    }
    m + sum(xs.iter().map(|x| x - m)) / n
}

/// Population standard deviation (`sqrt(sum((x - mean)^2) / n)`), as glmnet
/// and Robyn's `lambda_seq` standardise.
pub fn sd_pop(xs: &[f64]) -> f64 {
    let m = mean(xs);
    (sum(xs.iter().map(|x| (x - m) * (x - m))) / xs.len() as f64).sqrt()
}

/// R's `quantile(x, p)` (type 7) of the sorted values `1..=n`, i.e. of
/// `seq(n)`: `(1 - h) * lo + h * hi` at `index = 1 + (n - 1) p`.
pub fn quantile_seq(n: usize, p: f64) -> f64 {
    let index = 1.0 + (n.saturating_sub(1)) as f64 * p;
    let lo = index.floor();
    let hi = index.ceil();
    if index > lo && hi != lo {
        let h = index - lo;
        (1.0 - h) * lo + h * hi
    } else {
        lo
    }
}

/// R's `quantile(x, p)` (type 7) for sorted `x`.
pub fn quantile_sorted(x: &[f64], p: f64) -> f64 {
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
    let index = 1.0 + (n - 1) as f64 * p;
    let lo = index.floor() as usize;
    let hi = index.ceil() as usize;
    let qs = x[lo - 1];
    if index > lo as f64 && x[hi - 1] != qs {
        let h = index - lo as f64;
        (1.0 - h) * qs + h * x[hi - 1]
    } else {
        qs
    }
}

/// R's `quantile(x, p, na.rm = TRUE)` for unsorted `x`.
pub fn quantile(x: &[f64], p: f64) -> f64 {
    let mut v: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    v.sort_by(f64::total_cmp);
    quantile_sorted(&v, p)
}

/// R's `round(x)` (`digits = 0`): halves to even.
pub fn round0(x: f64) -> f64 {
    x.round_ties_even()
}

/// R's `round(x, digits)` for small `digits`, to the nearest multiple of
/// `10^-digits` with halves to even. R 4's algorithm picks the closer of the
/// two decimal candidates in long double; the two agree except on values
/// within an ulp of a decimal tie, which Robyn never compares.
pub fn round_digits(x: f64, digits: i32) -> f64 {
    let p = 10f64.powi(digits);
    (x * p).round_ties_even() / p
}

/// R's `seq(from, to, length.out = n)`.
pub fn seq_len_out(from: f64, to: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![from];
    }
    let by = (to - from) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| from + i as f64 * by).collect();
    v[n - 1] = to;
    v
}

/// R's `dweibull(x, shape, scale)` for `x > 0`, in R's evaluation order.
pub fn dweibull(x: f64, shape: f64, scale: f64) -> f64 {
    if x < 0.0 {
        return 0.0;
    }
    if x == 0.0 && shape < 1.0 {
        return f64::INFINITY;
    }
    let tmp1 = (x / scale).powf(shape - 1.0);
    let tmp2 = tmp1 * (x / scale);
    shape * tmp1 * (-tmp2).exp() / scale
}

/// R's `pweibull(q, shape, scale)` (lower tail).
pub fn pweibull(q: f64, shape: f64, scale: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    -(-(q / scale).powf(shape)).exp_m1()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_of_seq_matches_r() {
        // quantile(1:208, 0.5) = 104.5; quantile(1:10, 0.1) = 1.9.
        assert_eq!(quantile_seq(208, 0.5), 104.5);
        assert!((quantile_seq(10, 0.1) - 1.9).abs() < 1e-15);
        assert_eq!(quantile_seq(1, 0.3), 1.0);
        assert_eq!(round0(104.5), 104.0);
        assert_eq!(round0(105.5), 106.0);
    }

    #[test]
    fn quantile_type7() {
        let x = [1.0, 2.0, 4.0, 8.0];
        assert!((quantile(&x, 0.9) - 6.8).abs() < 1e-14);
        assert_eq!(quantile(&x, 0.0), 1.0);
        assert_eq!(quantile(&x, 1.0), 8.0);
    }

    #[test]
    fn compensated_sum() {
        let v = [1e16, 1.0, -1e16, 1.0];
        assert_eq!(sum(v), 2.0);
        assert_eq!(mean(&[1.0, 2.0, 3.0]), 2.0);
    }

    #[test]
    fn weibull() {
        // dweibull(1, 2, 1) = 2 exp(-1)
        assert!((dweibull(1.0, 2.0, 1.0) - 2.0 * (-1f64).exp()).abs() < 1e-15);
        assert!((pweibull(1.0, 1.0, 1.0) - (1.0 - (-1f64).exp())).abs() < 1e-15);
    }
}

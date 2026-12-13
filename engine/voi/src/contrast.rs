//! The flighting readout: a placebo-calibrated contrast for staggered
//! (alternating) flighting between two groups of geos (brief 6.12,
//! "decorrelate by design").
//!
//! Group A runs a channel high while group B runs it low, then they swap, in
//! blocks over the test. National spend is unchanged, so the test costs little.
//! With daily group totals `a_t`, `b_t` and the test's sign pattern `s_t` (+1
//! when A is high, -1 when B is high, 0 for days left out), the estimate is
//! `D = sum_t s_t (a_t - r b_t)`, where `r` is A's pre-test share of B
//! (`sum a / sum b` over the `pretest_len` days before the test), as in the
//! ratio readout (D276). Swapping cancels whatever moves both groups, so
//! growth and seasonality mostly drop out.
//!
//! The interval comes from placebo windows, as the ratio readout's does: the
//! same contrast (same sign pattern, own pre-test) on every window of the
//! test's length that ends before the test. Each gives a relative error
//! `D_w / sum a_w`; their root mean square times the test's A total is the
//! scale, with a Student t quantile on `windows / length` degrees of freedom.

use serde::Serialize;

use crate::error::{Result, VoiError};
use caliper_geo::special::t_ppf;

#[derive(Clone, Debug, Serialize)]
pub struct ContrastReadout {
    pub estimate: f64,
    pub ratio: f64,
    /// Standard deviation of the estimate (NaN with too few placebo windows).
    pub scale: f64,
    pub df: f64,
    pub lower: f64,
    pub upper: f64,
    pub n_placebos: usize,
}

fn prefix(x: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len() + 1);
    out.push(0.0);
    let mut s = 0.0;
    for v in x {
        s += v;
        out.push(s);
    }
    out
}

/// `a`, `b`: daily totals of groups A and B over the pre-test then the test
/// (`n_pre` pre-test days); `signs` one per test day. Two-sided interval at
/// `level`.
pub fn contrast_readout(
    a: &[f64],
    b: &[f64],
    signs: &[f64],
    n_pre: usize,
    pretest_len: usize,
    level: f64,
    min_placebos: usize,
) -> Result<ContrastReadout> {
    let n = a.len();
    let l = signs.len();
    if b.len() != n || n_pre + l != n {
        return Err(VoiError::Shape(
            "a and b need the pre-test then one value per test day".into(),
        ));
    }
    if n_pre == 0 || l == 0 {
        return Err(VoiError::Invalid("need pre-test and test days".into()));
    }
    if !(0.0 < level && level < 1.0) {
        return Err(VoiError::Invalid("level must be in (0, 1)".into()));
    }
    if a.iter().chain(b).chain(signs).any(|v| !v.is_finite()) {
        return Err(VoiError::Invalid("the series must be finite".into()));
    }
    let p = pretest_len.clamp(1, n_pre);
    let sa = prefix(a);
    let sb = prefix(b);
    let sum = |s: &[f64], x: usize, y: usize| s[y] - s[x];
    let contrast = |w0: usize, r: f64| -> f64 {
        signs
            .iter()
            .enumerate()
            .map(|(t, s)| s * (a[w0 + t] - r * b[w0 + t]))
            .sum()
    };
    let b_pre = sum(&sb, n_pre - p, n_pre);
    if b_pre == 0.0 {
        return Err(VoiError::Invalid(
            "group B's pre-test total is zero, so there is no ratio".into(),
        ));
    }
    let ratio = sum(&sa, n_pre - p, n_pre) / b_pre;
    let estimate = contrast(n_pre, ratio);
    let a_test = sum(&sa, n_pre, n);
    let mut ss = 0.0;
    let mut m = 0usize;
    if n_pre >= l + p {
        for e in (l + p)..=n_pre {
            let w0 = e - l;
            let bp = sum(&sb, w0 - p, w0);
            let aw = sum(&sa, w0, e);
            if bp == 0.0 || aw == 0.0 {
                continue;
            }
            let r = sum(&sa, w0 - p, w0) / bp;
            let err = contrast(w0, r) / aw;
            ss += err * err;
            m += 1;
        }
    }
    let (scale, df, lower, upper) = if m >= min_placebos.max(2) && a_test != 0.0 {
        let scale = (ss / m as f64).sqrt() * a_test.abs();
        let df = (m as f64 / l as f64).max(1.0);
        let q = t_ppf(1.0 - (1.0 - level) / 2.0, df);
        (scale, df, estimate - q * scale, estimate + q * scale)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };
    Ok(ContrastReadout {
        estimate,
        ratio,
        scale,
        df,
        lower,
        upper,
        n_placebos: m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn reads_an_alternating_effect_and_ignores_common_growth() {
        // both groups grow; A = 0.6 B; in the test A gets +5 on its high weeks
        // and B +5/0.6... here: B gets +8 on its high weeks
        let n_pre = 400;
        let l = 56;
        let signs: Vec<f64> = (0..l)
            .map(|t| if (t / 14) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut seed = 5;
        let base: Vec<f64> = (0..n_pre + l)
            .map(|t| 100.0 * (1.0 + 0.002 * t as f64))
            .collect();
        let mut a: Vec<f64> = base
            .iter()
            .map(|v| 0.6 * v + lcg(&mut seed) - 0.5)
            .collect();
        let mut b: Vec<f64> = base.iter().map(|v| v + lcg(&mut seed) - 0.5).collect();
        for (t, s) in signs.iter().enumerate() {
            if *s > 0.0 {
                a[n_pre + t] += 5.0;
            } else {
                b[n_pre + t] += 8.0;
            }
        }
        let r = contrast_readout(&a, &b, &signs, n_pre, 3 * l, 0.9, 2).unwrap();
        // expected: 28 days x 5 + 28 days x 0.6 x 8 = 140 + 134.4
        let want = 140.0 + 0.6 * 8.0 * 28.0;
        assert!((r.estimate - want).abs() < 0.05 * want, "{}", r.estimate);
        assert!(r.lower < want && want < r.upper);
        assert!(r.n_placebos > 100);
    }

    #[test]
    fn too_short_a_history_gives_no_interval() {
        let a = vec![1.0; 30];
        let b = vec![2.0; 30];
        let signs = vec![1.0; 10];
        let r = contrast_readout(&a, &b, &signs, 20, 30, 0.9, 2).unwrap();
        assert!(r.scale.is_nan());
    }
}

// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! The ratio readout: Caliper's own geo readout for growing, noisy businesses
//! (DECISIONS D276-D278).
//!
//! **Point estimate.** The treated group's counterfactual over the test is
//! the pre-test ratio of treated to control totals times the control total in
//! the test: `r = sum(T_pre) / sum(C_pre)`, `cf = r * sum(C_test)`. The
//! effect is `sum(T_test) - cf`. There is no slope to fit, so noisy daily
//! counts can't flatten it (classic TBR's errors-in-variables bias), and a
//! business that grows in step in both groups keeps the ratio.
//!
//! **Interval.** From placebo windows: the same estimator on every window of
//! the test's length (with its own pre-test of the same length) that ends
//! before the test, where nothing changed. Each gives a relative error
//! `(cf - observed) / cf`. Their root mean square, around zero not their
//! mean (a placebo bias is error, not signal), times the test's
//! counterfactual is the scale. The windows overlap, so the interval uses a
//! Student t quantile with `n_placebos / window length` degrees of freedom
//! (at least 1), about the number of windows that don't overlap. This counts
//! everything the history shows that the ratio can't predict: count noise,
//! geo-specific shocks, the groups drifting apart.
//!
//! Each cumulative point (test day `k`) is read the same way, with placebo
//! windows of length `k`.

use serde::{Deserialize, Serialize};

use crate::error::{GeoError, Result};
use crate::special::{t_cdf, t_ppf};

/// One test date: the cumulative effect up to it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RatioRow {
    /// Observed minus counterfactual, cumulative.
    pub estimate: f64,
    /// The counterfactual (ratio x control), cumulative.
    pub counterfactual: f64,
    pub lower: f64,
    /// `inf` for one-tailed readouts.
    pub upper: f64,
    /// Standard deviation of the estimate: placebo RMS relative error x |counterfactual|.
    pub scale: f64,
    pub df: f64,
    pub n_placebos: usize,
    /// p-value for no effect (one-tailed: against a positive effect).
    pub p_value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RatioReadout {
    /// Pre-test treated over control total.
    pub ratio: f64,
    /// Pre-test dates the ratio is learned from.
    pub pretest_len: usize,
    pub rows: Vec<RatioRow>,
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

/// The ratio readout. `treatment` and `control` are daily group totals over
/// the pre-test followed by the test (go-dark callers negate the treated
/// series, as for classic TBR, so a positive effect means the ads worked);
/// `n_pre` dates are pre-test. The ratio learns from the last `pretest_len`
/// pre-test dates (all of them if fewer). `level` is the interval level,
/// `tails` 1 or 2. Placebo windows need `pretest_len + k` pre-test dates for a
/// window of length `k`; with fewer than `min_placebos` of them the interval
/// is NaN.
pub fn ratio_readout(
    treatment: &[f64],
    control: &[f64],
    n_pre: usize,
    pretest_len: usize,
    level: f64,
    tails: u8,
    min_placebos: usize,
) -> Result<RatioReadout> {
    let n = treatment.len();
    if control.len() != n {
        return Err(GeoError::Shape(
            "treatment and control series differ in length".into(),
        ));
    }
    if n_pre == 0 || n_pre >= n {
        return Err(GeoError::Invalid(
            "the ratio readout needs at least 1 pre-test date and 1 test date".into(),
        ));
    }
    if !(tails == 1 || tails == 2) {
        return Err(GeoError::Invalid("tails should be either 1 or 2".into()));
    }
    if !(0.0 < level && level < 1.0) {
        return Err(GeoError::Invalid(
            "level should be between 0.0 and 1.0".into(),
        ));
    }
    if treatment.iter().chain(control).any(|v| !v.is_finite()) {
        return Err(GeoError::Invalid("the series must be finite".into()));
    }
    let p = pretest_len.clamp(1, n_pre);
    let st = prefix(treatment);
    let sc = prefix(control);
    let sum = |s: &[f64], a: usize, b: usize| s[b] - s[a];
    let c_pre = sum(&sc, n_pre - p, n_pre);
    if c_pre == 0.0 {
        return Err(GeoError::Invalid(
            "the control group's pre-test total is zero, so there is no ratio".into(),
        ));
    }
    let ratio = sum(&st, n_pre - p, n_pre) / c_pre;
    let alpha = (1.0 - level) / tails as f64;
    let mut rows = Vec::with_capacity(n - n_pre);
    for k in 1..=(n - n_pre) {
        let cf = ratio * sum(&sc, n_pre, n_pre + k);
        let estimate = sum(&st, n_pre, n_pre + k) - cf;
        // placebo windows [e - k, e) with pre-test [e - k - p, e - k), e <= n_pre
        let mut ss = 0.0;
        let mut m = 0usize;
        let first = k + p;
        if n_pre >= first {
            for e in first..=n_pre {
                let w0 = e - k;
                let cp = sum(&sc, w0 - p, w0);
                if cp == 0.0 {
                    continue;
                }
                let y0 = sum(&st, w0 - p, w0) / cp * sum(&sc, w0, e);
                if y0 == 0.0 {
                    continue;
                }
                let err = (y0 - sum(&st, w0, e)) / y0;
                ss += err * err;
                m += 1;
            }
        }
        let row = if m >= min_placebos.max(2) && cf != 0.0 {
            let rms = (ss / m as f64).sqrt();
            let scale = rms * cf.abs();
            let df = (m as f64 / k as f64).max(1.0);
            if scale > 0.0 {
                let q = t_ppf(1.0 - alpha, df);
                let lower = estimate - q * scale;
                let upper = if tails == 2 {
                    estimate + q * scale
                } else {
                    f64::INFINITY
                };
                let tstat = estimate / scale;
                let p_value = if tails == 2 {
                    2.0 * (1.0 - t_cdf(tstat.abs(), df))
                } else {
                    1.0 - t_cdf(tstat, df)
                };
                RatioRow {
                    estimate,
                    counterfactual: cf,
                    lower,
                    upper,
                    scale,
                    df,
                    n_placebos: m,
                    p_value,
                }
            } else {
                RatioRow {
                    estimate,
                    counterfactual: cf,
                    lower: f64::NAN,
                    upper: f64::NAN,
                    scale,
                    df,
                    n_placebos: m,
                    p_value: f64::NAN,
                }
            }
        } else {
            RatioRow {
                estimate,
                counterfactual: cf,
                lower: f64::NAN,
                upper: f64::NAN,
                scale: f64::NAN,
                df: f64::NAN,
                n_placebos: m,
                p_value: f64::NAN,
            }
        };
        rows.push(row);
    }
    Ok(RatioReadout {
        ratio,
        pretest_len: p,
        rows,
    })
}

/// The counterfactual of a spend series by the same ratio: the treated
/// group's spend in the test had nothing changed, from its pre-test share of
/// the control group's spend. With no control spend in the pre-test, the
/// treated group's mean daily pre-test spend times the test length.
pub fn ratio_counterfactual(
    treatment: &[f64],
    control: &[f64],
    n_pre: usize,
    pretest_len: usize,
) -> Result<f64> {
    let n = treatment.len();
    if control.len() != n || n_pre == 0 || n_pre >= n {
        return Err(GeoError::Shape(
            "spend series need pre-test and test dates of equal length".into(),
        ));
    }
    let p = pretest_len.clamp(1, n_pre);
    let t_pre: f64 = treatment[n_pre - p..n_pre].iter().sum();
    let c_pre: f64 = control[n_pre - p..n_pre].iter().sum();
    let c_test: f64 = control[n_pre..].iter().sum();
    Ok(if c_pre > 0.0 {
        t_pre / c_pre * c_test
    } else {
        t_pre / p as f64 * (n - n_pre) as f64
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
    fn exact_ratio_reads_the_effect() {
        // treated = 0.5 x control everywhere, then 10 less a day in the test
        let c: Vec<f64> = (0..200).map(|i| 100.0 + i as f64).collect();
        let mut t: Vec<f64> = c.iter().map(|v| 0.5 * v).collect();
        for v in t.iter_mut().skip(180) {
            *v -= 10.0;
        }
        let r = ratio_readout(&t, &c, 180, 60, 0.9, 2, 2).unwrap();
        assert!((r.ratio - 0.5).abs() < 1e-12);
        let last = r.rows.last().unwrap();
        assert!((last.estimate + 200.0).abs() < 1e-9);
        // no noise: every placebo error is 0, so the scale is 0 and there's no interval
        assert_eq!(last.scale, 0.0);
        assert!(last.lower.is_nan());
        assert_eq!(last.n_placebos, 180 - 60 - 20 + 1);
    }

    #[test]
    fn growth_in_step_is_not_an_effect() {
        // both groups grow 0.3% a day; the ratio holds, so the A/A estimate is small
        let mut s = 7u64;
        let c: Vec<f64> = (0..400)
            .map(|i| 1000.0 * (0.003 * i as f64).exp() * (1.0 + 0.05 * (lcg(&mut s) - 0.5)))
            .collect();
        let t: Vec<f64> = (0..400)
            .map(|i| 300.0 * (0.003 * i as f64).exp() * (1.0 + 0.05 * (lcg(&mut s) - 0.5)))
            .collect();
        let r = ratio_readout(&t, &c, 344, 168, 0.9, 2, 2).unwrap();
        let last = r.rows.last().unwrap();
        assert!(last.lower < 0.0 && 0.0 < last.upper, "{last:?}");
        assert!((last.estimate / last.counterfactual).abs() < 0.01);
        assert!(last.df >= 1.0);
    }

    #[test]
    fn placebo_intervals_cover_near_their_level() {
        // A/A on independent noisy series: a 90% interval should hold 0 about 9 in 10
        let mut s = 11u64;
        let mut covered = 0;
        let reps = 400;
        for _ in 0..reps {
            let c: Vec<f64> = (0..500)
                .map(|_| 1000.0 * (0.8 + 0.4 * lcg(&mut s)))
                .collect();
            let t: Vec<f64> = (0..500)
                .map(|_| 400.0 * (0.8 + 0.4 * lcg(&mut s)))
                .collect();
            let r = ratio_readout(&t, &c, 472, 84, 0.9, 2, 2).unwrap();
            let last = r.rows.last().unwrap();
            if last.lower <= 0.0 && 0.0 <= last.upper {
                covered += 1;
            }
        }
        let share = covered as f64 / reps as f64;
        assert!((0.85..=0.97).contains(&share), "coverage {share}");
    }

    #[test]
    fn one_tailed_has_no_upper_bound() {
        let mut s = 3u64;
        let c: Vec<f64> = (0..300).map(|_| 500.0 + 50.0 * lcg(&mut s)).collect();
        let t: Vec<f64> = (0..300).map(|_| 200.0 + 20.0 * lcg(&mut s)).collect();
        let r = ratio_readout(&t, &c, 270, 90, 0.9, 1, 2).unwrap();
        let last = r.rows.last().unwrap();
        assert!(last.upper.is_infinite() && last.lower.is_finite());
        assert!((0.0..=1.0).contains(&last.p_value));
    }

    #[test]
    fn too_few_placebos_give_no_interval() {
        let c = vec![10.0; 40];
        let t = vec![5.0; 40];
        // pre-test 30 dates, ratio from 30, test 10: no placebo window fits
        let r = ratio_readout(&t, &c, 30, 30, 0.9, 2, 2).unwrap();
        assert!(r.rows.last().unwrap().lower.is_nan());
        assert_eq!(r.rows.last().unwrap().n_placebos, 0);
    }

    #[test]
    fn refuses_bad_input() {
        assert!(ratio_readout(&[1.0, 2.0], &[1.0], 1, 1, 0.9, 2, 2).is_err());
        assert!(ratio_readout(&[1.0, 2.0], &[0.0, 1.0], 1, 1, 0.9, 2, 2).is_err());
        assert!(ratio_readout(&[1.0, 2.0], &[1.0, 1.0], 2, 1, 0.9, 2, 2).is_err());
        assert!(ratio_readout(&[1.0, 2.0], &[1.0, 1.0], 1, 1, 0.9, 3, 2).is_err());
    }

    #[test]
    fn spend_counterfactual_follows_the_control_group() {
        let c = vec![10.0, 10.0, 20.0, 20.0];
        let t = vec![5.0, 5.0, 0.0, 0.0];
        assert!((ratio_counterfactual(&t, &c, 2, 2).unwrap() - 20.0).abs() < 1e-12);
        let z = vec![0.0; 4];
        assert!((ratio_counterfactual(&t, &z, 2, 2).unwrap() - 10.0).abs() < 1e-12);
    }
}

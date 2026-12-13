// Copyright 2020 Google LLC (google/matched_markets, Apache-2.0).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Classic TBR as google/matched_markets implements it
//! (`matched_markets/methodology/tbr.py`, Kerman, Wang and Vaver 2017,
//! "Estimating ad effectiveness using geo experiments in a time-based
//! regression framework").
//!
//! The treatment group's daily total is regressed on the control group's
//! daily total over the pre-period by ordinary least squares (slope not
//! clamped). The cumulative causal effect over the test period follows a
//! Student t distribution whose scale combines parameter uncertainty and
//! the residual noise of each test day (Kerman 2017, eqn 5).
//!
//! Its point estimate equals meridian-geox's TBR lift whenever the fitted
//! slope is non-negative (regressing totals instead of means rescales both
//! sides by the group sizes), so the two methods differ only in the interval:
//! analytic here, placebo-based in [`crate::tbr`].

use serde::{Deserialize, Serialize};

use crate::error::{GeoError, Result};
use crate::special::{t_cdf, t_ppf};

/// One test date of the summary (`TBR.summary(report='all')`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassicTbrRow {
    /// Cumulative effect so far (the t distribution's location).
    pub estimate: f64,
    /// Distance from the estimate to the lower bound.
    pub precision: f64,
    pub lower: f64,
    /// `inf` for one-tailed summaries. Quantiles and probability are NaN when
    /// `scale` is 0, as in scipy.
    pub upper: f64,
    pub scale: f64,
    /// Posterior-style probability that the cumulative effect exceeds the threshold.
    pub probability: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassicTbr {
    pub intercept: f64,
    pub slope: f64,
    /// Residual variance of the pre-period fit.
    pub sigma2: f64,
    pub df: f64,
    pub rows: Vec<ClassicTbrRow>,
}

/// Classic TBR on group totals. `pre_*` are the pre-period daily totals of
/// the treatment and control groups; `test_*` the test (and cooldown, if
/// used) period. `level` is the interval level, `tails` 1 or 2.
pub fn classic_tbr(
    pre_treatment: &[f64],
    pre_control: &[f64],
    test_treatment: &[f64],
    test_control: &[f64],
    level: f64,
    tails: u8,
    threshold: f64,
) -> Result<ClassicTbr> {
    let n = pre_treatment.len();
    if pre_control.len() != n || test_control.len() != test_treatment.len() {
        return Err(GeoError::Shape(
            "treatment and control series differ in length".into(),
        ));
    }
    if n < 3 || test_treatment.is_empty() {
        return Err(GeoError::Invalid(
            "classic TBR needs at least 3 pre-period dates and 1 test date".into(),
        ));
    }
    if !(tails == 1 || tails == 2) {
        return Err(GeoError::Invalid("tails should be either 1 or 2".into()));
    }
    if !(0.0..=1.0).contains(&level) {
        return Err(GeoError::Invalid(
            "level should be between 0.0 and 1.0".into(),
        ));
    }
    // OLS with a constant: X = [1, x].
    let nf = n as f64;
    let sx: f64 = pre_control.iter().sum();
    let sxx: f64 = pre_control.iter().map(|v| v * v).sum();
    let mx = sx / nf;
    let my = pre_treatment.iter().sum::<f64>() / nf;
    let mut cxx = 0.0;
    let mut cxy = 0.0;
    for (&x, &y) in pre_control.iter().zip(pre_treatment) {
        cxx += (x - mx) * (x - mx);
        cxy += (x - mx) * (y - my);
    }
    // statsmodels solves OLS with a pseudo-inverse, so a control series with
    // no variation (all x = c, e.g. cost before any spend) still gets the
    // minimum-norm fit: beta = my * (1, c) / (1 + c^2).
    let degenerate = cxx == 0.0;
    let (intercept, slope) = if degenerate {
        let d = 1.0 + mx * mx;
        (my / d, mx * my / d)
    } else {
        let slope = cxy / cxx;
        (my - slope * mx, slope)
    };
    let rss: f64 = pre_control
        .iter()
        .zip(pre_treatment)
        .map(|(&x, &y)| {
            let r = y - (intercept + slope * x);
            r * r
        })
        .sum();
    // statsmodels: df_resid = n - rank(X), and X has rank 1 when x is constant.
    let df = if degenerate { nf - 1.0 } else { nf - 2.0 };
    let sigma2 = rss / df;
    // (X'X)^-1 for X = [1, x], or its pseudo-inverse u u' / (n |u|^4) with
    // u = (1, c) when x is constant.
    let (v00, v01, v11) = if degenerate {
        let d = 1.0 + mx * mx;
        let s = sigma2 / (nf * d * d);
        (s, s * mx, s * mx * mx)
    } else {
        let det = nf * sxx - sx * sx;
        (sigma2 * sxx / det, -sigma2 * sx / det, sigma2 * nf / det)
    };

    let alpha = (1.0 - level) / tails as f64;
    let q_lo = t_ppf(alpha, df);
    let q_hi = if tails == 2 {
        t_ppf(1.0 - alpha, df)
    } else {
        f64::INFINITY
    };
    let mut rows = Vec::with_capacity(test_treatment.len());
    let mut cum_effect = 0.0;
    let mut cum_x = 0.0;
    for (i, (&y, &x)) in test_treatment.iter().zip(test_control).enumerate() {
        let t = (i + 1) as f64;
        cum_effect += y - (intercept + slope * x);
        cum_x += x;
        let c1 = cum_x / t;
        let var_params = v00 + 2.0 * v01 * c1 + v11 * c1 * c1;
        let scale = (var_params * t * t + t * sigma2).sqrt();
        // scipy's t distribution is undefined for a zero scale (a perfect
        // pre-period fit), so the reference reports NaN quantiles and
        // probability; match that rather than invent a point mass.
        let row = if scale > 0.0 {
            let lower = cum_effect + q_lo * scale;
            let upper = if tails == 2 {
                cum_effect + q_hi * scale
            } else {
                f64::INFINITY
            };
            ClassicTbrRow {
                estimate: cum_effect,
                precision: (lower - cum_effect).abs(),
                lower,
                upper,
                scale,
                probability: 1.0 - t_cdf((threshold - cum_effect) / scale, df),
            }
        } else {
            ClassicTbrRow {
                estimate: cum_effect,
                precision: f64::NAN,
                lower: f64::NAN,
                upper: f64::NAN,
                scale,
                probability: f64::NAN,
            }
        };
        rows.push(row);
    }
    Ok(ClassicTbr {
        intercept,
        slope,
        sigma2,
        df,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_pre_fit_gives_tight_interval() {
        let x: Vec<f64> = (0..20)
            .map(|i| 100.0 + (i as f64 * 0.7).sin() * 10.0)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| 5.0 + 2.0 * v + if i % 2 == 0 { 0.1 } else { -0.1 })
            .collect();
        let xt = vec![100.0; 5];
        let yt: Vec<f64> = xt.iter().map(|v| 5.0 + 2.0 * v + 10.0).collect();
        let r = classic_tbr(&y, &x, &yt, &xt, 0.9, 2, 0.0).unwrap();
        let last = r.rows.last().unwrap();
        assert!((r.slope - 2.0).abs() < 1e-2);
        assert!((last.estimate - 50.0).abs() < 1.0);
        assert!(last.lower < last.estimate && last.estimate < last.upper);
        assert!(last.probability > 0.99);
    }

    /// D94: no pre-period variation and a perfect fit (cost with no
    /// pre-period spend). matched_markets reports NaN for everything; Caliper
    /// keeps the cumulative effect as the estimate and NaN for the rest.
    #[test]
    fn zero_scale_keeps_the_cumulative_effect() {
        let zeros = vec![0.0; 10];
        let r = classic_tbr(&zeros, &zeros, &[3.0, 4.0], &[0.0, 0.0], 0.9, 2, 0.0).unwrap();
        assert_eq!((r.intercept, r.slope, r.df), (0.0, 0.0, 9.0));
        assert_eq!(r.rows[1].estimate, 7.0);
        assert_eq!(r.rows[1].scale, 0.0);
        assert!(r.rows[1].lower.is_nan() && r.rows[1].upper.is_nan());
        assert!(r.rows[1].probability.is_nan());
    }
}

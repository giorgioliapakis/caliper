// Copyright 2026 The Meridian GeoX Authors (meridian-geox 1.0.1, Apache-2.0).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Data quality checks of meridian-geox 1.0.1
//! (`data_quality/data_quality.py`): outlier pre-test dates.

use crate::stats::{cmp_nan_last, ols_line, percentile_numpy};

/// `_detect_pretest_date_outliers`: leave each date out, fit a straight line
/// through the rest of the daily totals `y` against elapsed days `t`, and
/// record how far the left-out date sits from the line. Returns the gaps and
/// the cutoff `Q3 + multiplier * IQR`; a date is an outlier when its gap
/// exceeds the cutoff (and 1e-5).
pub fn pretest_outlier_gaps(y: &[f64], t: &[f64], multiplier: f64) -> (Vec<f64>, f64) {
    let n = y.len();
    let mut gaps = Vec::with_capacity(n);
    let mut tx = Vec::with_capacity(n.saturating_sub(1));
    let mut ty = Vec::with_capacity(n.saturating_sub(1));
    for k in 0..n {
        tx.clear();
        ty.clear();
        for i in (0..n).filter(|&i| i != k) {
            tx.push(t[i]);
            ty.push(y[i]);
        }
        let (slope, intercept) = ols_line(&tx, &ty);
        gaps.push((y[k] - (intercept + slope * t[k])).abs());
    }
    let mut s = gaps.clone();
    s.sort_by(|a, b| cmp_nan_last(*a, *b));
    let q75 = percentile_numpy(&s, 0.75);
    let q25 = percentile_numpy(&s, 0.25);
    (gaps, q75 + multiplier * (q75 - q25))
}

/// Indices of outlier dates (needs more than 3 dates, as the reference).
pub fn pretest_outlier_dates(y: &[f64], t: &[f64]) -> Vec<usize> {
    if y.len() <= 3 {
        return Vec::new();
    }
    let (gaps, cutoff) = pretest_outlier_gaps(y, t, 3.0);
    (0..y.len())
        .filter(|&k| gaps[k] > cutoff && gaps[k] > 1e-5)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spike_is_an_outlier() {
        let t: Vec<f64> = (0..30).map(|v| v as f64).collect();
        let mut y: Vec<f64> = t.iter().map(|v| 100.0 + v + (v * 1.3).sin()).collect();
        y[15] *= 50.0;
        assert_eq!(pretest_outlier_dates(&y, &t), vec![15]);
    }
}

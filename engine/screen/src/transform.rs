//! Adstock and saturation, as Robyn 3.12.1 computes them
//! (`R/transformation.R`).
//!
//! * Geometric adstock: `x_decayed[t] = x[t] + theta * x_decayed[t - 1]`.
//! * Weibull adstock: a decay curve over lags `1..T` from the Weibull CDF
//!   (`thetaVecCum = cumprod(c(1, 1 - pweibull(1:(T-1))))`, no lagged peak)
//!   or the min-max normalised PDF (can peak after the first period), with
//!   the scale given as a quantile of `1..T` (`round(quantile(1:T, scale))`).
//!   The decayed series convolves the media with that curve.
//! * Hill saturation, Robyn's alpha/gamma parametrisation:
//!   `x^alpha / (x^alpha + inflexion^alpha)` with the inflexion at
//!   `gamma * max(x)` over the modelling window (Robyn 3.11+). Robyn up to
//!   3.10 put it at the gamma quantile of a 100-point grid over the observed
//!   range (`gammaTrans`); [`Inflexion::RangeQuantile`] keeps that variant.
//!
//! Plain English: adstock spreads a week's spend over the following weeks
//! (carryover); saturation bends the response so each extra dollar buys less
//! once a channel is heavily used.

use crate::rmath;
use serde::{Deserialize, Serialize};

/// Which adstock family a screen uses (one for all media, as in Robyn).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdstockKind {
    Geometric,
    WeibullCdf,
    WeibullPdf,
}

/// Where the Hill inflexion sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Inflexion {
    /// `gamma * max(x)` (Robyn 3.11 and 3.12).
    #[default]
    MaxTimesGamma,
    /// `round(quantile(seq(min(x), max(x), length.out = 100), gamma), 4)`
    /// (Robyn 3.10 and earlier, "gammaTrans").
    RangeQuantile,
}

/// Adstock output (Robyn's `adstock_geometric` / `adstock_weibull` list).
#[derive(Clone, Debug, PartialEq)]
pub struct Adstocked {
    /// Total (immediate + carryover) media.
    pub decayed: Vec<f64>,
    /// The immediate part: `x` itself, except for Weibull PDF where it is
    /// `x * thetaVecCum[1]`.
    pub immediate: Vec<f64>,
    /// The decay curve.
    pub theta_vec_cum: Vec<f64>,
    /// `sum(decayed) / sum(x)`.
    pub inflation: f64,
}

/// Geometric adstock with decay rate `theta`.
pub fn geometric(x: &[f64], theta: f64) -> Adstocked {
    let n = x.len();
    let mut decayed = x.to_vec();
    let mut cum = vec![theta; n.max(1)];
    if n > 1 {
        for i in 1..n {
            decayed[i] = x[i] + theta * decayed[i - 1];
            cum[i] = cum[i - 1] * theta;
        }
    }
    let inflation = rmath::sum(decayed.iter().copied()) / rmath::sum(x.iter().copied());
    Adstocked {
        immediate: x.to_vec(),
        decayed,
        theta_vec_cum: cum,
        inflation,
    }
}

fn normalize(x: &[f64]) -> Vec<f64> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if hi - lo == 0.0 {
        let mut out = vec![0.0; x.len()];
        if !out.is_empty() {
            out[0] = 1.0;
        }
        out
    } else {
        x.iter().map(|v| (v - lo) / (hi - lo)).collect()
    }
}

/// The Weibull decay curve over lags `1..=windlen` (`thetaVecCum`).
pub fn weibull_curve(kind: AdstockKind, shape: f64, scale: f64, windlen: usize) -> Vec<f64> {
    if shape == 0.0 || scale == 0.0 {
        return vec![0.0; windlen];
    }
    let scale_trans = rmath::round0(rmath::quantile_seq(windlen, scale));
    match kind {
        AdstockKind::WeibullPdf => {
            let d: Vec<f64> = (1..=windlen)
                .map(|t| rmath::dweibull(t as f64, shape, scale_trans))
                .collect();
            normalize(&d)
        }
        _ => {
            let mut cum = Vec::with_capacity(windlen);
            let mut acc = 1.0;
            for t in 0..windlen {
                let theta = if t == 0 {
                    1.0
                } else {
                    1.0 - rmath::pweibull(t as f64, shape, scale_trans)
                };
                acc *= theta;
                cum.push(acc);
            }
            cum
        }
    }
}

/// Weibull adstock (CDF or PDF), window length `x.len()` as Robyn uses it.
pub fn weibull(x: &[f64], shape: f64, scale: f64, kind: AdstockKind) -> Adstocked {
    let n = x.len();
    if n <= 1 {
        let inflation = rmath::sum(x.iter().copied()) / rmath::sum(x.iter().copied());
        return Adstocked {
            decayed: x.to_vec(),
            immediate: x.to_vec(),
            theta_vec_cum: vec![1.0],
            inflation,
        };
    }
    if shape == 0.0 || scale == 0.0 {
        let inflation = rmath::sum(x.iter().copied()) / rmath::sum(x.iter().copied());
        return Adstocked {
            decayed: x.to_vec(),
            immediate: x.to_vec(),
            theta_vec_cum: vec![0.0; n],
            inflation,
        };
    }
    let cum = weibull_curve(kind, shape, scale, n);
    // decayed[t] = sum_{s <= t} x[s] * cum[t - s]  (R: rowSums over the lagged columns)
    let mut decayed = vec![0.0; n];
    for (t, d) in decayed.iter_mut().enumerate() {
        *d = rmath::sum((0..=t).map(|s| x[s] * cum[t - s]));
    }
    let immediate: Vec<f64> = x.iter().map(|v| v * cum[0]).collect();
    let inflation = rmath::sum(decayed.iter().copied()) / rmath::sum(x.iter().copied());
    Adstocked {
        decayed,
        immediate,
        theta_vec_cum: cum,
        inflation,
    }
}

/// Hill saturation of `at` (default `x` itself) with the inflexion taken
/// from `x`. Returns the saturated values and the inflexion.
pub fn hill(
    x: &[f64],
    alpha: f64,
    gamma: f64,
    at: Option<&[f64]>,
    inf: Inflexion,
) -> (Vec<f64>, f64) {
    let inflexion = inflexion_point(x, gamma, inf);
    let ia = inflexion.powf(alpha);
    let src = at.unwrap_or(x);
    let out = src
        .iter()
        .map(|v| {
            let va = v.powf(alpha);
            va / (va + ia)
        })
        .collect();
    (out, inflexion)
}

/// The Hill inflexion for `x`.
pub fn inflexion_point(x: &[f64], gamma: f64, inf: Inflexion) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    match inf {
        Inflexion::MaxTimesGamma => hi * gamma,
        Inflexion::RangeQuantile => {
            let grid = rmath::seq_len_out(lo, hi, 100);
            rmath::round_digits(rmath::quantile_sorted(&grid, gamma), 4)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometric_matches_hand_computation() {
        let a = geometric(&[100.0, 0.0, 0.0, 50.0], 0.5);
        assert_eq!(a.decayed, vec![100.0, 50.0, 25.0, 62.5]);
        assert_eq!(a.theta_vec_cum, vec![0.5, 0.25, 0.125, 0.0625]);
        assert!((a.inflation - 237.5 / 150.0).abs() < 1e-15);
    }

    #[test]
    fn weibull_cdf_starts_at_one_and_decays() {
        let c = weibull_curve(AdstockKind::WeibullCdf, 1.5, 0.1, 50);
        assert_eq!(c[0], 1.0);
        assert!(c.windows(2).all(|w| w[1] <= w[0]));
        let a = weibull(&[1.0; 10], 1.5, 0.3, AdstockKind::WeibullPdf);
        assert_eq!(a.decayed.len(), 10);
        assert!(a.inflation > 1.0);
    }

    #[test]
    fn hill_half_at_inflexion() {
        let (y, inf) = hill(&[0.0, 5.0, 10.0], 2.0, 0.5, None, Inflexion::MaxTimesGamma);
        assert_eq!(inf, 5.0);
        assert_eq!(y, vec![0.0, 0.5, 0.8]);
    }
}

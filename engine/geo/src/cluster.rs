// Copyright 2026 The Meridian GeoX Authors (meridian-geox 1.0.1, Apache-2.0).
// k-means after jaxkd (Copyright 2025 Benjamin Dodge, MIT); DTW after tslearn
// (Copyright 2017 Romain Tavenard, BSD-2-Clause).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Strata for stratified sampling (`generate_candidates.cluster_geos` in
//! meridian-geox 1.0.1).
//!
//! Each geo is described by five features of its training-period response:
//! mean, coefficient of variation, linear trend slope, lag-1
//! autocorrelation, and the dynamic time warping (DTW) distance to the
//! average geo's series. Features are standardised and clustered with
//! k-means (k-means++ start, a fixed number of Lloyd steps), as `jaxkd`'s
//! `extras.k_means` does. The random start uses [`rand`] here and JAX's PRNG
//! in the reference; [`kmeans_optimize`] from given starting means is exact.

use rand::Rng;
use rayon::prelude::*;

use crate::panel::Panel;
use crate::stats::ols_line;

pub const N_FEATURES: usize = 5;

/// Row-major `n_geo x 5` features, with `jnp.nan_to_num` applied (NaN to 0,
/// infinities to the largest finite doubles).
pub fn geo_features(train: &Panel) -> Vec<f64> {
    let n_geo = train.n_geo();
    let t = train.n_time();
    // Reference series: mean over geos at each date (nanmean; no NaN here).
    let mut reference = vec![0.0; t];
    for g in 0..n_geo {
        for (r, &v) in reference.iter_mut().zip(train.geo(g)) {
            *r += v;
        }
    }
    reference.iter_mut().for_each(|r| *r /= n_geo as f64);
    let tt: Vec<f64> = (0..t).map(|i| i as f64).collect();
    let rows: Vec<[f64; N_FEATURES]> = (0..n_geo)
        .into_par_iter()
        .map(|g| {
            let x = train.geo(g);
            let n = x.len() as f64;
            let mean = x.iter().sum::<f64>() / n;
            let sd = (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
            let cv = sd / mean;
            let (slope, _) = ols_line(&tt, x);
            [mean, cv, slope, acf_lag1(x), dtw(x, &reference)]
        })
        .collect();
    let mut out = Vec::with_capacity(n_geo * N_FEATURES);
    for r in rows {
        out.extend(r.iter().map(|&v| nan_to_num(v)));
    }
    out
}

fn nan_to_num(v: f64) -> f64 {
    if v.is_nan() {
        0.0
    } else if v == f64::INFINITY {
        f64::MAX
    } else if v == f64::NEG_INFINITY {
        f64::MIN
    } else {
        v
    }
}

/// `statsmodels.tsa.stattools.acf(x, nlags=1, fft=False)[1]`: biased
/// autocovariance at lag 1 over lag 0 (NaN for a constant series).
pub fn acf_lag1(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let c0: f64 = x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n;
    let c1: f64 = x.windows(2).map(|w| (w[0] - m) * (w[1] - m)).sum::<f64>() / n;
    c1 / c0
}

/// `tslearn.metrics.dtw`: square root of the smallest summed squared
/// difference over monotone alignments, no window constraint.
pub fn dtw(a: &[f64], b: &[f64]) -> f64 {
    let m = b.len();
    let mut prev = vec![f64::INFINITY; m + 1];
    let mut cur = vec![f64::INFINITY; m + 1];
    prev[0] = 0.0;
    for &ai in a {
        cur[0] = f64::INFINITY;
        for j in 0..m {
            let d = ai - b[j];
            let best = prev[j].min(prev[j + 1]).min(cur[j]);
            cur[j + 1] = d * d + best;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m].sqrt()
}

/// `jax.nn.standardize(x, axis=0)` with its defaults: per column,
/// `(x - mean) / sqrt(max(mean(x^2) - mean^2, 0) + 1e-5)`.
pub fn standardize(x: &[f64], n_cols: usize) -> Vec<f64> {
    let n_rows = x.len() / n_cols;
    let mut out = x.to_vec();
    for c in 0..n_cols {
        let col = (0..n_rows).map(|r| x[r * n_cols + c]);
        let mean = col.clone().sum::<f64>() / n_rows as f64;
        let msq = col.map(|v| v * v).sum::<f64>() / n_rows as f64;
        let var = (msq - mean * mean).max(0.0);
        let inv = 1.0 / (var + 1e-5).sqrt();
        for r in 0..n_rows {
            out[r * n_cols + c] = (x[r * n_cols + c] - mean) * inv;
        }
    }
    out
}

fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// Index of the nearest mean: lowest index on ties, NaN distances
/// (empty clusters) never win unless every distance is NaN.
fn nearest(point: &[f64], means: &[f64], d: usize) -> usize {
    let mut best = 0usize;
    let mut best_d = f64::NAN;
    for (j, m) in means.chunks_exact(d).enumerate() {
        let dj = dist(point, m);
        if !dj.is_nan() && (best_d.is_nan() || dj < best_d) {
            best = j;
            best_d = dj;
        }
    }
    best
}

/// `jaxkd.extras.k_means_optimize` with pairwise distances: `steps` Lloyd
/// steps from `initial_means` (`k x d`). Returns the final means and the
/// labels of the last step (assigned against the means before its update).
/// An empty cluster's mean becomes NaN, as in the reference.
pub fn kmeans_optimize(
    points: &[f64],
    d: usize,
    initial_means: &[f64],
    steps: usize,
) -> (Vec<f64>, Vec<u32>) {
    let n = points.len() / d;
    let k = initial_means.len() / d;
    let mut means = initial_means.to_vec();
    let mut labels = vec![0u32; n];
    for _ in 0..steps {
        for (i, p) in points.chunks_exact(d).enumerate() {
            labels[i] = nearest(p, &means, d) as u32;
        }
        let mut total = vec![0.0; k * d];
        let mut count = vec![0.0; k];
        for (i, p) in points.chunks_exact(d).enumerate() {
            let l = labels[i] as usize;
            count[l] += 1.0;
            for c in 0..d {
                total[l * d + c] += p[c];
            }
        }
        for j in 0..k {
            for c in 0..d {
                means[j * d + c] = total[j * d + c] / count[j];
            }
        }
    }
    (means, labels)
}

/// k-means++ starting means (`jaxkd.extras.k_means_plus_plus_init`): the
/// first uniformly at random, each next with probability proportional to
/// its squared distance to the nearest chosen mean.
pub fn kmeans_plus_plus<R: Rng + ?Sized>(
    rng: &mut R,
    points: &[f64],
    d: usize,
    k: usize,
) -> Vec<f64> {
    let n = points.len() / d;
    let mut chosen = vec![rng.random_range(0..n)];
    while chosen.len() < k {
        let w: Vec<f64> = points
            .chunks_exact(d)
            .map(|p| {
                let m = chosen
                    .iter()
                    .map(|&c| dist(p, &points[c * d..(c + 1) * d]))
                    .fold(f64::INFINITY, f64::min);
                m * m
            })
            .collect();
        let total: f64 = w.iter().sum();
        let next = if total > 0.0 && total.is_finite() {
            let u = rng.random::<f64>() * total;
            let mut acc = 0.0;
            let mut pick = n - 1;
            for (i, &wi) in w.iter().enumerate() {
                acc += wi;
                if u < acc {
                    pick = i;
                    break;
                }
            }
            pick
        } else {
            rng.random_range(0..n)
        };
        chosen.push(next);
    }
    chosen
        .iter()
        .flat_map(|&c| points[c * d..(c + 1) * d].to_vec())
        .collect()
}

/// Strata of every geo of `train` (the selection-training period): features,
/// standardise, k-means++ and `steps` Lloyd steps.
pub fn cluster_geos<R: Rng + ?Sized>(
    rng: &mut R,
    train: &Panel,
    k: usize,
    steps: usize,
) -> Vec<u32> {
    let feats = standardize(&geo_features(train), N_FEATURES);
    let init = kmeans_plus_plus(rng, &feats, N_FEATURES, k.min(train.n_geo()).max(1));
    kmeans_optimize(&feats, N_FEATURES, &init, steps).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtw_known_values() {
        assert_eq!(dtw(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 0.0);
        // tslearn.metrics.dtw([1, 2, 3], [2, 2, 2, 4]) = sqrt(2)
        assert!((dtw(&[1.0, 2.0, 3.0], &[2.0, 2.0, 2.0, 4.0]) - 2f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn kmeans_separates_two_blobs() {
        let pts = [0.0, 0.0, 0.1, 0.0, 10.0, 10.0, 10.1, 10.0];
        let (_, labels) = kmeans_optimize(&pts, 2, &[0.0, 0.0, 10.0, 10.0], 3);
        assert_eq!(labels, vec![0, 0, 1, 1]);
    }
}

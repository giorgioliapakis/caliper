//! Are the ranks uniform? Tests for SBC rank statistics.
//!
//! A rank is the number of the `L` posterior draws that fall below the value drawn
//! from the prior, so it takes one of `L + 1` values, `0..=L`. If the posterior is
//! right, every value is equally likely (Talts et al. 2018). The tests here:
//!
//! - **ECDF band** (Säilynoja, Bürkner and Vehtari 2022, "Graphical test for
//!   discrete uniformity and its applications in goodness-of-fit evaluation and
//!   multiple sample comparison", *Statistics and Computing* 32): the empirical CDF
//!   of the ranks against the uniform one, with a band that holds the whole curve
//!   with probability `1 - alpha` (simultaneous, not pointwise). The band's level
//!   `gamma` and the test's p-value are calibrated by simulating uniform ranks.
//! - **Chi-square** on binned ranks.
//! - **Two moment tests** that say *how* ranks fail: the mean rank (bias) and the
//!   spread of ranks around the middle (dispersion: ranks piled at both ends mean
//!   the posterior is too narrow; ranks piled in the middle mean it is too wide).
//! - **Interval coverage**: how often the prior draw falls inside the posterior's
//!   central 50/80/90/95% interval, against what the discrete ranks imply exactly.
//!
//! Many quantities are tested at once, so [`holm`] adjusts p-values for that.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use statrs::distribution::{Binomial, ChiSquared, ContinuousCDF, DiscreteCDF};

use crate::SbcError;

/// Simulations used to calibrate the ECDF band's level and p-value.
pub const DEFAULT_ECDF_SIMS: usize = 10_000;
/// Most evaluation points on the ECDF (Säilynoja et al. use at most 100 for SBC).
pub const MAX_ECDF_POINTS: usize = 100;

/// A simultaneous `1 - alpha` band for the ECDF of `n` ranks with `n_values`
/// possible values, as ECDF minus the uniform CDF (the "ECDF difference" plot).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcdfBand {
    pub n: usize,
    pub n_values: usize,
    pub alpha: f64,
    /// Thresholds j: the ECDF is evaluated as the share of ranks below j.
    pub thresholds: Vec<usize>,
    /// The uniform CDF at each threshold, j / n_values.
    pub expected: Vec<f64>,
    /// The band's per-point two-sided level (Säilynoja's adjusted gamma).
    pub gamma: f64,
    /// Band edges as ECDF minus uniform, at each threshold.
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub sims: usize,
    /// The simulated null distribution of the test statistic, sorted (not serialised).
    #[serde(skip)]
    null_stat: Vec<f64>,
    /// Binomial CDF per threshold: cdf[i][s] = P(S_i <= s).
    #[serde(skip)]
    cdf: Vec<Vec<f64>>,
}

/// One quantity's ranks against the ECDF band.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcdfResult {
    /// ECDF minus uniform at each band threshold.
    pub diff: Vec<f64>,
    /// Thresholds where the ECDF leaves the band.
    pub outside: Vec<usize>,
    /// The test statistic: the smallest two-sided binomial tail probability over thresholds.
    pub min_tail: f64,
    /// Probability of a statistic this small under uniformity (simulated).
    pub p_value: f64,
}

fn thresholds(n_values: usize) -> Vec<usize> {
    let inner = n_values.saturating_sub(1);
    if inner <= MAX_ECDF_POINTS {
        return (1..n_values).collect();
    }
    let k = MAX_ECDF_POINTS;
    let mut t: Vec<usize> = (1..=k)
        .map(|i| ((i as f64) * n_values as f64 / (k + 1) as f64).round() as usize)
        .filter(|&j| j >= 1 && j < n_values)
        .collect();
    t.dedup();
    t
}

/// Two-sided tail probability of a count `s` under a binomial with CDF table `cdf`.
#[inline]
fn tail(cdf: &[f64], s: usize) -> f64 {
    let below = cdf[s];
    let above = if s == 0 { 1.0 } else { 1.0 - cdf[s - 1] };
    (2.0 * below.min(above)).min(1.0)
}

impl EcdfBand {
    /// The band for `n` ranks with `n_values` possible values, calibrated by `sims`
    /// simulations of uniform ranks (deterministic for a seed).
    pub fn new(
        n: usize,
        n_values: usize,
        alpha: f64,
        sims: usize,
        seed: u64,
    ) -> Result<Self, SbcError> {
        if n == 0 || n_values < 2 {
            return Err(SbcError::Invalid(
                "the ECDF band needs ranks with at least two possible values".into(),
            ));
        }
        if !(alpha > 0.0 && alpha < 1.0) || sims < 100 {
            return Err(SbcError::Invalid(
                "alpha must be in (0, 1) and sims at least 100".into(),
            ));
        }
        let th = thresholds(n_values);
        let expected: Vec<f64> = th.iter().map(|&j| j as f64 / n_values as f64).collect();
        let cdf: Vec<Vec<f64>> = expected
            .iter()
            .map(|&p| {
                let b = Binomial::new(p, n as u64).expect("valid binomial");
                (0..=n).map(|s| b.cdf(s as u64)).collect()
            })
            .collect();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut counts = vec![0usize; n_values];
        let mut null_stat = Vec::with_capacity(sims);
        for _ in 0..sims {
            counts.iter_mut().for_each(|c| *c = 0);
            for _ in 0..n {
                counts[rng.random_range(0..n_values)] += 1;
            }
            null_stat.push(min_tail_of_counts(&counts, &th, &cdf));
        }
        null_stat.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        // gamma: the alpha quantile of the statistic, so that P(stat < gamma) <= alpha.
        let gamma = null_stat[((alpha * sims as f64).floor() as usize).min(sims - 1)];
        let mut lower = Vec::with_capacity(th.len());
        let mut upper = Vec::with_capacity(th.len());
        for (i, &p) in expected.iter().enumerate() {
            let inside: Vec<usize> = (0..=n).filter(|&s| tail(&cdf[i], s) >= gamma).collect();
            let (lo, hi) = match (inside.first(), inside.last()) {
                (Some(&lo), Some(&hi)) => (lo, hi),
                _ => (0, n),
            };
            lower.push(lo as f64 / n as f64 - p);
            upper.push(hi as f64 / n as f64 - p);
        }
        Ok(EcdfBand {
            n,
            n_values,
            alpha,
            thresholds: th,
            expected,
            gamma,
            lower,
            upper,
            sims,
            null_stat,
            cdf,
        })
    }

    /// Test `ranks` (each in `0..n_values`; there must be exactly `n`).
    pub fn test(&self, ranks: &[usize]) -> Result<EcdfResult, SbcError> {
        if ranks.len() != self.n {
            return Err(SbcError::Invalid(format!(
                "the band is for {} ranks, got {}",
                self.n,
                ranks.len()
            )));
        }
        let counts = histogram(ranks, self.n_values)?;
        let min_tail = min_tail_of_counts(&counts, &self.thresholds, &self.cdf);
        let mut cum = 0usize;
        let mut j_prev = 0usize;
        let mut diff = Vec::with_capacity(self.thresholds.len());
        let mut outside = Vec::new();
        for (i, &j) in self.thresholds.iter().enumerate() {
            cum += counts[j_prev..j].iter().sum::<usize>();
            j_prev = j;
            diff.push(cum as f64 / self.n as f64 - self.expected[i]);
            if tail(&self.cdf[i], cum) < self.gamma {
                outside.push(j);
            }
        }
        let below = self.null_stat.partition_point(|&x| x <= min_tail);
        Ok(EcdfResult {
            diff,
            outside,
            min_tail,
            p_value: (1 + below) as f64 / (self.sims + 1) as f64,
        })
    }
}

fn min_tail_of_counts(counts: &[usize], th: &[usize], cdf: &[Vec<f64>]) -> f64 {
    let mut cum = 0usize;
    let mut j_prev = 0usize;
    let mut m = 1.0f64;
    for (i, &j) in th.iter().enumerate() {
        cum += counts[j_prev..j].iter().sum::<usize>();
        j_prev = j;
        m = m.min(tail(&cdf[i], cum));
    }
    m
}

/// Counts of each rank value.
pub fn histogram(ranks: &[usize], n_values: usize) -> Result<Vec<usize>, SbcError> {
    let mut c = vec![0usize; n_values];
    for &r in ranks {
        if r >= n_values {
            return Err(SbcError::Invalid(format!(
                "rank {r} is outside 0..{n_values}"
            )));
        }
        c[r] += 1;
    }
    Ok(c)
}

/// Pearson's chi-square test of uniformity on ranks grouped into `bins` bins of
/// (nearly) equal width; expected counts are exact for uneven bins.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChiSquare {
    pub bins: usize,
    pub statistic: f64,
    pub df: usize,
    pub p_value: f64,
}

/// Bins for `n` ranks with `n_values` values: at most 20, at least about 5 expected
/// ranks per bin, at least 2.
pub fn default_bins(n: usize, n_values: usize) -> usize {
    (n / 5).clamp(2, 20).min(n_values)
}

pub fn chi_square(ranks: &[usize], n_values: usize, bins: usize) -> Result<ChiSquare, SbcError> {
    if bins < 2 || bins > n_values || ranks.is_empty() {
        return Err(SbcError::Invalid(format!(
            "chi-square needs 2..={n_values} bins and some ranks (got {bins} bins)"
        )));
    }
    let counts = histogram(ranks, n_values)?;
    let n = ranks.len() as f64;
    let mut stat = 0.0;
    for b in 0..bins {
        let lo = b * n_values / bins;
        let hi = (b + 1) * n_values / bins;
        let obs: usize = counts[lo..hi].iter().sum();
        let exp = n * (hi - lo) as f64 / n_values as f64;
        stat += (obs as f64 - exp).powi(2) / exp;
    }
    let df = bins - 1;
    let p = 1.0 - ChiSquared::new(df as f64).expect("df > 0").cdf(stat);
    Ok(ChiSquare {
        bins,
        statistic: stat,
        df,
        p_value: p.clamp(0.0, 1.0),
    })
}

/// Exact moments of u = r / (n_values - 1) under the discrete uniform on `0..n_values`:
/// (E[u], Var[u], Var[(u - 1/2)^2]).
fn uniform_moments(n_values: usize) -> (f64, f64, f64) {
    let l = (n_values - 1) as f64;
    let k = n_values as f64;
    let mut m2 = 0.0;
    let mut m4 = 0.0;
    for r in 0..n_values {
        let d = r as f64 / l - 0.5;
        m2 += d * d;
        m4 += d * d * d * d;
    }
    m2 /= k;
    m4 /= k;
    (0.5, m2, m4 - m2 * m2)
}

/// Standard normal two-sided p-value.
fn two_sided(z: f64) -> f64 {
    let n = statrs::distribution::Normal::standard();
    (2.0 * (1.0 - n.cdf(z.abs()))).clamp(0.0, 1.0)
}

/// How ranks fail: bias (mean rank) and dispersion (spread around the middle).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Moments {
    /// Mean of r / L; 0.5 when calibrated.
    pub mean_rank: f64,
    /// z of the mean rank. Positive: the prior draw tends to lie above the posterior,
    /// so the posterior sits too low (underestimates); negative: too high.
    pub bias_z: f64,
    pub bias_p: f64,
    /// Mean of (r / L - 1/2)^2 over its uniform value (1 when calibrated).
    pub spread_ratio: f64,
    /// z of the spread. Positive: ranks pile at both ends, the posterior is too narrow
    /// (overconfident); negative: ranks pile in the middle, it is too wide.
    pub dispersion_z: f64,
    pub dispersion_p: f64,
}

pub fn moments(ranks: &[usize], n_values: usize) -> Result<Moments, SbcError> {
    if ranks.is_empty() || n_values < 2 {
        return Err(SbcError::Invalid(
            "moments need ranks with 2+ values".into(),
        ));
    }
    histogram(ranks, n_values)?;
    let (mu, v, vd) = uniform_moments(n_values);
    let n = ranks.len() as f64;
    let l = (n_values - 1) as f64;
    let mean = ranks.iter().map(|&r| r as f64 / l).sum::<f64>() / n;
    let spread = ranks
        .iter()
        .map(|&r| (r as f64 / l - 0.5).powi(2))
        .sum::<f64>()
        / n;
    let bias_z = (mean - mu) / (v / n).sqrt();
    let dispersion_z = (spread - v) / (vd / n).sqrt();
    Ok(Moments {
        mean_rank: mean,
        bias_z,
        bias_p: two_sided(bias_z),
        spread_ratio: spread / v,
        dispersion_z,
        dispersion_p: two_sided(dispersion_z),
    })
}

/// How often the prior draw lay inside the posterior's central interval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Coverage {
    /// Nominal level, e.g. 0.9.
    pub level: f64,
    /// Share of ranks inside, with a 95% Wilson interval.
    pub observed: f64,
    pub low: f64,
    pub high: f64,
    /// What calibrated ranks give exactly (the nominal level up to discreteness).
    pub expected: f64,
}

/// Coverage at `level`: the prior draw is inside the central interval when the share
/// of posterior draws below it, r / L, is within [(1 - level) / 2, (1 + level) / 2].
pub fn coverage(ranks: &[usize], n_values: usize, level: f64) -> Result<Coverage, SbcError> {
    if ranks.is_empty() || n_values < 2 || !(level > 0.0 && level < 1.0) {
        return Err(SbcError::Invalid(
            "coverage needs ranks and a level in (0, 1)".into(),
        ));
    }
    histogram(ranks, n_values)?;
    let l = (n_values - 1) as f64;
    let (lo, hi) = ((1.0 - level) / 2.0, (1.0 + level) / 2.0);
    let inside = |r: usize| {
        let u = r as f64 / l;
        u >= lo - 1e-12 && u <= hi + 1e-12
    };
    let expected = (0..n_values).filter(|&r| inside(r)).count() as f64 / n_values as f64;
    let k = ranks.iter().filter(|&&r| inside(r)).count() as f64;
    let n = ranks.len() as f64;
    let p = k / n;
    // Wilson score interval, 95%.
    let z = 1.959_963_984_540_054;
    let den = 1.0 + z * z / n;
    let centre = (p + z * z / (2.0 * n)) / den;
    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / den;
    Ok(Coverage {
        level,
        observed: p,
        low: (centre - half).max(0.0),
        high: (centre + half).min(1.0),
        expected,
    })
}

/// Holm's step-down adjustment: adjusted p-values controlling the family-wise error
/// rate (the chance of flagging any calibrated quantity) at the level they're read at.
pub fn holm(p: &[f64]) -> Vec<f64> {
    let m = p.len();
    let mut idx: Vec<usize> = (0..m).collect();
    idx.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).expect("finite p-values"));
    let mut out = vec![0.0; m];
    let mut run = 0.0f64;
    for (k, &i) in idx.iter().enumerate() {
        let adj = ((m - k) as f64 * p[i]).min(1.0);
        run = run.max(adj);
        out[i] = run;
    }
    out
}

/// The rank of `truth` among `draws`: how many draws lie below it, with ties broken
/// uniformly at random (so ties don't bias the rank).
pub fn rank_of<R: Rng + ?Sized>(truth: f64, draws: &[f64], rng: &mut R) -> usize {
    let mut below = 0usize;
    let mut ties = 0usize;
    for &d in draws {
        if d < truth {
            below += 1;
        } else if d == truth {
            ties += 1;
        }
    }
    if ties > 0 {
        below + rng.random_range(0..=ties)
    } else {
        below
    }
}

/// `l` indices spread evenly over `0..n` (thinning a chain-major draw array).
pub fn thin_indices(n: usize, l: usize) -> Vec<usize> {
    (0..l).map(|k| k * n / l).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn holm_matches_hand_computation() {
        let adj = holm(&[0.01, 0.04, 0.03, 0.2]);
        // sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> max 0.09, 0.2*1 -> 0.2
        assert_relative_eq!(adj[0], 0.04, epsilon = 1e-12);
        assert_relative_eq!(adj[2], 0.09, epsilon = 1e-12);
        assert_relative_eq!(adj[1], 0.09, epsilon = 1e-12);
        assert_relative_eq!(adj[3], 0.2, epsilon = 1e-12);
    }

    #[test]
    fn uniform_moments_are_exact() {
        // two values {0, 1}: u in {0, 1}, (u - 1/2)^2 = 1/4 always
        let (_, v, vd) = uniform_moments(2);
        assert_relative_eq!(v, 0.25, epsilon = 1e-15);
        assert_relative_eq!(vd, 0.0, epsilon = 1e-15);
        // many values: the continuous limits 1/12 and 1/180
        let (_, v, vd) = uniform_moments(100_001);
        assert_relative_eq!(v, 1.0 / 12.0, max_relative = 1e-4);
        assert_relative_eq!(vd, 1.0 / 180.0, max_relative = 1e-4);
    }

    #[test]
    fn coverage_expected_counts_discrete_values() {
        // L = 9 (10 values): u = r / 9; the central 50% is u in [0.25, 0.75] -> r = 3..=6
        let c = coverage(&[0, 3, 6, 9], 10, 0.5).unwrap();
        assert_relative_eq!(c.expected, 0.4, epsilon = 1e-12);
        assert_relative_eq!(c.observed, 0.5, epsilon = 1e-12);
    }

    #[test]
    fn chi_square_uneven_bins_have_exact_expectations() {
        // perfectly uniform counts: statistic 0 for any binning
        let ranks: Vec<usize> = (0..7).cycle().take(70).collect();
        for b in 2..=7 {
            let c = chi_square(&ranks, 7, b).unwrap();
            assert!(c.statistic.abs() < 1e-12, "bins {b}: {}", c.statistic);
            assert_relative_eq!(c.p_value, 1.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn ranks_break_ties_at_random() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        assert_eq!(rank_of(1.5, &[0.0, 1.0, 2.0], &mut rng), 2);
        let mut seen = [false; 4];
        for _ in 0..200 {
            seen[rank_of(1.0, &[1.0, 1.0, 1.0], &mut rng)] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn thinning_spreads_evenly() {
        assert_eq!(thin_indices(10, 5), vec![0, 2, 4, 6, 8]);
        assert_eq!(thin_indices(2000, 99).len(), 99);
        assert_eq!(*thin_indices(2000, 99).last().unwrap(), 98 * 2000 / 99);
    }
}

//! Potential scale reduction factor (R-hat).
//!
//! Ported from arviz-stats 1.3.3 `_rhat`, `_rhat_rank`, `_rhat_z_scale`,
//! `_rhat_folded`, `_rhat_split` (Apache-2.0) and posterior `rhat`
//! (BSD-3-Clause); method from Vehtari et al. (2021).

use crate::draws::{Draws, Mat, not_valid, split_chains};
use crate::stats::{mean, median, var, z_scale};

/// Gelman–Rubin R-hat of a (chains × draws) matrix, as in arviz `_rhat`.
pub(crate) fn rhat_core(m: &Mat) -> f64 {
    let n = m.cols as f64;
    let chain_mean: Vec<f64> = (0..m.rows).map(|r| mean(m.row(r))).collect();
    let chain_var: Vec<f64> = (0..m.rows).map(|r| var(m.row(r), 1)).collect();
    let between = n * var(&chain_mean, 1);
    let within = mean(&chain_var);
    ((between / within + n - 1.0) / n).sqrt()
}

fn split(d: Draws<'_>) -> Option<Mat> {
    if not_valid(d, 2) {
        None
    } else {
        Some(split_chains(&Mat::from(d)))
    }
}

/// Fold split chains around their median: |x - median|.
fn fold(m: &Mat) -> Mat {
    let med = median(&m.data);
    m.map(|x| (x - med).abs())
}

/// Bulk R-hat: split R-hat of the rank-normalised draws.
/// NaN with fewer than 2 chains, fewer than 4 draws, or any NaN.
pub fn rhat_bulk(d: Draws<'_>) -> f64 {
    split(d).map_or(f64::NAN, |s| rhat_core(&z_scale(&s)))
}

/// Tail R-hat: split R-hat of the rank-normalised folded draws.
///
/// Folding is done after splitting, around the median of the split chains,
/// as arviz-stats does. posterior folds before splitting; the two agree
/// whenever the number of draws is even.
pub fn rhat_tail(d: Draws<'_>) -> f64 {
    split(d).map_or(f64::NAN, |s| rhat_core(&z_scale(&fold(&s))))
}

/// Rank-normalised split R-hat: the larger of the bulk and tail R-hat
/// (arviz `rhat(method="rank")`, posterior `rhat`). This is the R-hat
/// reported by `summary`.
pub fn rhat(d: Draws<'_>) -> f64 {
    let Some(s) = split(d) else {
        return f64::NAN;
    };
    rhat_from_split(&s, &z_scale(&s))
}

/// Rank R-hat from the split chains and their rank-normalised values.
pub(crate) fn rhat_from_split(split: &Mat, z: &Mat) -> f64 {
    let bulk = rhat_core(z);
    let tail = rhat_core(&z_scale(&fold(split)));
    // Python's max(bulk, tail): returns bulk unless tail > bulk
    if tail > bulk { tail } else { bulk }
}

/// Classic split R-hat on the raw draws (arviz `method="split"`, posterior
/// `rhat_basic`).
pub fn rhat_split(d: Draws<'_>) -> f64 {
    split(d).map_or(f64::NAN, |s| rhat_core(&s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    fn normal(seed: u64, n: usize) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..n).map(|_| StandardNormal.sample(&mut rng)).collect()
    }

    #[test]
    fn mixed_chains_have_rhat_near_one() {
        let x = normal(1, 4 * 2000);
        let r = rhat(Draws::new(&x, 4, 2000).unwrap());
        assert!((r - 1.0).abs() < 0.01, "{r}");
    }

    #[test]
    fn shifted_chain_is_flagged() {
        let mut x = normal(2, 4 * 1000);
        x[..1000].iter_mut().for_each(|v| *v += 2.0);
        let d = Draws::new(&x, 4, 1000).unwrap();
        assert!(rhat(d) > 1.1);
        assert!(rhat_bulk(d) > 1.1);
        assert!(rhat_split(d) > 1.1);
    }

    #[test]
    fn scale_difference_shows_in_tail_rhat() {
        let mut x = normal(3, 4 * 1000);
        x[..1000].iter_mut().for_each(|v| *v *= 4.0);
        let d = Draws::new(&x, 4, 1000).unwrap();
        assert!(rhat_tail(d) > rhat_bulk(d));
        assert_eq!(rhat(d), rhat_tail(d));
    }

    #[test]
    fn edge_cases_follow_arviz() {
        let x = normal(4, 1000);
        assert!(rhat(Draws::new(&x, 1, 1000).unwrap()).is_nan(), "one chain");
        assert!(rhat(Draws::new(&x[..6], 2, 3).unwrap()).is_nan(), "3 draws");
        let c = vec![1.0; 40];
        assert!(rhat(Draws::new(&c, 2, 20).unwrap()).is_nan(), "constant");
    }
}

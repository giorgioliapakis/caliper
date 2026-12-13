//! Model comparison by elpd differences (Vehtari, Gelman and Gabry 2017,
//! section 5.2), as in arviz-stats 1.3.3 `compare` (Apache-2.0).
//!
//! The standard error of a difference is `sqrt(n * var(d, ddof = 1))` over
//! the pointwise differences `d`, as in the paper and R loo's `loo_compare`.
//! arviz-stats uses `ddof = 0` here (its `se` of a single elpd uses
//! `ddof = 1`); the two differ by a factor `sqrt(n / (n - 1))`.

use serde::{Deserialize, Serialize};

use crate::error::LooError;

/// `(sum(a - b), sqrt(n var(a - b, ddof = 1)))` over pointwise elpds.
pub fn elpd_diff(a: &[f64], b: &[f64]) -> Result<(f64, f64), LooError> {
    if a.len() != b.len() {
        return Err(LooError::Invalid(format!(
            "models have different numbers of observations: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let n = a.len();
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let sum: f64 = d.iter().sum();
    if n < 2 {
        return Ok((sum, 0.0));
    }
    let nf = n as f64;
    let mean = sum / nf;
    let ss: f64 = d.iter().map(|v| (v - mean) * (v - mean)).sum();
    Ok((sum, (nf * ss / (nf - 1.0)).sqrt()))
}

/// Totals within this relative distance of the best count as tied with it.
pub const TIE_RTOL: f64 = 1e-12;

/// One model in a comparison table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareRow {
    /// Index of the model in the input.
    pub model: usize,
    /// 0 is the best (highest elpd).
    pub rank: usize,
    pub elpd: f64,
    /// `elpd - elpd(best)`: 0 for the best model, negative otherwise.
    pub elpd_diff: f64,
    /// Standard error of `elpd_diff` (0 for the best model).
    pub se_diff: f64,
}

/// Rank models by total elpd (ties within [`TIE_RTOL`] keep input order) and difference each
/// against the best. `pointwise[k]` holds model k's pointwise elpd.
pub fn compare(pointwise: &[&[f64]]) -> Result<Vec<CompareRow>, LooError> {
    if pointwise.is_empty() {
        return Err(LooError::TooFew {
            what: "models",
            min: 1,
            got: 0,
        });
    }
    let totals: Vec<f64> = pointwise.iter().map(|p| p.iter().sum()).collect();
    if let Some(index) = totals.iter().position(|v| !v.is_finite()) {
        return Err(LooError::NonFinite {
            what: "elpd",
            index,
            value: totals[index],
        });
    }
    // The best model is the first (in input order) whose total is within
    // rounding of the maximum, so that exact ties don't depend on the order
    // the sums were accumulated in. The rest are ranked by total (stable).
    let max = totals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tie = TIE_RTOL * max.abs().max(1.0);
    let best = (0..totals.len())
        .find(|&k| totals[k] >= max - tie)
        .expect("a maximum exists");
    let mut order: Vec<usize> = (0..pointwise.len()).filter(|&k| k != best).collect();
    order.sort_by(|&a, &b| totals[b].total_cmp(&totals[a]));
    order.insert(0, best);
    order
        .iter()
        .enumerate()
        .map(|(rank, &k)| {
            let (d, se) = if k == best {
                (0.0, 0.0)
            } else {
                elpd_diff(pointwise[k], pointwise[best])?
            };
            Ok(CompareRow {
                model: k,
                rank,
                elpd: totals[k],
                elpd_diff: d,
                se_diff: se,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_and_differences() {
        let a = [-1.0, -2.0, -1.5];
        let b = [-1.1, -1.9, -1.4];
        let c = [-3.0, -3.0, -3.0];
        let t = compare(&[&a, &b, &c]).unwrap();
        assert_eq!(t[0].model, 1);
        assert_eq!(t[1].model, 0);
        assert_eq!(t[2].model, 2);
        assert_eq!(t[0].elpd_diff, 0.0);
        assert!((t[1].elpd_diff - (-4.5 + 4.4)).abs() < 1e-12);
        let (d, se) = elpd_diff(&a, &b).unwrap();
        assert!((d + 0.1).abs() < 1e-12);
        // diffs 0.1, -0.1, -0.1: mean -1/30, ss = 0.0266.., var = ss/2
        let diffs = [0.1, -0.1, -0.1];
        let m: f64 = diffs.iter().sum::<f64>() / 3.0;
        let ss: f64 = diffs.iter().map(|v| (v - m) * (v - m)).sum();
        assert!((se - (3.0 * ss / 2.0).sqrt()).abs() < 1e-12);
        assert!(elpd_diff(&a, &[1.0]).is_err());
    }

    #[test]
    fn rounding_ties_keep_input_order() {
        // same total up to summation order
        let a = [0.1, 0.2, 0.3];
        let b = [0.3, 0.2, 0.1];
        assert_ne!(
            a.iter().sum::<f64>().to_bits(),
            b.iter().sum::<f64>().to_bits()
        );
        assert_eq!(compare(&[&a, &b]).unwrap()[0].model, 0);
        assert_eq!(compare(&[&b, &a]).unwrap()[0].model, 0);
    }
}

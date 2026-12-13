//! Basic statistics written to follow numpy's arithmetic closely (pairwise
//! summation, the `linear` quantile method), so results agree with the
//! references to rounding error.

use crate::draws::Mat;
use crate::special::ndtri;

/// numpy's pairwise summation (`pairwise_sum` in `loops_utils.h.src`):
/// blocks of up to 128 values summed with 8 accumulators, larger inputs split
/// in two. Error grows as O(log n) rather than O(n).
pub(crate) fn pairwise_sum_by(n: usize, f: &impl Fn(usize) -> f64) -> f64 {
    fn rec(off: usize, n: usize, f: &impl Fn(usize) -> f64) -> f64 {
        if n < 8 {
            let mut res = 0.0;
            for i in 0..n {
                res += f(off + i);
            }
            res
        } else if n <= 128 {
            let mut r = [0.0; 8];
            for (j, rj) in r.iter_mut().enumerate() {
                *rj = f(off + j);
            }
            let mut i = 8;
            while i < n - (n % 8) {
                for (j, rj) in r.iter_mut().enumerate() {
                    *rj += f(off + i + j);
                }
                i += 8;
            }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                res += f(off + i);
                i += 1;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            rec(off, n2, f) + rec(off + n2, n - n2, f)
        }
    }
    rec(0, n, f)
}

pub(crate) fn sum(x: &[f64]) -> f64 {
    pairwise_sum_by(x.len(), &|i| x[i])
}

/// Arithmetic mean (NaN for empty input, like numpy).
pub(crate) fn mean(x: &[f64]) -> f64 {
    sum(x) / x.len() as f64
}

/// Variance with `ddof` degrees of freedom removed, two-pass like `np.var`.
pub(crate) fn var(x: &[f64], ddof: usize) -> f64 {
    let m = mean(x);
    let ss = pairwise_sum_by(x.len(), &|i| {
        let d = x[i] - m;
        d * d
    });
    ss / (x.len() as f64 - ddof as f64)
}

/// Integer key whose order is `f64::total_cmp` order (sorting integers is
/// several times faster than sorting floats with a comparator).
#[inline]
fn order_key(x: f64) -> i64 {
    let b = x.to_bits() as i64;
    b ^ ((((b >> 63) as u64) >> 1) as i64)
}

/// Sort ascending with NaN last, like `np.sort`.
pub(crate) fn sorted(x: &[f64]) -> Vec<f64> {
    if x.iter().any(|v| v.is_nan()) {
        let mut v = x.to_vec();
        v.sort_unstable_by(|a, b| match (a.is_nan(), b.is_nan()) {
            (false, false) => a.total_cmp(b),
            (a_nan, b_nan) => a_nan.cmp(&b_nan),
        });
        return v;
    }
    let mut keys: Vec<i64> = x.iter().map(|&v| order_key(v)).collect();
    keys.sort_unstable();
    keys.into_iter()
        .map(|k| f64::from_bits((k ^ ((((k >> 63) as u64) >> 1) as i64)) as u64))
        .collect()
}

/// Median of NaN-free data without a full sort (same value as `np.median`).
pub(crate) fn median(x: &[f64]) -> f64 {
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut keys: Vec<i64> = x.iter().map(|&v| order_key(v)).collect();
    let from_key = |k: i64| f64::from_bits((k ^ ((((k >> 63) as u64) >> 1) as i64)) as u64);
    let (lower, &mut hi, _) = keys.select_nth_unstable(n / 2);
    let hi = from_key(hi);
    if n % 2 == 1 {
        hi
    } else {
        let lo = from_key(*lower.iter().max().expect("n >= 2"));
        (lo + hi) / 2.0
    }
}

/// numpy `quantile(..., method="linear")` (Hyndman & Fan type 7, also R's
/// default) on already-sorted data, including numpy's `_lerp`.
pub(crate) fn quantile_sorted(s: &[f64], q: f64) -> f64 {
    let n = s.len();
    if n == 0 || q.is_nan() || s.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let virt = (n - 1) as f64 * q;
    let (prev, next, prev_f) = if virt >= (n - 1) as f64 {
        // numpy sets both indexes to -1 (the last element)
        (n - 1, n - 1, -1.0)
    } else if virt < 0.0 {
        (0, 0, 0.0)
    } else {
        let p = virt.floor();
        (p as usize, p as usize + 1, p)
    };
    let gamma = virt - prev_f;
    let (a, b) = (s[prev], s[next]);
    let diff = b - a;
    if gamma >= 0.5 {
        b - diff * (1.0 - gamma)
    } else {
        a + diff * gamma
    }
}

/// Ranks 1..n with ties given their average rank
/// (`scipy.stats.rankdata(method="average")`, R `rank(ties="average")`).
pub(crate) fn rank_average(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut pairs: Vec<(i64, usize)> = x.iter().map(|&v| order_key(v)).zip(0..n).collect();
    pairs.sort_unstable_by_key(|p| p.0);
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && pairs[j + 1].0 == pairs[i].0 {
            j += 1;
        }
        let r = 0.5 * ((i + 1) as f64 + (j + 1) as f64);
        for &(_, k) in &pairs[i..=j] {
            ranks[k] = r;
        }
        i = j + 1;
    }
    ranks
}

/// Rank-normalise: average ranks, Blom's (1958) offset c = 3/8, then the
/// normal quantile (arviz `_z_scale`, posterior `z_scale`).
pub(crate) fn z_scale(m: &Mat) -> Mat {
    let ranks = rank_average(&m.data);
    let c = 3.0 / 8.0;
    let denom = (ranks.len() as f64 - 2.0 * c) + 1.0;
    Mat {
        data: ranks.iter().map(|&r| ndtri((r - c) / denom)).collect(),
        rows: m.rows,
        cols: m.cols,
    }
}

/// Highest density interval by the "nearest" method of arviz-stats
/// (`_hdi_linear_nearest_common`): the narrowest window of sorted draws that
/// holds `prob` of them. Like arviz with `skipna=False`, NaNs (sorted last)
/// are not removed, so a NaN width wins `argmin` and the upper bound is NaN.
pub(crate) fn hdi_nearest_sorted(s: &[f64], prob: f64) -> (f64, f64) {
    let n = s.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let k = ((prob * n as f64).floor() as usize).min(n - 1);
    let mut best = 0;
    let mut best_w = f64::INFINITY;
    for i in 0..n - k {
        let w = s[i + k] - s[i];
        // np.argmin: first minimum; a NaN width (inf - inf) wins like in numpy
        if w.is_nan() {
            best = i;
            break;
        }
        if w < best_w {
            best_w = w;
            best = i;
        }
    }
    (s[best], s[best + k])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_matches_numpy_linear() {
        let s = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(quantile_sorted(&s, 0.0), 1.0);
        assert_eq!(quantile_sorted(&s, 1.0), 8.0);
        assert_eq!(quantile_sorted(&s, 0.5), 3.0);
        // np.quantile([1,2,4,8], 0.9) == 6.8
        assert!((quantile_sorted(&s, 0.9) - 6.8).abs() < 1e-15);
    }

    #[test]
    fn ranks_average_ties() {
        assert_eq!(
            rank_average(&[3.0, 1.0, 3.0, 2.0]),
            vec![3.5, 1.0, 3.5, 2.0]
        );
        let x = [-0.5, f64::NEG_INFINITY, 2.0, -3.0];
        assert_eq!(rank_average(&x), vec![3.0, 1.0, 4.0, 2.0]);
    }

    #[test]
    fn sorting_and_median() {
        let x = [3.0, -1.0, f64::INFINITY, -0.0, 0.5, -7.25];
        assert_eq!(sorted(&x), vec![-7.25, -1.0, -0.0, 0.5, 3.0, f64::INFINITY]);
        assert_eq!(median(&x), 0.25);
        assert_eq!(median(&x[..5]), 0.5);
    }

    #[test]
    fn pairwise_sum_is_exact_on_integers() {
        let x: Vec<f64> = (1..=1000).map(f64::from).collect();
        assert_eq!(sum(&x), 500_500.0);
        assert_eq!(var(&[1.0, 2.0, 3.0, 4.0], 1), 5.0 / 3.0);
    }

    #[test]
    fn hdi_picks_narrowest_window() {
        let s = [0.0, 1.0, 1.1, 1.2, 1.3, 5.0];
        assert_eq!(hdi_nearest_sorted(&s, 0.5), (1.0, 1.3));
        let with_nan = sorted(&[1.0, f64::NAN, 0.0, 2.0, 1.5]);
        // windows of 2 steps: widths 1.5, 1.0, NaN -> np.argmin picks the NaN
        let (lo, hi) = hdi_nearest_sorted(&with_nan, 0.5);
        assert_eq!(lo, 1.5);
        assert!(hi.is_nan());
    }
}

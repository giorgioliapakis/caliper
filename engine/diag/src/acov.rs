//! Autocovariance by FFT, averaged across chains.
//!
//! Port of arviz-stats `_CoreBase.autocov`: centre each chain, zero-pad to a
//! power of two of at least `2n` (so the circular correlation equals the
//! linear one), take |FFT|², invert, keep the first `n` lags and divide by
//! `n` (the biased estimator both references use).

use std::cell::RefCell;

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::draws::Mat;
use crate::stats::mean;

thread_local! {
    static PLANNER: RefCell<RealFftPlanner<f64>> = RefCell::new(RealFftPlanner::new());
}

/// FFT length: the smallest power of two at least `target` (at least 2).
/// Any length >= 2n gives the same autocovariance up to rounding; powers of
/// two were the fastest in realfft (2.1 us vs 5.7 us for 1024 vs 1000 points).
fn fft_len(target: usize) -> usize {
    target.max(2).next_power_of_two()
}

/// Mean over chains (rows) of each row's autocovariance at lags 0..cols.
pub(crate) fn mean_autocov(m: &Mat) -> Vec<f64> {
    let n = m.cols;
    let len = fft_len(2 * n);
    let (fwd, inv) = PLANNER.with(|p| {
        let mut p = p.borrow_mut();
        (p.plan_fft_forward(len), p.plan_fft_inverse(len))
    });
    let mut input = fwd.make_input_vec();
    let mut spec: Vec<Complex<f64>> = fwd.make_output_vec();
    let mut output = inv.make_output_vec();
    let mut scratch_f = fwd.make_scratch_vec();
    let mut scratch_i = inv.make_scratch_vec();
    // per-lag sums over chains; divided by the chain count at the end, like
    // np.mean(acov[:, t]) over a short column
    let mut acc = vec![0.0; n];
    let scale = 1.0 / len as f64;
    for r in 0..m.rows {
        let row = m.row(r);
        let mu = mean(row);
        input.iter_mut().for_each(|v| *v = 0.0);
        for (dst, &x) in input.iter_mut().zip(row) {
            *dst = x - mu;
        }
        fwd.process_with_scratch(&mut input, &mut spec, &mut scratch_f)
            .expect("fft lengths are fixed by the plan");
        for c in spec.iter_mut() {
            *c = Complex::new(c.norm_sqr(), 0.0);
        }
        // a real signal's spectrum has real DC and Nyquist terms; norm_sqr keeps them real
        inv.process_with_scratch(&mut spec, &mut output, &mut scratch_i)
            .expect("fft lengths are fixed by the plan");
        for (a, &o) in acc.iter_mut().zip(&output[..n]) {
            *a += (o * scale) / n as f64;
        }
    }
    let k = m.rows as f64;
    acc.iter_mut().for_each(|a| *a /= k);
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let mu = x.iter().sum::<f64>() / n as f64;
        (0..n)
            .map(|k| {
                (0..n - k)
                    .map(|i| (x[i] - mu) * (x[i + k] - mu))
                    .sum::<f64>()
                    / n as f64
            })
            .collect()
    }

    #[test]
    fn fft_lengths() {
        assert_eq!(fft_len(0), 2);
        assert_eq!(fft_len(7), 8);
        assert_eq!(fft_len(2048), 2048);
        assert_eq!(fft_len(2049), 4096);
    }

    #[test]
    fn fft_matches_direct_sum() {
        let x: Vec<f64> = (0..37).map(|i| ((i * 7919) % 101) as f64 / 10.0).collect();
        let m = Mat {
            data: x.clone(),
            rows: 1,
            cols: x.len(),
        };
        let a = mean_autocov(&m);
        let d = direct(&x);
        for (u, v) in a.iter().zip(&d) {
            assert!((u - v).abs() < 1e-12 * d[0], "{u} vs {v}");
        }
    }
}

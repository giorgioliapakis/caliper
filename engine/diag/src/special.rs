//! Special functions: the normal quantile function and the beta quantile.

/// Standard normal quantile function (inverse CDF).
///
/// Wichura (1988), "Algorithm AS 241: The percentage points of the normal
/// distribution", *Applied Statistics* 37(3), 477–484 (PPND16, accurate to
/// about 1 part in 10^16). This is the algorithm behind R's `qnorm`; scipy's
/// `ndtri` uses Cephes, which agrees to rounding error.
// Coefficients are written as published.
#[allow(clippy::excessive_precision, clippy::inconsistent_digit_grouping)]
pub(crate) fn ndtri(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q
            * (((((((r * 2509.080_928_730_122_7 + 33430.575_583_588_128) * r
                + 67265.770_927_008_7)
                * r
                + 45921.953_931_549_87)
                * r
                + 13731.693_765_509_461)
                * r
                + 1971.590_950_306_551_4)
                * r
                + 133.141_667_891_784_38)
                * r
                + 3.387_132_872_796_366_5)
            / (((((((r * 5226.495_278_852_546 + 28729.085_735_721_943) * r
                + 39307.895_800_092_71)
                * r
                + 21213.794_301_586_597)
                * r
                + 5394.196_021_424_751)
                * r
                + 687.187_007_492_057_9)
                * r
                + 42.313_330_701_600_91)
                * r
                + 1.0);
    }
    let mut r = if q < 0.0 { p } else { 1.0 - p };
    r = (-r.ln()).sqrt();
    let val = if r <= 5.0 {
        r -= 1.6;
        (((((((r * 7.745_450_142_783_414e-4 + 0.022_723_844_989_269_184) * r
            + 0.241_780_725_177_450_6)
            * r
            + 1.270_458_252_452_368_4)
            * r
            + 3.647_848_324_763_204_5)
            * r
            + 5.769_497_221_460_691)
            * r
            + 4.630_337_846_156_545)
            * r
            + 1.423_437_110_749_683_5)
            / (((((((r * 1.050_750_071_644_416_9e-9 + 5.475_938_084_995_345e-4) * r
                + 0.015_198_666_563_616_457)
                * r
                + 0.148_103_976_427_480_08)
                * r
                + 0.689_767_334_985_1)
                * r
                + 1.676_384_830_183_803_8)
                * r
                + 2.053_191_626_637_758_8)
                * r
                + 1.0)
    } else {
        r -= 5.0;
        (((((((r * 2.010_334_399_292_288_1e-7 + 2.711_555_568_743_487_6e-5) * r
            + 0.001_242_660_947_388_078_4)
            * r
            + 0.026_532_189_526_576_124)
            * r
            + 0.296_560_571_828_504_9)
            * r
            + 1.784_826_539_917_291_3)
            * r
            + 5.463_784_911_164_114)
            * r
            + 6.657_904_643_501_103)
            / (((((((r * 2.044_263_103_389_939_7e-15 + 1.421_511_758_316_446e-7) * r
                + 1.846_318_317_510_054_8e-5)
                * r
                + 7.868_691_311_456_133e-4)
                * r
                + 0.014_875_361_290_850_615)
                * r
                + 0.136_929_880_922_735_8)
                * r
                + 0.599_832_206_555_888)
                * r
                + 1.0)
    };
    if q < 0.0 { -val } else { val }
}

/// Quantile function of Beta(a, b) at probability `p` (scipy
/// `stats.beta.ppf`, R `qbeta`). NaN when the arguments are invalid.
///
/// Starts from statrs' AS 64 / AS 109 inverse and polishes with bisection on
/// the regularised incomplete beta function, so the result is accurate to a
/// few ulps (MCSE of quantiles only uses it through `floor`/`ceil` of
/// `ppf * n`).
pub(crate) fn beta_ppf(p: f64, a: f64, b: f64) -> f64 {
    use statrs::function::beta::{beta_reg, inv_beta_reg};
    if !(a > 0.0 && b > 0.0) || !(0.0..=1.0).contains(&p) || a.is_infinite() || b.is_infinite() {
        return f64::NAN;
    }
    if p == 0.0 || p == 1.0 {
        return p;
    }
    let x0 = inv_beta_reg(a, b, p);
    // Bracket the root around the starting point and bisect to full precision.
    let f = |x: f64| beta_reg(a, b, x) - p;
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    if x0.is_finite() && x0 > 0.0 && x0 < 1.0 {
        let fx = f(x0);
        if fx == 0.0 {
            return x0;
        }
        let mut step = (x0 * 1e-8).max(1e-300);
        if fx < 0.0 {
            lo = x0;
            loop {
                let cand = (x0 + step).min(1.0);
                if cand >= 1.0 || f(cand) >= 0.0 {
                    hi = cand;
                    break;
                }
                lo = cand;
                step *= 16.0;
            }
        } else {
            hi = x0;
            loop {
                let cand = (x0 - step).max(0.0);
                if cand <= 0.0 || f(cand) <= 0.0 {
                    lo = cand;
                    break;
                }
                hi = cand;
                step *= 16.0;
            }
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn ndtri_known_values() {
        assert_eq!(ndtri(0.5), 0.0);
        assert_relative_eq!(ndtri(0.975), 1.959_963_984_540_054, max_relative = 1e-15);
        assert_relative_eq!(ndtri(0.025), -1.959_963_984_540_054, max_relative = 1e-15);
        assert_relative_eq!(ndtri(0.841_344_746_068_542_9), 1.0, max_relative = 1e-14);
        assert_relative_eq!(ndtri(1e-10), -6.361_340_902_404_056, max_relative = 1e-14);
        assert_relative_eq!(ndtri(1e-300), -37.047_096_299_361_2, max_relative = 1e-12);
        // scipy.special.ndtri values
        for &(p, z) in &[
            (0.3, -0.524_400_512_708_040_9),
            (0.07, -1.475_791_028_179_170_4),
            (0.93, 1.475_791_028_179_171),
            (0.999, 3.090_232_306_167_813),
            (1e-5, -4.264_890_793_922_825),
            (1e-4, -3.719_016_485_455_680_4),
        ] {
            assert_relative_eq!(ndtri(p), z, max_relative = 2e-15);
        }
        assert!(ndtri(f64::NAN).is_nan() && ndtri(-0.1).is_nan());
        assert_eq!(ndtri(0.0), f64::NEG_INFINITY);
    }

    #[test]
    fn beta_ppf_inverts_cdf() {
        use statrs::function::beta::beta_reg;
        for &(a, b) in &[
            (1.0, 1.0),
            (21.0, 381.0),
            (381.0, 21.0),
            (0.5, 0.5),
            (2000.5, 3.2),
        ] {
            for &p in &[0.158_655_3, 0.841_344_7, 0.5, 1e-6] {
                let x = beta_ppf(p, a, b);
                assert!(
                    (beta_reg(a, b, x) - p).abs() < 1e-13,
                    "a={a} b={b} p={p} x={x}"
                );
            }
        }
        assert_relative_eq!(beta_ppf(0.3, 1.0, 1.0), 0.3, max_relative = 1e-15);
        // scipy.stats.beta.ppf(0.1586553, 21, 381); statrs' beta_reg is good to ~1e-14
        assert_relative_eq!(
            beta_ppf(0.158_655_3, 21.0, 381.0),
            0.041_217_627_138_297_463,
            max_relative = 1e-13
        );
        assert!(beta_ppf(0.3, f64::NAN, 1.0).is_nan());
    }
}

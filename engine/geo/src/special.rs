// Normal quantile: Cephes ndtri, Copyright 1984, 1995, 2000 Stephen L. Moshier (BSD-3-Clause, LICENSES/BSD-3-Clause-Cephes.txt).
// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Special functions: normal CDF and quantile, Student-t CDF and quantile.

use statrs::function::beta::beta_reg;

/// Standard normal CDF, structured as Cephes `ndtr` (what
/// `scipy.stats.norm.cdf` and `jax.scipy.stats.norm.cdf` compute): `erf`
/// near zero, `erfc` in the tails. `erf`/`erfc` come from `libm` (a port of
/// musl, accurate to about 1 ulp); statrs' are only good to ~1e-10.
pub fn norm_cdf(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a * std::f64::consts::FRAC_1_SQRT_2;
    let z = x.abs();
    if z < std::f64::consts::FRAC_1_SQRT_2 {
        0.5 + 0.5 * libm::erf(x)
    } else {
        let y = 0.5 * libm::erfc(z);
        if x > 0.0 { 1.0 - y } else { y }
    }
}

/// Standard normal quantile function (inverse CDF): Cephes `ndtri`
/// (Stephen L. Moshier, Cephes Math Library 2.x), the routine behind
/// `scipy.stats.norm.ppf` that meridian-geox and trimmed_match call, with
/// its evaluation order, so results agree with scipy to the last bit.
/// scipy's wheels evaluate the polynomials with fused multiply-adds, so the
/// Horner steps and the central `y + y t` use `mul_add` (bit-identical to
/// scipy 1.18 on macOS arm64 on 18,100 test points). The tail branch calls
/// the platform `log`, as scipy does, so other platforms can differ by one
/// unit in the last place on a few points (DECISIONS D93).
/// Coefficients from the Cephes source (as reproduced in JAX's
/// `jax/_src/scipy/special.py`, Apache-2.0).
#[allow(clippy::excessive_precision)]
pub fn norm_ppf(p: f64) -> f64 {
    const S2PI: f64 = 2.50662827463100050242e0;
    const EXP_M2: f64 = 0.13533528323661269189;
    const P0: [f64; 5] = [
        -5.99633501014107895267e1,
        9.80010754185999661536e1,
        -5.66762857469070293439e1,
        1.39312609387279679503e1,
        -1.23916583867381258016e0,
    ];
    const Q0: [f64; 8] = [
        1.95448858338141759834e0,
        4.67627912898881538453e0,
        8.63602421390890590575e1,
        -2.25462687854119370527e2,
        2.00260212380060660359e2,
        -8.20372256168333339912e1,
        1.59056225126211695515e1,
        -1.18331621121330003142e0,
    ];
    const P1: [f64; 9] = [
        4.05544892305962419923e0,
        3.15251094599893866154e1,
        5.71628192246421288162e1,
        4.40805073893200834700e1,
        1.46849561928858024014e1,
        2.18663306850790267539e0,
        -1.40256079171354495875e-1,
        -3.50424626827848203418e-2,
        -8.57456785154685413611e-4,
    ];
    const Q1: [f64; 8] = [
        1.57799883256466749731e1,
        4.53907635128879210584e1,
        4.13172038254672030440e1,
        1.50425385692907503408e1,
        2.50464946208309415979e0,
        -1.42182922854787788574e-1,
        -3.80806407691578277194e-2,
        -9.33259480895457427372e-4,
    ];
    const P2: [f64; 9] = [
        3.23774891776946035970e0,
        6.91522889068984211695e0,
        3.93881025292474443415e0,
        1.33303460815807542389e0,
        2.01485389549179081538e-1,
        1.23716634817820021358e-2,
        3.01581553508235416007e-4,
        2.65806974686737550832e-6,
        6.23974539184983293730e-9,
    ];
    const Q2: [f64; 8] = [
        6.02427039364742014255e0,
        3.67983563856160859403e0,
        1.37702099489081330271e0,
        2.16236993594496635890e-1,
        1.34204006088543189037e-2,
        3.28014464682127739104e-4,
        2.89247864745380683936e-6,
        6.79019408009981274425e-9,
    ];
    fn polevl(x: f64, c: &[f64]) -> f64 {
        c[1..].iter().fold(c[0], |a, &k| a.mul_add(x, k))
    }
    fn p1evl(x: f64, c: &[f64]) -> f64 {
        c[1..].iter().fold(x + c[0], |a, &k| a.mul_add(x, k))
    }
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let mut code = true;
    let mut y = p;
    if y > 1.0 - EXP_M2 {
        y = 1.0 - y;
        code = false;
    }
    if y > EXP_M2 {
        y -= 0.5;
        let y2 = y * y;
        let x = y.mul_add(y2 * polevl(y2, &P0) / p1evl(y2, &Q0), y);
        return x * S2PI;
    }
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &P1) / p1evl(z, &Q1)
    } else {
        z * polevl(z, &P2) / p1evl(z, &Q2)
    };
    let x = x0 - x1;
    if code { -x } else { x }
}

/// CDF of Student's t with `df` degrees of freedom, via the regularised
/// incomplete beta function.
pub fn t_cdf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    let tail = 0.5 * beta_reg(0.5 * df, 0.5, df / (df + x * x));
    if x > 0.0 { 1.0 - tail } else { tail }
}

/// Quantile of Student's t (scipy `stats.t.ppf`). Bisection on [`t_cdf`] to
/// full double precision, started from the normal quantile's bracket.
pub fn t_ppf(p: f64, df: f64) -> f64 {
    if p.is_nan() || df.is_nan() || df <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }
    // Work in the lower tail for accuracy; t is symmetric.
    let (q, sign) = if p > 0.5 { (1.0 - p, 1.0) } else { (p, -1.0) };
    let lower_tail = |x: f64| 0.5 * beta_reg(0.5 * df, 0.5, df / (df + x * x));
    // Find hi with lower_tail(hi) <= q (lower_tail decreases in |x|).
    let mut lo = 0.0_f64;
    let mut hi = norm_ppf(1.0 - q).max(1.0);
    while lower_tail(hi) > q {
        lo = hi;
        hi *= 2.0;
        if !hi.is_finite() {
            return sign * f64::INFINITY;
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if lower_tail(mid) > q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    sign * 0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn normal_round_trip() {
        for &p in &[1e-10, 0.01, 0.05, 0.5, 0.8, 0.95, 0.999] {
            assert_relative_eq!(norm_cdf(norm_ppf(p)), p, max_relative = 1e-13);
        }
        assert_relative_eq!(norm_ppf(0.95), 1.6448536269514722, max_relative = 1e-15);
        assert_relative_eq!(norm_ppf(0.8), 0.8416212335729143, max_relative = 1e-15);
    }

    #[test]
    fn student_t_matches_scipy() {
        // scipy.stats.t.ppf(0.95, 10) and t.ppf(0.05, 3)
        assert_relative_eq!(t_ppf(0.95, 10.0), 1.812461122811676, max_relative = 1e-14);
        assert_relative_eq!(t_ppf(0.05, 3.0), -2.353363434801824, max_relative = 1e-14);
        assert_relative_eq!(t_cdf(1.812461122811676, 10.0), 0.95, max_relative = 1e-14);
        // Large df approaches the normal.
        assert_relative_eq!(t_ppf(0.975, 1e7), 1.959964, max_relative = 1e-6);
    }
}

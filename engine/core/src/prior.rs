//! Prior distributions and the unconstraining transforms the sampler works in.
//!
//! The families and defaults follow Meridian's `PriorDistribution`
//! (google/meridian, `meridian/model/prior_distribution.py`, Apache-2.0).
//! Log densities are fully normalised (they include every constant), so the
//! total log density can be compared exactly with the Stan twin.
//!
//! Transforms match Stan's: `exp` for positive parameters and a scaled
//! logistic for intervals, with the same log-Jacobians.

use serde::{Deserialize, Serialize};

pub(crate) const LN_2PI: f64 = 1.837_877_066_409_345_5; // ln(2π)
const LN_2: f64 = std::f64::consts::LN_2;

/// A prior on one scalar parameter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "dist", rename_all = "snake_case")]
pub enum Prior {
    Normal {
        loc: f64,
        scale: f64,
    },
    HalfNormal {
        scale: f64,
    },
    LogNormal {
        mu: f64,
        sigma: f64,
    },
    Uniform {
        low: f64,
        high: f64,
    },
    TruncatedNormal {
        loc: f64,
        scale: f64,
        low: f64,
        high: f64,
    },
    /// A log-normal prior times an experiment's Gaussian likelihood on the parameter,
    /// N(obs; x, obs_se) (D258): the Bayesian update of the prior by a test that read
    /// out `obs` with standard error `obs_se`, on a positive parameter (`roi_m`). The
    /// log density is the sum of the two normalised log densities (the likelihood as
    /// a density in `obs`), so the posterior is the prior's times the likelihood's.
    LogNormalWithObservation {
        mu: f64,
        sigma: f64,
        obs: f64,
        obs_se: f64,
    },
    /// A log-normal whose lower tail, below `k` standard deviations under its mode in log
    /// ROI, is exponential in log x instead of Gaussian (a Huber log density on log x,
    /// continuous with its first derivative, D625). Above `exp(mu - k sigma)` the density
    /// has the log-normal's shape; below it falls like x^(k / sigma - 1), so values near
    /// zero keep real prior mass (a channel with no effect can be estimated near zero)
    /// while the density on log x stays log-concave (one mode, no mixture). The constant
    /// renormalises the whole: `k` -> infinity is the log-normal.
    LogNormalLowTail {
        mu: f64,
        sigma: f64,
        k: f64,
    },
}

/// Where a parameter lives, which decides its unconstraining transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Support {
    Real,
    Positive,
    Interval(f64, f64),
}

impl Prior {
    pub fn support(&self) -> Support {
        match *self {
            Prior::Normal { .. } => Support::Real,
            Prior::HalfNormal { .. }
            | Prior::LogNormal { .. }
            | Prior::LogNormalWithObservation { .. }
            | Prior::LogNormalLowTail { .. } => Support::Positive,
            Prior::Uniform { low, high } | Prior::TruncatedNormal { low, high, .. } => {
                Support::Interval(low, high)
            }
        }
    }

    /// Check the hyperparameters make sense.
    pub fn validate(&self) -> Result<(), String> {
        let ok = match *self {
            Prior::Normal { loc, scale } => loc.is_finite() && scale > 0.0 && scale.is_finite(),
            Prior::HalfNormal { scale } => scale > 0.0 && scale.is_finite(),
            Prior::LogNormal { mu, sigma } => mu.is_finite() && sigma > 0.0 && sigma.is_finite(),
            Prior::LogNormalLowTail { mu, sigma, k } => {
                mu.is_finite() && sigma > 0.0 && sigma.is_finite() && k > 0.0 && k.is_finite()
            }
            Prior::LogNormalWithObservation {
                mu,
                sigma,
                obs,
                obs_se,
            } => {
                mu.is_finite()
                    && sigma > 0.0
                    && sigma.is_finite()
                    && obs.is_finite()
                    && obs_se > 0.0
                    && obs_se.is_finite()
            }
            Prior::Uniform { low, high } => low.is_finite() && high.is_finite() && low < high,
            Prior::TruncatedNormal {
                loc,
                scale,
                low,
                high,
            } => {
                loc.is_finite() && scale > 0.0 && low.is_finite() && high.is_finite() && low < high
            }
        };
        if ok {
            Ok(())
        } else {
            Err(format!("invalid prior hyperparameters: {self:?}"))
        }
    }

    /// Log density at `x` (inside the support) and its derivative in `x`.
    #[inline]
    pub fn lpdf(&self, x: f64) -> (f64, f64) {
        match *self {
            Prior::Normal { loc, scale } => normal_lpdf(x, loc, scale),
            Prior::HalfNormal { scale } => {
                let (v, d) = normal_lpdf(x, 0.0, scale);
                (v + LN_2, d)
            }
            Prior::LogNormal { mu, sigma } => lognormal_lpdf(x, mu, sigma),
            Prior::LogNormalLowTail { mu, sigma, k } => lognormal_low_tail_lpdf(x, mu, sigma, k),
            Prior::LogNormalWithObservation {
                mu,
                sigma,
                obs,
                obs_se,
            } => {
                let (v, d) = lognormal_lpdf(x, mu, sigma);
                let (lv, ld) = normal_lpdf(x, obs, obs_se); // symmetric in x and obs
                (v + lv, d + ld)
            }
            Prior::Uniform { low, high } => (-(high - low).ln(), 0.0),
            Prior::TruncatedNormal {
                loc,
                scale,
                low,
                high,
            } => {
                let (v, d) = normal_lpdf(x, loc, scale);
                (v - truncated_normal_log_mass(loc, scale, low, high), d)
            }
        }
    }
}

#[inline]
fn lognormal_lpdf(x: f64, mu: f64, sigma: f64) -> (f64, f64) {
    let lx = x.ln();
    let z = (lx - mu) / sigma;
    (
        -lx - sigma.ln() - 0.5 * LN_2PI - 0.5 * z * z,
        -(1.0 + z / sigma) / x,
    )
}

/// log of the normalising constant of `LogNormalLowTail` in z = (log x - mu) / sigma:
/// the integral of exp(-z^2 / 2) over z >= -k plus that of exp(k z + k^2 / 2) below,
/// sqrt(2 pi) Phi(k) + exp(-k^2 / 2) / k.
pub(crate) fn low_tail_log_const(k: f64) -> f64 {
    ((2.0 * std::f64::consts::PI).sqrt() * std_normal_cdf(k) + (-0.5 * k * k).exp() / k).ln()
}

/// The lower-tail mass of `LogNormalLowTail` (the share of the prior below
/// exp(mu - k sigma)).
pub fn low_tail_mass(k: f64) -> f64 {
    ((-0.5 * k * k).exp() / k) / low_tail_log_const(k).exp()
}

#[inline]
fn lognormal_low_tail_lpdf(x: f64, mu: f64, sigma: f64, k: f64) -> (f64, f64) {
    let lx = x.ln();
    let z = (lx - mu) / sigma;
    // log g(z) and d log g / dz: Gaussian above -k, linear (exponential tail) below.
    let (lg, dlg) = if z >= -k {
        (-0.5 * z * z, -z)
    } else {
        (k * z + 0.5 * k * k, k)
    };
    (
        lg - lx - sigma.ln() - low_tail_log_const(k),
        (dlg / sigma - 1.0) / x,
    )
}

#[inline]
fn normal_lpdf(x: f64, loc: f64, scale: f64) -> (f64, f64) {
    let z = (x - loc) / scale;
    (-0.5 * z * z - scale.ln() - 0.5 * LN_2PI, -z / scale)
}

/// Standard normal CDF.
pub(crate) fn std_normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

/// log(Φ((high-loc)/scale) - Φ((low-loc)/scale)), computed on the side of the
/// distribution with less cancellation.
pub(crate) fn truncated_normal_log_mass(loc: f64, scale: f64, low: f64, high: f64) -> f64 {
    let a = (low - loc) / scale;
    let b = (high - loc) / scale;
    let mass = if a > 0.0 {
        // Both in the upper tail: use survival functions.
        std_normal_cdf(-a) - std_normal_cdf(-b)
    } else {
        std_normal_cdf(b) - std_normal_cdf(a)
    };
    mass.ln()
}

/// ln(1 + e^x) without overflow.
#[inline]
pub(crate) fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Logistic function, accurate in both tails.
#[inline]
pub(crate) fn inv_logit(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let e = u.exp();
        e / (1.0 + e)
    }
}

/// The value of an unconstrained coordinate mapped into a support, with
/// what the gradient needs.
#[derive(Debug, Clone, Copy)]
pub struct Constrained {
    /// Constrained value.
    pub x: f64,
    /// dx/du.
    pub dx_du: f64,
    /// log |dx/du|.
    pub log_jac: f64,
    /// d log|dx/du| / du.
    pub dlog_jac_du: f64,
}

impl Support {
    #[inline]
    pub fn constrain(&self, u: f64) -> Constrained {
        match *self {
            Support::Real => Constrained {
                x: u,
                dx_du: 1.0,
                log_jac: 0.0,
                dlog_jac_du: 0.0,
            },
            Support::Positive => {
                let x = u.exp();
                Constrained {
                    x,
                    dx_du: x,
                    log_jac: u,
                    dlog_jac_du: 1.0,
                }
            }
            Support::Interval(lo, hi) => {
                let s = inv_logit(u);
                let width = hi - lo;
                // Stan's lub_constrain: lo + (hi - lo) * inv_logit(u). The logistic's image
                // is the open interval, but far out (|u| > ~37) the sum rounds onto an end,
                // and a draw of exactly `hi` (an adstock rate of 1.0) is outside what the
                // parameter's users accept (`VoiCurves` refused one, D625/D626). So the
                // result is kept strictly inside: rounding moves it at most one ulp, and
                // the density and its derivatives (from `s`) are unchanged.
                let (a, b) = (lo.next_up(), hi.next_down());
                let x = if a <= b {
                    (lo + width * s).clamp(a, b)
                } else {
                    0.5 * (lo + hi)
                };
                Constrained {
                    x,
                    dx_du: width * s * (1.0 - s),
                    log_jac: width.ln() - softplus(-u) - softplus(u),
                    dlog_jac_du: 1.0 - 2.0 * s,
                }
            }
        }
    }

    /// Inverse of `constrain`.
    pub fn unconstrain(&self, x: f64) -> f64 {
        match *self {
            Support::Real => x,
            Support::Positive => x.ln(),
            Support::Interval(lo, hi) => {
                let p = (x - lo) / (hi - lo);
                (p / (1.0 - p)).ln()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    /// Far out on the unconstrained axis the logistic rounds onto an end of the
    /// interval; the constrained value stays strictly inside (D626: an adstock draw of
    /// exactly 1.0 crashed the re-plan's curves in D625's holdout), and the Jacobian
    /// terms are the formula's.
    #[test]
    fn interval_draws_never_reach_the_ends() {
        use super::Support;
        for (lo, hi) in [(0.0, 1.0), (0.1, 10.0), (-2.0, 0.5)] {
            let sup = Support::Interval(lo, hi);
            for u in [-800.0, -60.0, -40.0, -37.0, 37.0, 40.0, 60.0, 800.0] {
                let c = sup.constrain(u);
                assert!(c.x > lo && c.x < hi, "u {u}: {} in ({lo}, {hi})", c.x);
                assert!(c.log_jac.is_finite() && c.dlog_jac_du.is_finite());
            }
            assert!((sup.constrain(0.0).x - 0.5 * (lo + hi)).abs() < 1e-12);
        }
        // the case that crashed: Uniform(0, 1)'s logistic at u = 40 rounds to 1.0
        assert_eq!(0.0 + 1.0 * super::inv_logit(40.0), 1.0);
        assert!(Support::Interval(0.0, 1.0).constrain(40.0).x < 1.0);
    }

    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn truncated_normal_mass_matches_direct() {
        let lm = truncated_normal_log_mass(0.8, 0.8, 0.1, 10.0);
        let direct = (std_normal_cdf((10.0 - 0.8) / 0.8) - std_normal_cdf((0.1 - 0.8) / 0.8)).ln();
        assert_relative_eq!(lm, direct, max_relative = 1e-14);
        // Phi(-0.875) = 0.19078...
        assert_relative_eq!(
            std_normal_cdf(-0.875),
            0.190_786_952_852_386_6,
            max_relative = 1e-12
        );
    }

    #[test]
    fn transforms_round_trip() {
        for s in [
            Support::Real,
            Support::Positive,
            Support::Interval(0.1, 10.0),
            Support::Interval(0.0, 1.0),
        ] {
            for u in [-3.0, -0.2, 0.0, 0.7, 4.0] {
                let c = s.constrain(u);
                assert_relative_eq!(s.unconstrain(c.x), u, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn lpdf_derivatives_match_finite_differences() {
        let priors = [
            Prior::Normal {
                loc: 0.3,
                scale: 2.0,
            },
            Prior::HalfNormal { scale: 5.0 },
            Prior::LogNormal {
                mu: 0.2,
                sigma: 0.9,
            },
            Prior::Uniform {
                low: 0.0,
                high: 1.0,
            },
            Prior::TruncatedNormal {
                loc: 0.8,
                scale: 0.8,
                low: 0.1,
                high: 10.0,
            },
            Prior::LogNormalWithObservation {
                mu: 0.2,
                sigma: 0.9,
                obs: -2.9,
                obs_se: 9.3,
            },
            Prior::LogNormalWithObservation {
                mu: 0.2,
                sigma: 0.9,
                obs: 4.0,
                obs_se: 1.5,
            },
            Prior::LogNormalLowTail {
                mu: 0.2,
                sigma: 0.9,
                k: 0.45,
            },
            Prior::LogNormalLowTail {
                mu: -0.5,
                sigma: 1.3,
                k: 1.2,
            },
        ];
        for p in priors {
            // Both sides of the low-tail prior's switch (exp(0.2 - 0.405) = 0.81 and
            // exp(-0.5 - 1.56) = 0.13).
            for x in [0.05, 0.35, 0.8, 0.95, 2.5] {
                let h = 1e-6;
                let fd = (p.lpdf(x + h).0 - p.lpdf(x - h).0) / (2.0 * h);
                assert_relative_eq!(p.lpdf(x).1, fd, epsilon = 1e-7, max_relative = 1e-7);
            }
        }
    }

    #[test]
    fn densities_are_normalised() {
        // Trapezoid integration of exp(lpdf) over the support.
        let cases = [
            (
                Prior::TruncatedNormal {
                    loc: 0.8,
                    scale: 0.8,
                    low: 0.1,
                    high: 10.0,
                },
                0.1,
                10.0,
            ),
            (Prior::HalfNormal { scale: 1.0 }, 1e-12, 40.0),
            (
                Prior::LogNormal {
                    mu: 0.2,
                    sigma: 0.9,
                },
                1e-9,
                400.0,
            ),
        ];
        for (p, lo, hi) in cases {
            let n = 400_000;
            let h = (hi - lo) / n as f64;
            let mut s = 0.0;
            for i in 0..=n {
                let x = lo + i as f64 * h;
                let w = if i == 0 || i == n { 0.5 } else { 1.0 };
                s += w * p.lpdf(x).0.exp();
            }
            assert_relative_eq!(s * h, 1.0, max_relative = 1e-4);
        }
    }

    #[test]
    fn low_tail_prior_is_normalised_continuous_and_the_log_normal_above_its_switch() {
        // Integrated on log x (the low tail is long there): exp(lpdf(e^u)) e^u du.
        for (mu, sigma, k) in [(0.2, 0.9, 0.45), (0.2, 0.9, 0.9), (-0.5, 1.3, 2.0)] {
            let p = Prior::LogNormalLowTail { mu, sigma, k };
            let (lo, hi, n) = (mu - sigma * (k + 80.0 / k), mu + 12.0 * sigma, 2_000_000);
            let h = (hi - lo) / n as f64;
            let (mut s, mut below) = (0.0, 0.0);
            let switch = mu - k * sigma;
            for i in 0..=n {
                let u = lo + i as f64 * h;
                let w = if i == 0 || i == n { 0.5 } else { 1.0 };
                let d = w * (p.lpdf(u.exp()).0 + u).exp();
                s += d;
                if u < switch {
                    below += d;
                }
            }
            assert_relative_eq!(s * h, 1.0, max_relative = 1e-5);
            assert_relative_eq!(below * h, low_tail_mass(k), max_relative = 1e-3);
            // Continuous at the switch, value and slope.
            let (a, b) = ((switch - 1e-9).exp(), (switch + 1e-9).exp());
            assert_relative_eq!(p.lpdf(a).0, p.lpdf(b).0, epsilon = 1e-7);
            assert_relative_eq!(p.lpdf(a).1, p.lpdf(b).1, epsilon = 1e-6);
            // Above the switch: the log-normal's shape, up to the constant.
            let ln = Prior::LogNormal { mu, sigma };
            let c = p.lpdf(3.0).0 - ln.lpdf(3.0).0;
            for x in [switch.exp() * 1.01, 1.5, 7.0] {
                assert_relative_eq!(p.lpdf(x).0 - ln.lpdf(x).0, c, epsilon = 1e-12);
                assert_relative_eq!(p.lpdf(x).1, ln.lpdf(x).1, max_relative = 1e-12);
            }
        }
        // A very large k is the log-normal itself.
        let p = Prior::LogNormalLowTail {
            mu: 0.2,
            sigma: 0.9,
            k: 30.0,
        };
        let ln = Prior::LogNormal {
            mu: 0.2,
            sigma: 0.9,
        };
        for x in [0.3, 1.0, 4.0] {
            assert_relative_eq!(p.lpdf(x).0, ln.lpdf(x).0, epsilon = 1e-12);
        }
        assert!(
            Prior::LogNormalLowTail {
                mu: 0.2,
                sigma: 0.9,
                k: 0.0
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn observation_prior_is_the_bayes_update() {
        // exp(lpdf) integrates to the evidence p(obs); its normalised moments are the
        // posterior's. For LogNormal(0.2, 0.9) times N(-2.9; x, 9.3) (D258) the
        // posterior keeps the prior's shape: mean ~1.59, sd ~1.48, not the 6.46 / 5.10
        // that moment-matching the truncated Normal gave.
        let p = Prior::LogNormalWithObservation {
            mu: 0.2,
            sigma: 0.9,
            obs: -2.9,
            obs_se: 9.3,
        };
        let (lo, hi, n) = (1e-9_f64, 200.0_f64, 400_000);
        let h = (hi - lo) / n as f64;
        let (mut z0, mut z1, mut z2) = (0.0, 0.0, 0.0);
        for i in 0..=n {
            let x = lo + i as f64 * h;
            let w = if i == 0 || i == n { 0.5 } else { 1.0 };
            let d = w * p.lpdf(x).0.exp();
            z0 += d;
            z1 += d * x;
            z2 += d * x * x;
        }
        let mean = z1 / z0;
        let sd = (z2 / z0 - mean * mean).sqrt();
        assert!((mean - 1.59).abs() < 0.05, "mean {mean}");
        assert!((sd - 1.48).abs() < 0.05, "sd {sd}");
        // The evidence is a proper density value in obs: N(-2.9; x, 9.3) averaged
        // over the prior, so between the likelihood's floor and peak at x>0.
        let ev = z0 * h;
        let peak = 1.0 / (9.3 * (2.0 * std::f64::consts::PI).sqrt());
        assert!(ev > 0.0 && ev < peak, "evidence {ev}");
    }
}

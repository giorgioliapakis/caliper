//! Special functions for the count likelihoods.

/// ln Γ(x) for x > 0.
#[inline]
pub fn lgamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// The digamma function ψ(x) = d ln Γ(x) / dx for x > 0: the recurrence
/// ψ(x) = ψ(x + 1) - 1/x up to x >= 10, then the asymptotic series to x^-14
/// (truncation error below 1e-16 there; at x >= 6 it would be 2e-13).
pub fn digamma(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 10.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // Bernoulli terms: 1/12, -1/120, 1/252, -1/240, 1/132, -691/32760, 1/12.
    let series = inv2
        * (1.0 / 12.0
            - inv2
                * (1.0 / 120.0
                    - inv2
                        * (1.0 / 252.0
                            - inv2
                                * (1.0 / 240.0
                                    - inv2
                                        * (1.0 / 132.0
                                            - inv2 * (691.0 / 32760.0 - inv2 / 12.0))))));
    acc + x.ln() - 0.5 * inv - series
}

/// ln(1 + v) - v, without the cancellation for small |v|.
#[inline]
fn ln1p_minus(v: f64) -> f64 {
    if v.abs() < 0.01 {
        // -v^2/2 + v^3/3 - ... (|v|^10 / 10 < 1e-21 relative to v^2).
        let mut term = -v * v;
        let mut sum = 0.0;
        for n in 2..12 {
            sum += term / n as f64;
            term *= -v;
        }
        sum
    } else {
        v.ln_1p() - v
    }
}

/// ln Γ(x) - Stirling's approximation (x - 1/2) ln x - x + ln(2π)/2, for x >= 10.
#[inline]
fn stirling_diff(x: f64) -> f64 {
    let r = 1.0 / x;
    let r2 = r * r;
    r * (1.0 / 12.0
        - r2 * (1.0 / 360.0
            - r2 * (1.0 / 1260.0
                - r2 * (1.0 / 1680.0
                    - r2 * (1.0 / 1188.0 - r2 * (691.0 / 360360.0 - r2 / 156.0))))))
}

/// ψ(x) - ln x + 1/(2x), for x >= 10.
#[inline]
fn digamma_tail(x: f64) -> f64 {
    let r2 = 1.0 / (x * x);
    -r2 * (1.0 / 12.0
        - r2 * (1.0 / 120.0
            - r2 * (1.0 / 252.0
                - r2 * (1.0 / 240.0 - r2 * (1.0 / 132.0 - r2 * (691.0 / 32760.0 - r2 / 12.0))))))
}

/// The negative binomial (NB2: mean `lam`, variance lam + lam^2 / phi) log pmf of
/// a whole count `y`, without its constant -ln Γ(y + 1), and its derivatives in
/// `lam` and `phi`. `lg_phi` = ln Γ(phi) and `psi_phi` = ψ(phi) (used only for
/// large counts with phi < 10).
///
/// Written so a nearly Poisson fit (phi in the millions) keeps full precision:
/// ln Γ(y + phi) - ln Γ(phi) and y ln(phi + lam) are each ~ y ln phi and are
/// combined before rounding, and d/dphi (which the dispersion's gradient scales
/// by phi^2) is formed from terms of order 1/phi^2, not differences of 1/phi ones.
pub fn nb2_lpmf(y: f64, lam: f64, phi: f64, lg_phi: f64, psi_phi: f64) -> (f64, f64, f64) {
    let pl = phi + lam;
    let u = lam / pl;
    // -phi ln(1 + lam/phi) and its phi-derivative part -[ln(1 + lam/phi) - lam/(phi + lam)].
    let l1 = (lam / phi).ln_1p();
    let g = if u < 0.01 { -ln1p_minus(-u) } else { l1 - u };
    let ylam = if y > 0.0 { y * lam.ln() } else { 0.0 };
    let d_lam = phi * (y - lam) / (lam * pl);
    let (a, d_phi) = if y < 64.0 {
        // A = sum_{k<y} ln((phi + k)/(phi + lam)); dA/dphi + y/(phi + lam)... folded:
        // d/dphi = sum_k (lam - k) / ((phi + k)(phi + lam)) - g.
        let (mut a, mut dsum) = (0.0, 0.0);
        let mut k = 0.0;
        while k < y {
            let w = (k - lam) / pl;
            a += if w.abs() < 0.5 {
                w.ln_1p()
            } else {
                ((phi + k) / pl).ln()
            };
            dsum += (lam - k) / ((phi + k) * pl);
            k += 1.0;
        }
        (a, dsum - g)
    } else if phi >= 10.0 {
        // Stirling for ln Γ and the asymptotic series for ψ, at y + phi and phi.
        // ln((phi + y)/(phi + lam)) = ln(1 + v).
        let v = (y - lam) / pl;
        let lv = if v.abs() < 0.5 {
            v.ln_1p()
        } else {
            ((phi + y) / pl).ln()
        };
        let a = (phi - 0.5) * (y / phi).ln_1p() + y * lv - y + stirling_diff(y + phi)
            - stirling_diff(phi);
        // psi(y + phi) - psi(phi) = ln(1 + y/phi) + y / (2 phi (y + phi)) + tails, and
        // ln(1 + y/phi) - ln(1 + lam/phi) + (lam - y)/(phi + lam) = ln(1 + v) - v.
        let rest = 0.5 * y / (phi * (y + phi)) + digamma_tail(y + phi) - digamma_tail(phi);
        let lmv = if v.abs() < 0.01 {
            ln1p_minus(v)
        } else {
            lv - v
        };
        (a, lmv + rest)
    } else {
        let a = lgamma(y + phi) - lg_phi - y * pl.ln();
        (a, digamma(y + phi) - psi_phi - l1 + (lam - y) / pl)
    };
    (a + ylam - phi * l1, d_lam, d_phi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digamma_matches_known_values_and_lgamma_derivative() {
        // ψ(1) = -γ, ψ(1/2) = -γ - 2 ln 2.
        let gamma = 0.577_215_664_901_532_9;
        assert!((digamma(1.0) + gamma).abs() < 1e-14);
        assert!((digamma(0.5) + gamma + 2.0 * std::f64::consts::LN_2).abs() < 1e-14);
        for &x in &[0.03f64, 0.7, 2.5, 9.0, 40.0, 1234.5] {
            let h = 1e-5 * x.max(1.0);
            let fd = (lgamma(x + h) - lgamma(x - h)) / (2.0 * h);
            assert!((digamma(x) - fd).abs() < 1e-7 * (1.0 + fd.abs()), "x={x}");
        }
        for &x in &[10.0f64, 15.5, 300.0, 1e6] {
            let lg = lgamma(x) - ((x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln());
            // (the subtraction in the check itself rounds at ~1e-16 |ln Γ(x)|)
            assert!(
                (stirling_diff(x) - lg).abs() < 1e-14 + 4e-16 * lgamma(x).abs(),
                "x={x}"
            );
            let ps = digamma(x) - x.ln() + 0.5 / x;
            assert!((digamma_tail(x) - ps).abs() < 1e-15, "x={x}");
        }
    }

    fn naive(y: f64, lam: f64, phi: f64) -> f64 {
        lgamma(y + phi) - lgamma(phi)
            + phi * (phi / (phi + lam)).ln()
            + y * (lam / (phi + lam)).ln()
    }

    #[test]
    fn nb2_matches_the_textbook_form_in_every_branch() {
        for &(y, lam, phi) in &[
            (0.0, 3.0, 0.4),
            (5.0, 7.5, 2.0),
            (40.0, 30.0, 0.05),
            (63.0, 80.0, 25.0),
            (64.0, 50.0, 3.0),
            (300.0, 280.0, 9.5),
            (300.0, 280.0, 10.0),
            (2500.0, 2000.0, 150.0),
        ] {
            let (v, dl, dp) = nb2_lpmf(y, lam, phi, lgamma(phi), digamma(phi));
            let want = naive(y, lam, phi);
            assert!(
                (v - want).abs() < 1e-11 * (1.0 + want.abs()),
                "{y} {lam} {phi}: {v} vs {want}"
            );
            let h = 1e-6;
            let fl =
                (naive(y, lam * (1.0 + h), phi) - naive(y, lam * (1.0 - h), phi)) / (2.0 * h * lam);
            let fp =
                (naive(y, lam, phi * (1.0 + h)) - naive(y, lam, phi * (1.0 - h))) / (2.0 * h * phi);
            assert!(
                (dl - fl).abs() < 1e-6 * (1.0 + fl.abs()),
                "{y} {lam} {phi}: d/dlam {dl} vs {fl}"
            );
            assert!(
                (dp - fp).abs() < 1e-6 * (1.0 + fp.abs()),
                "{y} {lam} {phi}: d/dphi {dp} vs {fp}"
            );
        }
    }

    #[test]
    fn nb2_keeps_full_precision_when_nearly_poisson() {
        // The reference: the finite sums sum_{k<y} ln((phi + k)/(phi + lam)) and
        // sum_k (lam - k)/((phi + k)(phi + lam)) (exact identities for whole y,
        // no cancellation between large terms), in the test, for every y. And as
        // phi -> inf the dispersion's score -phi^2 d/dphi tends to
        // ((y - lam)^2 - y) / 2 (checked for small counts, where the next order,
        // ~ y^3 / phi, is negligible at phi = 1e8).
        for &(y, lam) in &[(0.0, 2.0), (7.0, 5.5), (120.0, 131.0), (900.0, 870.0)] {
            let lim = 0.5 * ((y - lam) * (y - lam) - y);
            for &phi in &[50.0f64, 1e4, 1e6, 1e8, 1e10] {
                let pl = phi + lam;
                let (mut a, mut ds) = (0.0, 0.0);
                for k in 0..y as u64 {
                    let k = k as f64;
                    a += ((k - lam) / pl).ln_1p();
                    ds += (lam - k) / ((phi + k) * pl);
                }
                let u = lam / pl;
                let g: f64 = if u < 0.1 {
                    (2..40).map(|n| u.powi(n) / n as f64).sum()
                } else {
                    (lam / phi).ln_1p() - u
                };
                let want_v = a + y * lam.ln() - phi * (lam / phi).ln_1p();
                let want_dk = -phi * phi * (ds - g);
                let (v, _, dp) = nb2_lpmf(y, lam, phi, lgamma(phi), digamma(phi));
                let dk = -phi * phi * dp;
                assert!(
                    (v - want_v).abs() < 1e-13 * (1.0 + want_v.abs()),
                    "{y} {lam} {phi}: {v} vs {want_v}"
                );
                assert!(
                    (dk - want_dk).abs() < 1e-9 * (1.0 + want_dk.abs()),
                    "{y} {lam} {phi}: {dk} vs {want_dk}"
                );
                if phi >= 1e8 && y < 64.0 {
                    assert!(
                        (dk - lim).abs() < 1e-4 * (1.0 + lim.abs()),
                        "{y} {lam} {phi}: {dk} vs {lim}"
                    );
                }
            }
        }
    }
}

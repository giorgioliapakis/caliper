//! Posterior response curves: the fitted MMM's draws, able to say what any
//! change in weekly spend does to revenue.
//!
//! The model is Meridian's (the Caliper core's): per draw `n`, geo `g`, channel
//! `j` and week `t`, revenue is
//! `coef[n,g,j] * hill(adstock(x[g,j,.])[t]; ec[n,j], slope[j])`, where `x`
//! is the channel's scaled media (spend over population x the fit's media
//! median), the adstock is Meridian's normalised, windowed geometric decay
//! with rate `alpha[n,j]`, and `coef` folds in the geo's effect `beta_gm`,
//! the outcome scale and revenue per KPI. This mirrors
//! `caliper_sim.lab.scaleup.Predictor`, which reproduces the fit's own
//! incremental outcome to rounding (D237).
//!
//! The weekly axis `media` covers the plan the brand would run without any
//! test or new decision: the last weeks of the history (adstock lead-in), then
//! the weeks of the test and of the decision horizon.

use rayon::prelude::*;

use crate::error::{Result, VoiError};

/// The posterior's response curves on a weekly axis.
#[derive(Clone, Debug)]
pub struct Curves {
    pub n_draws: usize,
    pub n_geos: usize,
    pub n_channels: usize,
    pub n_weeks: usize,
    pub window: usize,
    /// `[n][g][j]`: beta x outcome scale x revenue per KPI.
    pub coef: Vec<f64>,
    /// `[n][j]`
    pub ec: Vec<f64>,
    /// `[n][j]`
    pub alpha: Vec<f64>,
    /// `[j]`
    pub slope: Vec<f64>,
    /// `[g][j][t]`: scaled media of the plan.
    pub media: Vec<f64>,
}

/// A change to one channel's plan: `mult[g][t]` times the planned media
/// (1 = unchanged).
#[derive(Clone, Debug)]
pub struct Perturbation {
    pub channel: usize,
    pub mult: Vec<f64>,
}

impl Curves {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_draws: usize,
        n_geos: usize,
        n_channels: usize,
        n_weeks: usize,
        window: usize,
        coef: Vec<f64>,
        ec: Vec<f64>,
        alpha: Vec<f64>,
        slope: Vec<f64>,
        media: Vec<f64>,
    ) -> Result<Self> {
        let (n, g, m, t) = (n_draws, n_geos, n_channels, n_weeks);
        if n == 0 || g == 0 || m == 0 || t == 0 || window == 0 {
            return Err(VoiError::Shape(
                "draws, geos, channels, weeks and the adstock window must be positive".into(),
            ));
        }
        let check = |name: &str, v: &[f64], want: usize| -> Result<()> {
            if v.len() != want {
                return Err(VoiError::Shape(format!(
                    "{name} has {} values, expected {want}",
                    v.len()
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(VoiError::Invalid(format!("{name} must be finite")));
            }
            Ok(())
        };
        check("coef", &coef, n * g * m)?;
        check("ec", &ec, n * m)?;
        check("alpha", &alpha, n * m)?;
        check("slope", &slope, m)?;
        check("media", &media, g * m * t)?;
        if ec.iter().any(|&e| e <= 0.0) {
            return Err(VoiError::Invalid("ec must be positive".into()));
        }
        if alpha.iter().any(|&a| !(0.0..1.0).contains(&a)) {
            return Err(VoiError::Invalid("alpha must be in [0, 1)".into()));
        }
        if slope.iter().any(|&s| s <= 0.0) {
            return Err(VoiError::Invalid("slope must be positive".into()));
        }
        if media.iter().any(|&x| x < 0.0) {
            return Err(VoiError::Invalid("media must be non-negative".into()));
        }
        Ok(Self {
            n_draws: n,
            n_geos: g,
            n_channels: m,
            n_weeks: t,
            window,
            coef,
            ec,
            alpha,
            slope,
            media,
        })
    }

    #[inline]
    pub fn coef(&self, n: usize, g: usize, j: usize) -> f64 {
        self.coef[(n * self.n_geos + g) * self.n_channels + j]
    }

    #[inline]
    fn media_row(&self, g: usize, j: usize) -> &[f64] {
        let t = self.n_weeks;
        let o = (g * self.n_channels + j) * t;
        &self.media[o..o + t]
    }

    #[inline]
    pub fn hill(&self, a: f64, n: usize, j: usize) -> f64 {
        if a <= 0.0 {
            return 0.0;
        }
        let e = self.ec[n * self.n_channels + j];
        let s = self.slope[j];
        if s == 1.0 {
            a / (a + e)
        } else {
            let p = (a / e).powf(s);
            p / (1.0 + p)
        }
    }

    /// Decay weights `alpha^i / sum`, i < window.
    fn weights(&self, n: usize, j: usize) -> Vec<f64> {
        let a = self.alpha[n * self.n_channels + j];
        let mut w = Vec::with_capacity(self.window);
        let mut p = 1.0;
        for _ in 0..self.window {
            w.push(p);
            p *= a;
        }
        let z: f64 = w.iter().sum();
        w.iter_mut().for_each(|v| *v /= z);
        w
    }

    /// Adstock of `x` at week `t`.
    #[inline]
    fn adstock_at(w: &[f64], x: &[f64], t: usize) -> f64 {
        let mut s = 0.0;
        let top = t.min(w.len() - 1);
        for (i, wi) in w.iter().enumerate().take(top + 1) {
            s += wi * x[t - i];
        }
        s
    }

    /// Revenue over weeks `[start, end + tail)` (clipped to the axis) for each
    /// draw, channel and multiplier, when the channel runs at `mult[k]` times its
    /// plan in weeks `[start, end)` and at its plan before and after. `[n][j][k]`.
    pub fn decision_table(
        &self,
        start: usize,
        end: usize,
        tail: usize,
        multipliers: &[f64],
    ) -> Result<Vec<f64>> {
        if start >= end || end > self.n_weeks {
            return Err(VoiError::Invalid(format!(
                "decision weeks [{start}, {end}) must be inside the axis of {} weeks",
                self.n_weeks
            )));
        }
        if multipliers.is_empty() || multipliers.iter().any(|m| !m.is_finite() || *m < 0.0) {
            return Err(VoiError::Invalid(
                "multipliers must be finite and non-negative".into(),
            ));
        }
        let (g_n, m_n, k_n) = (self.n_geos, self.n_channels, multipliers.len());
        let stop = (end + tail).min(self.n_weeks);
        let rows: Vec<Vec<f64>> = (0..self.n_draws)
            .into_par_iter()
            .map(|n| {
                let mut out = vec![0.0; m_n * k_n];
                let mut pre = vec![0.0; self.n_weeks];
                let mut dec = vec![0.0; self.n_weeks];
                for j in 0..m_n {
                    let w = self.weights(n, j);
                    for g in 0..g_n {
                        let c = self.coef(n, g, j);
                        if c == 0.0 {
                            continue;
                        }
                        let x = self.media_row(g, j);
                        for t in 0..self.n_weeks {
                            pre[t] = if t < start || t >= end { x[t] } else { 0.0 };
                            dec[t] = if t >= start && t < end { x[t] } else { 0.0 };
                        }
                        for t in start..stop {
                            let ap = Self::adstock_at(&w, &pre, t);
                            let ad = Self::adstock_at(&w, &dec, t);
                            for (k, mk) in multipliers.iter().enumerate() {
                                out[j * k_n + k] += c * self.hill(ap + mk * ad, n, j);
                            }
                        }
                    }
                }
                out
            })
            .collect();
        Ok(rows.concat())
    }

    /// Each draw's predicted change in revenue from `changes`, weighed by
    /// `weights[g][t]` (the measurement: what a readout of the change would
    /// see), and in total over every week from the first change to the end of
    /// the axis (what the change costs or earns). Returns `(signal, total)`,
    /// each with one value per draw.
    pub fn signal(
        &self,
        changes: &[Perturbation],
        weights: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let (g_n, t_n) = (self.n_geos, self.n_weeks);
        if weights.len() != g_n * t_n {
            return Err(VoiError::Shape(format!(
                "weights have {} values, expected {}",
                weights.len(),
                g_n * t_n
            )));
        }
        for p in changes {
            if p.channel >= self.n_channels {
                return Err(VoiError::Invalid(format!("no channel {}", p.channel)));
            }
            if p.mult.len() != g_n * t_n {
                return Err(VoiError::Shape(format!(
                    "a change has {} multipliers, expected {}",
                    p.mult.len(),
                    g_n * t_n
                )));
            }
            if p.mult.iter().any(|m| !m.is_finite() || *m < 0.0) {
                return Err(VoiError::Invalid(
                    "multipliers must be finite and non-negative".into(),
                ));
            }
        }
        // which (change, geo) pairs move, and from which week
        let mut active: Vec<(usize, usize, usize)> = Vec::new();
        for (ci, p) in changes.iter().enumerate() {
            for g in 0..g_n {
                let row = &p.mult[g * t_n..(g + 1) * t_n];
                if let Some(t0) = row.iter().position(|&m| m != 1.0) {
                    active.push((ci, g, t0));
                }
            }
        }
        let out: Vec<(f64, f64)> = (0..self.n_draws)
            .into_par_iter()
            .map(|n| {
                let mut sig = 0.0;
                let mut tot = 0.0;
                let mut xp = vec![0.0; t_n];
                for &(ci, g, t0) in &active {
                    let p = &changes[ci];
                    let j = p.channel;
                    let c = self.coef(n, g, j);
                    if c == 0.0 {
                        continue;
                    }
                    let w = self.weights(n, j);
                    let x = self.media_row(g, j);
                    let row = &p.mult[g * t_n..(g + 1) * t_n];
                    for t in 0..t_n {
                        xp[t] = x[t] * row[t];
                    }
                    for t in t0..t_n {
                        let d = c
                            * (self.hill(Self::adstock_at(&w, &xp, t), n, j)
                                - self.hill(Self::adstock_at(&w, x, t), n, j));
                        sig += weights[g * t_n + t] * d;
                        tot += d;
                    }
                }
                (sig, tot)
            })
            .collect();
        Ok(out.into_iter().unzip())
    }

    /// Each draw's revenue from channel `j` over weeks `[a, b)` in every geo, at
    /// its plan (a check against the fit's own incremental outcome).
    pub fn channel_revenue(&self, j: usize, a: usize, b: usize) -> Vec<f64> {
        (0..self.n_draws)
            .map(|n| {
                let w = self.weights(n, j);
                let mut s = 0.0;
                for g in 0..self.n_geos {
                    let c = self.coef(n, g, j);
                    let x = self.media_row(g, j);
                    for t in a..b.min(self.n_weeks) {
                        s += c * self.hill(Self::adstock_at(&w, x, t), n, j);
                    }
                }
                s
            })
            .collect()
    }

    /// The same curves with a multiplicative error per draw and channel:
    /// `coef[n,g,j] * factor[n,j]`. The hook for interval calibration: the
    /// model's channel-ROI posterior is too narrow on simulated brands (D300),
    /// so a calibrated version widens each channel's effect by an extra
    /// log-scale error with the centre kept.
    pub fn with_channel_factors(&self, factor: &[f64]) -> Result<Self> {
        if factor.len() != self.n_draws * self.n_channels {
            return Err(VoiError::Shape(format!(
                "factors have {} values, expected draws x channels = {}",
                factor.len(),
                self.n_draws * self.n_channels
            )));
        }
        if factor.iter().any(|f| !f.is_finite() || *f < 0.0) {
            return Err(VoiError::Invalid(
                "factors must be finite and non-negative".into(),
            ));
        }
        let mut out = self.clone();
        for n in 0..self.n_draws {
            for g in 0..self.n_geos {
                for j in 0..self.n_channels {
                    out.coef[(n * self.n_geos + g) * self.n_channels + j] *=
                        factor[n * self.n_channels + j];
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// 2 draws, 2 geos, 2 channels, 12 weeks of constant media.
    pub(crate) fn toy() -> Curves {
        let (n, g, m, t) = (2, 2, 2, 12);
        let coef = vec![
            10.0, 5.0, 8.0, 4.0, // draw 0: g0 (j0, j1), g1 (j0, j1)
            20.0, 2.0, 16.0, 1.0, // draw 1
        ];
        let ec = vec![1.0, 2.0, 0.5, 1.0];
        let alpha = vec![0.5, 0.0, 0.3, 0.7];
        let slope = vec![1.0, 2.0];
        let media = vec![1.0; g * m * t];
        Curves::new(n, g, m, t, 3, coef, ec, alpha, slope, media).unwrap()
    }

    #[test]
    fn steady_media_gives_steady_adstock() {
        let c = toy();
        // after the window fills, adstock of constant media is the media (normalised)
        let r = c.channel_revenue(0, 5, 6);
        // draw 0: geos 10 and 8, hill(1; ec 1, slope 1) = 0.5
        assert_relative_eq!(r[0], 18.0 * 0.5, epsilon = 1e-12);
        // draw 1: ec 0.5 -> 1/1.5
        assert_relative_eq!(r[1], 36.0 / 1.5, epsilon = 1e-12);
    }

    #[test]
    fn decision_table_at_one_matches_the_plan() {
        let c = toy();
        let tab = c.decision_table(6, 9, 2, &[0.0, 1.0, 2.0]).unwrap();
        for n in 0..2 {
            for j in 0..2 {
                let plan = c.channel_revenue(j, 6, 11)[n];
                assert_relative_eq!(tab[(n * 2 + j) * 3 + 1], plan, epsilon = 1e-12);
                // more spend never earns less
                assert!(tab[(n * 2 + j) * 3 + 2] >= tab[(n * 2 + j) * 3 + 1]);
                assert!(tab[(n * 2 + j) * 3] <= tab[(n * 2 + j) * 3 + 1]);
            }
        }
        // multiplier 0 still earns the carryover from before the decision
        assert!(tab[0] > 0.0);
    }

    #[test]
    fn signal_of_a_go_dark_is_the_lost_revenue() {
        let c = toy();
        let (g, t) = (2, 12);
        let mut mult = vec![1.0; g * t];
        mult[6..9].fill(0.0); // geo 0, weeks 6-8
        let mut weights = vec![0.0; g * t];
        weights[6..9].fill(1.0);
        let (sig, tot) = c
            .signal(&[Perturbation { channel: 1, mult }], &weights)
            .unwrap();
        // channel 1 in draw 0 has alpha 0: no carryover, the window sees all of it
        let lost = 5.0 * (1.0 / (1.0 + 4.0)) * 3.0; // hill(1; ec 2, slope 2) = 1/5
        assert_relative_eq!(sig[0], -lost, epsilon = 1e-12);
        assert_relative_eq!(tot[0], -lost, epsilon = 1e-12);
        // draw 1 has carryover (alpha 0.7): the total loss exceeds what the window sees
        assert!(tot[1] < sig[1]);
    }

    #[test]
    fn channel_factors_scale_revenue() {
        let c = toy();
        let f = c.with_channel_factors(&[2.0, 1.0, 0.5, 1.0]).unwrap();
        let a = c.channel_revenue(0, 0, 12);
        let b = f.channel_revenue(0, 0, 12);
        assert_relative_eq!(b[0], 2.0 * a[0], epsilon = 1e-12);
        assert_relative_eq!(b[1], 0.5 * a[1], epsilon = 1e-12);
    }

    #[test]
    fn bad_shapes_are_refused() {
        assert!(
            Curves::new(
                1,
                1,
                1,
                1,
                1,
                vec![],
                vec![1.0],
                vec![0.1],
                vec![1.0],
                vec![1.0]
            )
            .is_err()
        );
        assert!(
            Curves::new(
                1,
                1,
                1,
                1,
                1,
                vec![1.0],
                vec![1.0],
                vec![1.5],
                vec![1.0],
                vec![1.0]
            )
            .is_err()
        );
    }
}

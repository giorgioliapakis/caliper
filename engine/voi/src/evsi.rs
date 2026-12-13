//! Preposterior analysis: what a test is worth to the budget decision.
//!
//! For a decision problem and the posterior's draws, `U_n(d)` is draw `n`'s
//! profit from decision `d` (`table[n][j][k]` revenue minus spend). Today's
//! decision `d0` maximises the posterior mean of `U`. A test's readout `y`
//! measures a quantity with value `signal[n]` under draw `n`: in the test's
//! own units, `y = signal[n] / c + e` with `e ~ N(0, se^2)` the readout's
//! noise (placebo-calibrated, D276) and `c` the factor by which the window
//! misses long-run value (1 without a growth loop; with one, quantiles of the
//! brand's belief about it, D240-D241, integrated out of the likelihood).
//!
//! The expected value of sample information is
//! `EVSI = E_y[ U_true(d(y)) - U_true(d0) ]`, where `true` is the world (a draw
//! from the posterior), `y` its readout and `d(y)` the decision re-optimised on
//! the posterior after the readout. The posterior after `y` is the draws
//! reweighted by the likelihood of `y` (importance reweighting: the
//! calibrated refit equals the reweighted base posterior on the core's
//! calibration truth check, D203, D258).
//!
//! Estimated by simulation over `n_outer` worlds. For each, a true draw `n_i`
//! (stratified over the draws), a readout `y_i` (normal quantiles, Latin
//! hypercube), the decision `d_i` re-optimised on the reweighted draws, and
//! the gain. The draws are the prior here (each equally likely), so the
//! reweighted draws are that prior's exact posterior, the true draw among
//! them, and both estimators below are unbiased for the value of the test
//! against this discrete prior:
//! * the posterior-expected gain `sum_n w_n (U_n(d_i) - U_n(d0))`, never
//!   negative, lower in variance: the reported value;
//! * the realised gain `U_{n_i}(d_i) - U_{n_i}(d0)`, a check.
//!
//! A test that teaches nothing leaves every weight equal, so `d_i = d0` and
//! gains nothing; a perfect test puts all weight on the true draw and gains
//! the value of perfect information. What remains is the error of using
//! finitely many draws as the posterior, which the decision can exploit
//! a little (an optimiser's curse); it shrinks with more draws.
//!
//! The same outer worlds (seed) for every candidate test give common random
//! numbers, so differences between candidates are sharper than each value.
//!
//! When a readout leaves fewer than `min_ess` effective draws (a sharp test,
//! or one far from the posterior), reweighting rests on a handful of draws and
//! the re-optimised plan chases their noise. Then the update is the linear
//! Gaussian one instead (Bayes linear, as the lab's pooled score falls back to
//! a Gaussian combination, D258): each option's expected revenue moves by its
//! posterior regression on the readout,
//! `E[U | y] = E[U] + Cov(U, z) / (Var z + se^2) (y - E z)`, `z = signal / c`,
//! floored at zero revenue. The ranking and the acting use the same rule
//! (`update`), so what a test is promised is what acting on it does.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Serialize;

use crate::decision::Problem;
use crate::error::{Result, VoiError};

/// Per-draw profit of every option: `table[n][j][k] - cost[j][k]`.
pub struct Utilities<'a> {
    pub n_draws: usize,
    pub table: &'a [f64],
    pub problem: &'a Problem,
}

impl<'a> Utilities<'a> {
    pub fn new(table: &'a [f64], problem: &'a Problem) -> Result<Self> {
        let mk = problem.n_channels * problem.n_levels;
        if table.is_empty() || !table.len().is_multiple_of(mk) {
            return Err(VoiError::Shape(format!(
                "the table has {} values, not a multiple of channels x levels = {mk}",
                table.len()
            )));
        }
        if table.iter().any(|v| !v.is_finite()) {
            return Err(VoiError::Invalid("the table must be finite".into()));
        }
        Ok(Self {
            n_draws: table.len() / mk,
            table,
            problem,
        })
    }

    fn mk(&self) -> usize {
        self.problem.n_channels * self.problem.n_levels
    }

    /// Draw `n`'s profit from `choice`.
    pub fn of(&self, n: usize, choice: &[usize]) -> f64 {
        let mk = self.mk();
        self.problem
            .profit(&self.table[n * mk..(n + 1) * mk], choice)
    }

    /// Weighted mean revenue per option (weights sum to one).
    pub fn mean_value(&self, w: &[f64]) -> Vec<f64> {
        let mk = self.mk();
        let mut v = vec![0.0; mk];
        for (n, &wn) in w.iter().enumerate() {
            if wn == 0.0 {
                continue;
            }
            let row = &self.table[n * mk..(n + 1) * mk];
            for (a, b) in v.iter_mut().zip(row) {
                *a += wn * b;
            }
        }
        v
    }

    /// The best decision on the posterior mean (today's decision).
    pub fn prior_decision(&self) -> Vec<usize> {
        let w = vec![1.0 / self.n_draws as f64; self.n_draws];
        self.problem.optimise(&self.mean_value(&w))
    }
}

/// What a test would measure.
#[derive(Clone, Debug)]
pub struct Measurement {
    /// Per draw: the readout's expected value before the window factor.
    pub signal: Vec<f64>,
    /// The readout's standard error.
    pub se: f64,
    /// Equal-weight quantiles of the window factor `c` (`[1.0]` without one).
    pub carry: Vec<f64>,
    /// The channels the test changes. When given, the fallback update (below
    /// the ESS floor) scales only their revenue; empty: Bayes linear on every
    /// option.
    pub channels: Vec<usize>,
    /// The test only raised spend above today's level (heavy-up, scale-up).
    pub above_only: bool,
    /// How much of a tested channel's error the fallback passes to the
    /// untested ones (0 to 1): they scale by `theta^pool`. A model that
    /// overstates one channel tends to overstate the others too; with 0, a
    /// test that shows one channel is weaker than the model said moves money
    /// to untested channels the model overstates as much.
    pub pool: f64,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub n_outer: usize,
    pub seed: u64,
    /// A decision counts as changed when it moves at least this much spend
    /// (sum of absolute changes over channels) and is expected, after the
    /// readout, to gain at least `gain_threshold` over today's: a plan that
    /// flips between options the model can't tell apart hasn't changed.
    pub change_threshold: f64,
    pub gain_threshold: f64,
    /// Below this many effective draws the linear Gaussian update replaces
    /// reweighting (0: always reweight).
    pub min_ess: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Evsi {
    /// Mean realised gain: the true draw's profit under the updated decision
    /// less under today's (the value reported; unbiased whatever the update
    /// rule, since the update only picks the decision).
    pub evsi: f64,
    pub evsi_se: f64,
    /// Mean posterior-expected gain (a check: the same expectation when the
    /// update is exact Bayes, less variance; biased under the fallback).
    pub evsi_posterior: f64,
    pub evsi_posterior_se: f64,
    /// Share of outer worlds where the decision changes materially.
    pub p_change: f64,
    pub p_change_se: f64,
    /// Per channel: the mean change in spend when the decision changes.
    pub mean_shift: Vec<f64>,
    /// Per channel: share of outer worlds where its spend rises / falls.
    pub p_up: Vec<f64>,
    pub p_down: Vec<f64>,
    /// Effective draws after reweighting: median and 10th percentile.
    pub ess_median: f64,
    pub ess_p10: f64,
    /// Share of outer worlds updated by the linear rule (ESS below the floor).
    pub p_linear: f64,
    pub n_outer: usize,
}

/// Expected value of perfect information: the mean over draws of the best
/// decision for that draw against today's decision. The ceiling on what any
/// test can be worth.
pub fn evpi(u: &Utilities, d0: &[usize]) -> (f64, f64) {
    let mk = u.mk();
    let gains: Vec<f64> = (0..u.n_draws)
        .into_par_iter()
        .map(|n| {
            let row = &u.table[n * mk..(n + 1) * mk];
            let best = u.problem.optimise(row);
            u.problem.profit(row, &best) - u.problem.profit(row, d0)
        })
        .collect();
    mean_se(&gains)
}

fn mean_se(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    if x.len() < 2 {
        return (m, f64::NAN);
    }
    let v = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, (v / n).sqrt())
}

/// The likelihood weights of readout `y` over the draws (self-normalised),
/// with draw `skip` left out if given. Returns the weights and their
/// effective sample size.
pub fn weights(meas: &Measurement, y: f64, skip: Option<usize>) -> (Vec<f64>, f64) {
    let n = meas.signal.len();
    let q = meas.carry.len() as f64;
    let mut logw = vec![f64::NEG_INFINITY; n];
    for (i, s) in meas.signal.iter().enumerate() {
        if Some(i) == skip {
            continue;
        }
        // log mean over the carry quantiles of N(y; s / c, se)
        let mut terms = Vec::with_capacity(meas.carry.len());
        for c in &meas.carry {
            let z = (y - s / c) / meas.se;
            terms.push(-0.5 * z * z);
        }
        let top = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = terms.iter().map(|t| (t - top).exp()).sum();
        logw[i] = top + (sum / q).ln();
    }
    let top = logw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut w: Vec<f64> = logw.iter().map(|l| (l - top).exp()).collect();
    let z: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= z);
    let ess = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
    (w, ess)
}

/// The pooled factor's bounds: untested channels scale by at most this much
/// (and its inverse) before the `pool` power.
pub const POOL_MIN: f64 = 0.25;

/// The linear Gaussian update's moments for one measurement: per option the
/// posterior mean revenue and its covariance with the readout `z = signal / c`.
pub struct Linear {
    mean_u: Vec<f64>,
    cov_uz: Vec<f64>,
    mean_z: f64,
    var_z: f64,
    /// Per option: whether its channel is one the test changes (empty: none given).
    tested: Vec<bool>,
    /// Per option: today's level's option index in the same channel, and
    /// whether the option is above it.
    base: Vec<usize>,
    above: Vec<bool>,
    above_only: bool,
    pool: f64,
}

impl Linear {
    pub fn new(u: &Utilities, meas: &Measurement) -> Self {
        let n = u.n_draws;
        let mk = u.mk();
        let w = vec![1.0 / n as f64; n];
        let mean_u = u.mean_value(&w);
        let q = meas.carry.len() as f64;
        let inv_c = meas.carry.iter().map(|c| 1.0 / c).sum::<f64>() / q;
        let inv_c2 = meas.carry.iter().map(|c| 1.0 / (c * c)).sum::<f64>() / q;
        let ms = meas.signal.iter().sum::<f64>() / n as f64;
        let ms2 = meas.signal.iter().map(|s| s * s).sum::<f64>() / n as f64;
        let mean_z = ms * inv_c;
        let var_z = (ms2 * inv_c2 - mean_z * mean_z).max(0.0);
        let mut cov_us = vec![0.0; mk];
        for (i, s) in meas.signal.iter().enumerate() {
            let row = &u.table[i * mk..(i + 1) * mk];
            let ds = (s - ms) / n as f64;
            for (c, (a, m)) in cov_us.iter_mut().zip(row.iter().zip(&mean_u)) {
                *c += (a - m) * ds;
            }
        }
        let cov_uz = cov_us.iter().map(|c| c * inv_c).collect();
        let kn = u.problem.n_levels;
        let tested = if meas.channels.is_empty() {
            Vec::new()
        } else {
            (0..mk).map(|i| meas.channels.contains(&(i / kn))).collect()
        };
        let sq = &u.problem.status_quo;
        let base = (0..mk).map(|i| (i / kn) * kn + sq[i / kn]).collect();
        let above = (0..mk).map(|i| i % kn > sq[i / kn]).collect();
        Self {
            mean_u,
            cov_uz,
            mean_z,
            var_z,
            tested,
            base,
            above,
            above_only: meas.above_only,
            pool: meas.pool.clamp(0.0, 1.0),
        }
    }

    /// The tested channels' scale after readout `y`: a Gaussian prior on a
    /// common factor `theta` on their effect, mean 1 and the readout's relative
    /// posterior variance, times the readout's likelihood `y ~ N(theta E z,
    /// se^2)` (the product rule, D258), floored at zero.
    pub fn scale(&self, y: f64, se: f64) -> f64 {
        if self.mean_z.abs() < 1e-12 * (1.0 + se) {
            return 1.0;
        }
        let v = (self.var_z / (self.mean_z * self.mean_z)).max(1e-12);
        let p_obs = self.mean_z * self.mean_z / (se * se);
        let theta = (1.0 / v + p_obs * (y / self.mean_z)) / (1.0 / v + p_obs);
        theta.max(0.0)
    }

    /// Posterior mean revenue per option after readout `y` with error `se`.
    /// With the tested channels known, their revenue scales by `scale`, and the
    /// others by its shared part, `theta^pool` (theta bounded to [1/4, 4] first),
    /// not through the posterior's correlations (a readout far outside what the
    /// model expected says the model is wrong, and it tends to be wrong the
    /// same way for every channel). Only the change from today's level scales,
    /// `R(m) = R(1) + t (R(m) - R(1))`; for a tested channel the test only
    /// raised (`above_only`), only its levels above today's: a heavy-up
    /// measures the curve above the plan, not below it.
    /// Otherwise Bayes linear on every option.
    pub fn value(&self, y: f64, se: f64) -> Vec<f64> {
        if !self.tested.is_empty() {
            let th = self.scale(y, se);
            // the shared part of the error, bounded so one noisy readout can't zero
            // (or multiply) every other channel
            let th_other = th.clamp(POOL_MIN, 1.0 / POOL_MIN).powf(self.pool);
            return (0..self.mean_u.len())
                .map(|i| {
                    let m = self.mean_u[i];
                    if self.tested[i] && self.above_only && !self.above[i] {
                        return m;
                    }
                    let t = if self.tested[i] { th } else { th_other };
                    let r1 = self.mean_u[self.base[i]];
                    (r1 + t * (m - r1)).max(0.0)
                })
                .collect();
        }
        let g = (y - self.mean_z) / (self.var_z + se * se);
        self.mean_u
            .iter()
            .zip(&self.cov_uz)
            .map(|(m, c)| (m + c * g).max(0.0))
            .collect()
    }
}

/// The posterior after readout `y`: mean revenue per option, the draw weights
/// if reweighting was used (None: the linear rule), and the effective draws.
pub struct Update {
    pub value: Vec<f64>,
    pub weights: Option<Vec<f64>>,
    pub ess: f64,
}

/// Reweight the draws by `y`'s likelihood; below `min_ess` effective draws use
/// the linear Gaussian update (`lin`, built once per measurement) instead.
pub fn update(u: &Utilities, meas: &Measurement, lin: &Linear, y: f64, min_ess: f64) -> Update {
    let (w, ess) = weights(meas, y, None);
    if ess >= min_ess {
        Update {
            value: u.mean_value(&w),
            weights: Some(w),
            ess,
        }
    } else {
        Update {
            value: lin.value(y, meas.se),
            weights: None,
            ess,
        }
    }
}

/// The decision after observing `y`.
pub fn decide_after(
    u: &Utilities,
    meas: &Measurement,
    y: f64,
    min_ess: f64,
) -> (Vec<usize>, Update) {
    let lin = Linear::new(u, meas);
    let up = update(u, meas, &lin, y, min_ess);
    (u.problem.optimise(&up.value), up)
}

pub fn evsi(u: &Utilities, d0: &[usize], meas: &Measurement, opt: &Options) -> Result<Evsi> {
    let n = u.n_draws;
    if meas.signal.len() != n {
        return Err(VoiError::Shape(format!(
            "the signal has {} draws, the table {n}",
            meas.signal.len()
        )));
    }
    if !(meas.se.is_finite() && meas.se > 0.0) {
        return Err(VoiError::Invalid(
            "the readout's se must be positive".into(),
        ));
    }
    if meas.carry.is_empty() || meas.carry.iter().any(|c| !(c.is_finite() && *c > 0.0)) {
        return Err(VoiError::Invalid("carry factors must be positive".into()));
    }
    if meas.signal.iter().any(|s| !s.is_finite()) {
        return Err(VoiError::Invalid("the signal must be finite".into()));
    }
    if opt.n_outer < 2 || n < 2 {
        return Err(VoiError::Invalid(
            "need at least 2 outer worlds and 2 draws".into(),
        ));
    }
    let s = opt.n_outer;
    // stratified true draws, Latin-hypercube normal errors, uniform carry quantiles
    let mut rng = ChaCha8Rng::seed_from_u64(opt.seed);
    let mut perm: Vec<usize> = (0..s).collect();
    for i in (1..s).rev() {
        let k = rng.random_range(0..=i);
        perm.swap(i, k);
    }
    let worlds: Vec<(usize, f64, usize)> = (0..s)
        .map(|i| {
            let ni = (((i as f64 + rng.random::<f64>()) / s as f64) * n as f64) as usize;
            let p = (perm[i] as f64 + rng.random::<f64>()) / s as f64;
            let z = caliper_geo::special::norm_ppf(p.clamp(1e-12, 1.0 - 1e-12));
            let qi = rng.random_range(0..meas.carry.len());
            (ni.min(n - 1), z, qi)
        })
        .collect();
    let m = u.problem.n_channels;
    let kn = u.problem.n_levels;
    let base_spend: Vec<f64> = (0..m).map(|j| u.problem.cost[j * kn + d0[j]]).collect();
    let u0: Vec<f64> = (0..n).map(|i| u.of(i, d0)).collect();
    let lin = Linear::new(u, meas);
    struct Out {
        linear: bool,
        realised: f64,
        posterior: f64,
        changed: bool,
        shift: Vec<f64>,
        ess: f64,
    }
    let outs: Vec<Out> = worlds
        .par_iter()
        .map(|&(ni, z, qi)| {
            let y = meas.signal[ni] / meas.carry[qi] + meas.se * z;
            let up = update(u, meas, &lin, y, opt.min_ess);
            let d = u.problem.optimise(&up.value);
            let realised = u.of(ni, &d) - u0[ni];
            let posterior: f64 = match &up.weights {
                Some(w) => w
                    .iter()
                    .enumerate()
                    .filter(|(_, wn)| **wn > 0.0)
                    .map(|(i, wn)| wn * (u.of(i, &d) - u0[i]))
                    .sum(),
                None => u.problem.profit(&up.value, &d) - u.problem.profit(&up.value, d0),
            };
            let ess = up.ess;
            let shift: Vec<f64> = (0..m)
                .map(|j| u.problem.cost[j * kn + d[j]] - base_spend[j])
                .collect();
            let moved: f64 = shift.iter().map(|v| v.abs()).sum();
            Out {
                linear: up.weights.is_none(),
                realised,
                posterior,
                changed: moved >= opt.change_threshold
                    && d != d0
                    && posterior >= opt.gain_threshold,
                shift,
                ess,
            }
        })
        .collect();
    let r: Vec<f64> = outs.iter().map(|o| o.realised).collect();
    let p: Vec<f64> = outs.iter().map(|o| o.posterior).collect();
    let (evsi, evsi_se) = mean_se(&r);
    let (evsi_posterior, evsi_posterior_se) = mean_se(&p);
    let n_changed = outs.iter().filter(|o| o.changed).count();
    let p_change = n_changed as f64 / s as f64;
    let mut mean_shift = vec![0.0; m];
    let mut p_up = vec![0.0; m];
    let mut p_down = vec![0.0; m];
    for o in &outs {
        for j in 0..m {
            if o.changed {
                mean_shift[j] += o.shift[j];
            }
            if o.shift[j] > 0.0 {
                p_up[j] += 1.0;
            } else if o.shift[j] < 0.0 {
                p_down[j] += 1.0;
            }
        }
    }
    for j in 0..m {
        if n_changed > 0 {
            mean_shift[j] /= n_changed as f64;
        }
        p_up[j] /= s as f64;
        p_down[j] /= s as f64;
    }
    let mut ess: Vec<f64> = outs.iter().map(|o| o.ess).collect();
    ess.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| ess[((ess.len() - 1) as f64 * f).round() as usize];
    Ok(Evsi {
        evsi,
        evsi_se,
        evsi_posterior,
        evsi_posterior_se,
        p_change,
        p_change_se: (p_change * (1.0 - p_change) / s as f64).sqrt(),
        mean_shift,
        p_up,
        p_down,
        ess_median: q(0.5),
        ess_p10: q(0.1),
        p_linear: outs.iter().filter(|o| o.linear).count() as f64 / s as f64,
        n_outer: s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Two channels; draw n says channel 0 returns r_n per unit at every level,
    /// channel 1 returns 1 (break-even). The decision: how to split a fixed
    /// budget of 2 units between them.
    fn setup(n: usize) -> (Vec<f64>, Problem, Vec<f64>) {
        let mults = [0.0, 1.0, 2.0];
        let cost = vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let mut table = Vec::new();
        let mut roi = Vec::new();
        for i in 0..n {
            // ROI of channel 0 spread around 1: half the draws say it pays
            let r = 0.5 + (i as f64 + 0.5) / n as f64;
            roi.push(r);
            for m in mults {
                table.push(r * m);
            }
            for m in mults {
                table.push(m);
            }
        }
        let p = Problem::new(2, 3, cost, vec![true; 6], vec![1, 1], 2.0, 200).unwrap();
        (table, p, roi)
    }

    #[test]
    fn evsi_is_between_zero_and_evpi_and_tends_to_both_limits() {
        let (table, p, roi) = setup(400);
        let u = Utilities::new(&table, &p).unwrap();
        let d0 = u.prior_decision();
        let (vpi, _) = evpi(&u, &d0);
        assert!(vpi > 0.0);
        let opt = Options {
            n_outer: 2000,
            seed: 3,
            change_threshold: 0.5,
            gain_threshold: 0.01,
            min_ess: 0.0,
        };
        let sharp = Measurement {
            signal: roi.clone(),
            se: 1e-3,
            carry: vec![1.0],
            channels: vec![],
            above_only: false,
            pool: 0.0,
        };
        let vague = Measurement {
            signal: roi.clone(),
            se: 1e3,
            carry: vec![1.0],
            channels: vec![],
            above_only: false,
            pool: 0.0,
        };
        let mid = Measurement {
            signal: roi.clone(),
            se: 0.2,
            carry: vec![1.0],
            channels: vec![],
            above_only: false,
            pool: 0.0,
        };
        let a = evsi(&u, &d0, &sharp, &opt).unwrap();
        let b = evsi(&u, &d0, &vague, &opt).unwrap();
        let c = evsi(&u, &d0, &mid, &opt).unwrap();
        assert_relative_eq!(a.evsi, vpi, epsilon = 4.0 * a.evsi_se + 1e-3);
        assert!(b.evsi.abs() < 4.0 * b.evsi_se + 1e-6);
        assert!(c.evsi > b.evsi && c.evsi < a.evsi);
        assert!(c.evsi_posterior >= 0.0);
        assert!(
            a.p_change >= c.p_change && c.p_change > b.p_change,
            "{} {} {}",
            a.p_change,
            c.p_change,
            b.p_change
        );
    }

    #[test]
    fn a_window_factor_known_exactly_changes_nothing_but_the_scale() {
        // a readout of signal / 2 with se / 2 is the same information as signal with se
        let (table, p, roi) = setup(300);
        let u = Utilities::new(&table, &p).unwrap();
        let d0 = u.prior_decision();
        let opt = Options {
            n_outer: 500,
            seed: 11,
            change_threshold: 0.5,
            gain_threshold: 0.01,
            min_ess: 0.0,
        };
        let plain = Measurement {
            signal: roi.clone(),
            se: 0.3,
            carry: vec![1.0],
            channels: vec![],
            above_only: false,
            pool: 0.0,
        };
        let carried = Measurement {
            signal: roi.clone(),
            se: 0.15,
            carry: vec![2.0],
            channels: vec![],
            above_only: false,
            pool: 0.0,
        };
        let a = evsi(&u, &d0, &plain, &opt).unwrap();
        let b = evsi(&u, &d0, &carried, &opt).unwrap();
        assert_relative_eq!(a.evsi, b.evsi, epsilon = 1e-9);
        assert_relative_eq!(a.p_change, b.p_change, epsilon = 1e-12);
    }

    #[test]
    fn a_test_of_an_irrelevant_quantity_is_worth_nothing() {
        let (table, p, _) = setup(300);
        let u = Utilities::new(&table, &p).unwrap();
        let d0 = u.prior_decision();
        // the signal is the same in every draw: nothing to learn
        let m = Measurement {
            signal: vec![1.0; 300],
            se: 0.1,
            carry: vec![1.0],
            channels: vec![],
            above_only: false,
            pool: 0.0,
        };
        let r = evsi(
            &u,
            &d0,
            &m,
            &Options {
                n_outer: 300,
                seed: 1,
                change_threshold: 0.5,
                gain_threshold: 0.01,
                min_ess: 0.0,
            },
        )
        .unwrap();
        assert!(r.evsi.abs() < 1e-9);
        assert_eq!(r.p_change, 0.0);
    }

    #[test]
    fn the_linear_update_is_exact_for_a_linear_gaussian_world() {
        // revenue of channel 0 linear in r, readout of r: Bayes linear is exact,
        // so it should agree with reweighting where reweighting has many draws
        let (table, p, roi) = setup(4000);
        let u = Utilities::new(&table, &p).unwrap();
        let m = Measurement {
            signal: roi.clone(),
            se: 0.3,
            carry: vec![1.0],
            channels: vec![],
            above_only: false,
            pool: 0.0,
        };
        let lin = Linear::new(&u, &m);
        for y in [0.6, 1.0, 1.3] {
            let (w, _) = weights(&m, y, None);
            let a = u.mean_value(&w);
            let b = lin.value(y, m.se);
            // uniform prior isn't Gaussian, so only roughly equal near the centre
            for (x, z) in a.iter().zip(&b) {
                assert!((x - z).abs() < 0.08 * x.abs().max(1.0), "{x} {z}");
            }
        }
    }

    #[test]
    fn a_floor_switches_sharp_readouts_to_the_linear_rule_and_keeps_value() {
        let (table, p, roi) = setup(400);
        let u = Utilities::new(&table, &p).unwrap();
        let d0 = u.prior_decision();
        let (vpi, _) = evpi(&u, &d0);
        let sharp = Measurement {
            signal: roi.clone(),
            se: 1e-3,
            carry: vec![1.0],
            channels: vec![0],
            above_only: false,
            pool: 0.0,
        };
        let opt = Options {
            n_outer: 800,
            seed: 5,
            change_threshold: 0.5,
            gain_threshold: 0.01,
            min_ess: 50.0,
        };
        let r = evsi(&u, &d0, &sharp, &opt).unwrap();
        assert!(r.p_linear > 0.99);
        // the linear rule still learns which side of break-even channel 0 is on
        assert!(r.evsi > 0.8 * vpi, "{} {vpi}", r.evsi);
        assert!(r.evsi_posterior >= 0.0);
    }

    #[test]
    fn heavy_up_fallback_keeps_the_tested_channel_below_today_and_pools_the_rest() {
        let (table, p, roi) = setup(400);
        let u = Utilities::new(&table, &p).unwrap();
        let meas = Measurement {
            signal: roi,
            se: 1e-6,
            carry: vec![1.0],
            channels: vec![0],
            above_only: true,
            pool: 0.5,
        };
        let lin = Linear::new(&u, &meas);
        // a readout of zero: the tested channel's effect above today is gone
        let v = lin.value(0.0, 1e-6);
        assert!(lin.scale(0.0, 1e-6) < 1e-6);
        let kn = p.n_levels;
        for (i, &got) in v.iter().enumerate() {
            let r1 = lin.mean_u[lin.base[i]];
            let m = lin.mean_u[i];
            let want = if lin.tested[i] {
                if lin.above[i] { r1 } else { m }
            } else {
                // theta 0 is bounded to 1/4 before the pool's square root
                (r1 + 0.5 * (m - r1)).max(0.0)
            };
            assert!(
                (got - want).abs() < 1e-9 * (1.0 + want.abs()),
                "{i} {got} {want}"
            );
        }
        // the untested channel's levels below today move too (above_only is the test's)
        let below_other = (kn..2 * kn).any(|i| !lin.above[i] && lin.base[i] != i);
        assert!(below_other);
    }
}

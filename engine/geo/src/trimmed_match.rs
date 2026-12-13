// Copyright 2020 Google LLC (google/trimmed_match, Apache-2.0).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Trimmed match (Chen and Au 2019, "Robust causal inference for incremental
//! return on ad spend with randomized paired geo experiments",
//! https://arxiv.org/abs/1908.02922), ported from google/trimmed_match at
//! 0be8552 (`trimmed_match/core/{estimator,geox_data_util,math_util}.cc` and
//! the Python wrapper `trimmed_match/estimator.py`).
//!
//! Geos come in pairs; within each pair one geo is treated. For pair i,
//! `delta_response[i]` and `delta_cost[i]` are treated minus control. The
//! iROAS (incremental return on ad spend: extra response per extra unit of
//! spend) is the value `theta` that makes the *trimmed mean* of the residuals
//! `delta_response - theta * delta_cost` zero: the most extreme pairs on each
//! side are dropped, which keeps a few odd pairs from driving the answer. The
//! trim rate is chosen from the data (the smallest whose standard error is
//! within `1 + 0.25 / sqrt(n)` of the minimum), and the interval inverts a
//! studentized trimmed-mean test.

use crate::error::{GeoError, Result};
use crate::special::norm_ppf;

const K_MAX_TRIM_RATE: f64 = 0.30;
const K_EXTREME_CI_WIDTH: f64 = 1e6;
const K_NORMAL_MULTIPLIER: f64 = 3.0;
const K_TIE_BREAKER: f64 = 1e-10;
const K_BOUND_IROAS: f64 = 1e10;
const K_EPSILON: f64 = 32.0 * f64::EPSILON;
/// Python wrapper: at least one pair must have |delta spend| above this.
pub const MIN_SPEND_GAP: f64 = 1e-10;
/// Largest |delta| accepted: differences and products stay finite.
const MAX_ABS_INPUT: f64 = 1e150;
/// Python wrapper: tie-breaking perturbation scale, 2^-40.
const PERTURBATION: f64 = 9.094947017729282e-13;
/// Python wrapper default: trims at most half the pairs.
pub const RATE_TO_TRIM_HALF_DATA: f64 = 0.25;

#[inline]
fn square(x: f64) -> f64 {
    x * x
}

fn calculate_ratio(numerator: f64, denominator: f64) -> f64 {
    numerator
        / if denominator == 0.0 {
            f64::MIN_POSITIVE
        } else {
            denominator
        }
}

fn almost_equal(x: f64, y: f64) -> bool {
    let margin = K_EPSILON * x.abs().max(y.abs());
    (x - y).abs() <= margin.max(K_EPSILON)
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

/// Mean of `|x(i) + x(n-1-i)|` over the untrimmed order statistics.
fn trimmed_symmetric_norm(residuals: &[f64], trim_rate: f64) -> f64 {
    let size = residuals.len();
    let n = (size as f64 * trim_rate).ceil() as usize;
    let r = sorted(residuals);
    let mut sum = 0.0;
    for i in n..size - n {
        sum += (r[i] + r[size - 1 - i]).abs();
    }
    sum / (size - 2 * n) as f64
}

/// `a x^2 - 2 b x + c >= 0` on `[min_x, max_x]`, `|x| <= bound`.
struct QuadraticInequality {
    a: f64,
    b: f64,
    c: f64,
    bound: f64,
}

impl QuadraticInequality {
    fn new(a: f64, b: f64, c: f64) -> Self {
        Self {
            a,
            b,
            c,
            bound: K_BOUND_IROAS,
        }
    }

    fn value_at(&self, x: f64) -> f64 {
        let x = self.bound.min((-self.bound).max(x));
        self.a * x * x - 2.0 * self.b * x + self.c
    }

    fn solve(&self, min_x: f64, max_x: f64) -> (f64, f64) {
        let lo = (-self.bound).max(min_x);
        let hi = self.bound.min(max_x);
        let f1 = self.value_at(lo);
        let f2 = self.value_at(hi);
        let (a, b, c) = (self.a, self.b, self.c);
        if f1 >= 0.0 && f2 >= 0.0 {
            return (lo, hi);
        }
        if f1 >= 0.0 && f2 < 0.0 {
            let xr = if a == 0.0 {
                0.5 * c / b
            } else {
                (b - (b * b - a * c).sqrt()) / a
            };
            return (lo, xr);
        }
        if f1 < 0.0 && f2 >= 0.0 {
            let xl = if a == 0.0 {
                0.5 * c / b
            } else {
                (b + (b * b - a * c).sqrt()) / a
            };
            return (xl, hi);
        }
        let disc = if almost_equal(b * b, a * c) {
            0.0
        } else {
            b * b - a * c
        };
        if disc < 0.0 || a >= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let center = b / a;
        if center >= lo && center <= hi {
            let shift = disc.sqrt() / a;
            return (center + shift, center - shift);
        }
        (f64::NAN, f64::NAN)
    }
}

#[derive(Clone, Copy, Debug)]
struct PairValues {
    dr: f64,
    dc: f64,
}

#[derive(Clone, Copy, Debug)]
struct PairedDelta {
    i: usize,
    j: usize,
    delta: f64,
}

/// `GeoxDataUtil`: pairs sorted by delta cost (ties broken), and every
/// pairwise slope `(dr_i - dr_j) / (dc_i - dc_j)`, sorted.
struct GeoxData {
    d: Vec<PairValues>,
    paired: Vec<PairedDelta>,
}

impl GeoxData {
    fn new(dr: &[f64], dc: &[f64]) -> Self {
        let mut d: Vec<PairValues> = dr
            .iter()
            .zip(dc)
            .map(|(&dr, &dc)| PairValues { dr, dc })
            .collect();
        d.sort_by(|a, b| a.dc.total_cmp(&b.dc).then(a.dr.total_cmp(&b.dr)));
        let n = d.len();
        let mut i = 1;
        while i < n {
            if d[i].dc - d[i - 1].dc <= f64::MIN_POSITIVE {
                let j = first_jump(&d, i);
                for k in i..j {
                    d[k].dc =
                        d[i - 1].dc + (K_TIE_BREAKER * (k - i + 1) as f64) / (j - i + 1) as f64;
                }
                i = j + 1;
            } else {
                i += 1;
            }
        }
        let mut paired = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        for i in 1..n {
            for j in 0..i {
                paired.push(PairedDelta {
                    i,
                    j,
                    delta: calculate_ratio(d[i].dr - d[j].dr, d[i].dc - d[j].dc),
                });
            }
        }
        // C++: delta ascending; ties by i descending, then j descending.
        paired.sort_by(|a, b| {
            a.delta
                .partial_cmp(&b.delta)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.i.cmp(&a.i))
                .then(b.j.cmp(&a.j))
        });
        Self { d, paired }
    }

    fn n(&self) -> usize {
        self.d.len()
    }

    fn residuals(&self, iroas: f64) -> Vec<f64> {
        self.d.iter().map(|p| p.dr - p.dc * iroas).collect()
    }

    fn empirical_iroas(&self) -> f64 {
        let sr: f64 = self.d.iter().map(|p| p.dr).sum();
        let sc: f64 = self.d.iter().map(|p| p.dc).sum();
        calculate_ratio(sr, sc)
    }

    // Index loops kept to mirror the C++ line by line.
    #[allow(clippy::needless_range_loop)]
    fn zeros_of_trimmed_mean(&self, trim_rate: f64) -> Vec<f64> {
        if trim_rate == 0.0 {
            return vec![self.empirical_iroas()];
        }
        let n = self.n();
        let n1 = (trim_rate * n as f64).ceil() as usize;
        let n2 = n - 1 - n1;
        let mut body = vec![false; n];
        let mut sr = 0.0;
        let mut sc = 0.0;
        for i in n1..=n2 {
            body[i] = true;
            sr += self.d[i].dr;
            sc += self.d[i].dc;
        }
        let mut candidates = vec![calculate_ratio(sr, sc)];
        let mut bounds = vec![-f64::MAX];
        for x in &self.paired {
            if body[x.i] == body[x.j] {
                continue;
            }
            let tdr = self.d[x.j].dr - self.d[x.i].dr;
            let tdc = self.d[x.j].dc - self.d[x.i].dc;
            if body[x.i] {
                sr += tdr;
                sc += tdc;
            } else {
                sr -= tdr;
                sc -= tdc;
            }
            body[x.i] = !body[x.i];
            body[x.j] = !body[x.j];
            candidates.push(calculate_ratio(sr, sc));
            bounds.push(x.delta);
        }
        bounds.push(f64::MAX);
        candidates
            .iter()
            .enumerate()
            .filter(|&(i, &c)| c >= bounds[i] && c <= bounds[i + 1])
            .map(|(_, &c)| c)
            .collect()
    }

    fn delta_relative_to(&self, index: usize) -> (f64, f64) {
        let mut lo = f64::MAX;
        let mut hi = -f64::MAX;
        for i in 0..self.n() {
            if i != index {
                let delta = calculate_ratio(
                    self.d[i].dr - self.d[index].dr,
                    self.d[i].dc - self.d[index].dc,
                );
                if delta < lo {
                    lo = delta;
                }
                if delta > hi {
                    hi = delta;
                }
            }
        }
        (lo, hi)
    }

    #[allow(clippy::needless_range_loop)]
    fn range_from_studentized_trimmed_mean(&self, trim_rate: f64, threshold: f64) -> (f64, f64) {
        let n = self.n();
        let nf = n as f64;
        let d = &self.d;
        if trim_rate == 0.0 {
            let h = threshold * threshold * nf / (nf - 1.0);
            let (mut x1, mut y1, mut x2, mut y2, mut z) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for p in d {
                x1 += p.dc;
                y1 += p.dr;
                x2 += square(p.dc);
                y2 += square(p.dr);
                z += p.dr * p.dc;
            }
            let r = 1.0 + h / nf;
            let qi = QuadraticInequality::new(
                h * x2 - r * x1 * x1,
                h * z - r * x1 * y1,
                h * y2 - r * y1 * y1,
            );
            return qi.solve(-f64::MAX, f64::MAX);
        }
        let n1 = (trim_rate * nf).ceil() as usize;
        let n2 = n - 1 - n1;
        let (r1, r2) = (self.delta_relative_to(n1), self.delta_relative_to(n2));
        let (dmin, dmax) = (r1.0.min(r2.0), r1.1.max(r2.1));
        let m = (n - 2 * n1) as f64;
        let h = threshold * threshold * m / (m - 1.0);
        let n1f = n1 as f64;
        let mut left = n1;
        let mut right = n2;
        let (mut x1, mut y1) = (0.0, 0.0);
        let mut x2 = n1f * (square(d[left].dc) + square(d[right].dc));
        let mut y2 = n1f * (square(d[left].dr) + square(d[right].dr));
        let mut z = n1f * (d[left].dr * d[left].dc + d[right].dr * d[right].dc);
        let mut body = vec![false; n];
        for i in n1..=n2 {
            body[i] = true;
            x1 += d[i].dc;
            y1 += d[i].dr;
            x2 += square(d[i].dc);
            y2 += square(d[i].dr);
            z += d[i].dr * d[i].dc;
        }
        let mut x1w = x1 + n1f * (d[left].dc + d[right].dc);
        let mut y1w = y1 + n1f * (d[left].dr + d[right].dr);
        let qi = |x1: f64, y1: f64, x2: f64, y2: f64, z: f64, x1w: f64, y1w: f64| {
            QuadraticInequality::new(
                h * (x2 - x1w * x1w / nf) - x1 * x1,
                h * (z - x1w * y1w / nf) - x1 * y1,
                h * (y2 - y1w * y1w / nf) - y1 * y1,
            )
        };
        let mut candidates: Vec<(f64, f64)> = Vec::new();
        let q0 = qi(x1, y1, x2, y2, z, x1w, y1w);
        let lc = q0.solve(-f64::MAX, dmin);
        let rc = q0.solve(dmax, f64::MAX);
        if !lc.0.is_nan() {
            candidates.push(lc);
        }
        if !rc.0.is_nan() {
            candidates.push(rc);
        }
        let mut min_x = dmin;
        for item in &self.paired {
            if item.delta < dmin - f64::MIN_POSITIVE {
                continue;
            }
            if item.delta > dmax + f64::MIN_POSITIVE {
                break;
            }
            let touches = |loc: usize| item.i == loc || item.j == loc;
            if touches(left) || touches(right) || body[item.i] != body[item.j] {
                let c = qi(x1, y1, x2, y2, z, x1w, y1w).solve(min_x, item.delta);
                if !c.0.is_nan() {
                    candidates.push(c);
                }
                min_x = item.delta;
            }
            // `for (int loc : {left, right})`: both values as they were.
            for loc in [left, right] {
                if touches(loc) {
                    x2 -= n1f * square(d[loc].dc);
                    y2 -= n1f * square(d[loc].dr);
                    z -= n1f * d[loc].dr * d[loc].dc;
                    let other = if item.i == loc { item.j } else { item.i };
                    x2 += n1f * square(d[other].dc);
                    y2 += n1f * square(d[other].dr);
                    z += n1f * d[other].dr * d[other].dc;
                }
            }
            if touches(left) {
                left = if item.i == left { item.j } else { item.i };
            }
            if touches(right) {
                right = if item.i == right { item.j } else { item.i };
            }
            x1w = x1 + n1f * (d[left].dc + d[right].dc);
            y1w = y1 + n1f * (d[left].dr + d[right].dr);
            if body[item.i] == body[item.j] {
                continue;
            }
            let (pi, pj) = (d[item.i], d[item.j]);
            let s = if body[item.i] { 1.0 } else { -1.0 };
            x1 += s * (pj.dc - pi.dc);
            y1 += s * (pj.dr - pi.dr);
            x2 += s * (square(pj.dc) - square(pi.dc));
            y2 += s * (square(pj.dr) - square(pi.dr));
            z += s * (pj.dr * pj.dc - pi.dr * pi.dc);
            x1w += s * (pj.dc - pi.dc);
            y1w += s * (pj.dr - pi.dr);
            body[item.i] = !body[item.i];
            body[item.j] = !body[item.j];
        }
        let mut lo = f64::MAX;
        let mut hi = -f64::MAX;
        for c in &candidates {
            if c.0.is_nan() {
                continue;
            }
            lo = lo.min(c.0);
            hi = hi.max(c.1);
        }
        if lo > hi {
            (f64::NAN, f64::NAN)
        } else {
            (lo, hi)
        }
    }
}

fn first_jump(d: &[PairValues], i: usize) -> usize {
    let n = d.len();
    if i < 1 {
        return 1;
    }
    if i >= n {
        return n;
    }
    let mut j = i;
    while j < n && d[j].dc - d[i - 1].dc < K_TIE_BREAKER {
        j += 1;
    }
    j
}

/// One candidate trim rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrimAndError {
    pub trim_rate: f64,
    pub iroas: f64,
    pub std_error: f64,
}

/// `estimator.Report`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrimmedMatchReport {
    pub estimate: f64,
    pub std_error: f64,
    pub trim_rate: f64,
    pub confidence: f64,
    pub normal_quantile: f64,
    pub conf_interval_low: f64,
    pub conf_interval_up: f64,
    /// `delta_response - delta_cost * estimate`, input order.
    pub epsilons: Vec<f64>,
    /// Indices (input order) of the pairs the estimate trimmed.
    pub trimmed_pairs: Vec<usize>,
    pub candidate_results: Vec<TrimAndError>,
}

/// The trimmed match estimator (`estimator.TrimmedMatch`, Python wrapper
/// semantics: ties are broken by the same tiny perturbation).
pub struct TrimmedMatch {
    delta_response: Vec<f64>,
    delta_cost: Vec<f64>,
    /// The Python wrapper's max trim rate (checked against `trim_rate`).
    max_trim_rate: f64,
    /// The C++ core's (clamped) max trim rate.
    core_max_trim_rate: f64,
    data: GeoxData,
}

/// numpy's `np.unique(x).size != x.size` for finite floats.
fn has_ties(x: &mut [f64]) -> bool {
    x.sort_by(|a, b| a.total_cmp(b));
    x.windows(2).any(|w| w[0] == w[1])
}

fn median(x: &[f64]) -> f64 {
    let s = sorted(x);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

impl TrimmedMatch {
    pub fn new(delta_response: &[f64], delta_cost: &[f64], max_trim_rate: f64) -> Result<Self> {
        let n = delta_response.len();
        if n != delta_cost.len() {
            return Err(GeoError::Shape(
                "Lengths of delta_response and delta_spend differ.".into(),
            ));
        }
        if max_trim_rate < 0.0 {
            return Err(GeoError::Invalid("max_trim_rate is negative.".into()));
        }
        if n < 2 {
            return Err(GeoError::Invalid(
                "trimmed match needs at least 2 pairs".into(),
            ));
        }
        // Non-finite or huge values would make NaN pairwise slopes, which the
        // reference sorts as if equal and Rust's sort may panic on.
        if let Some(i) = delta_response
            .iter()
            .zip(delta_cost)
            .position(|(r, c)| !(r.abs() <= MAX_ABS_INPUT && c.abs() <= MAX_ABS_INPUT))
        {
            return Err(GeoError::Invalid(format!(
                "delta_response and delta_cost must be finite numbers no larger than 1e150 \
                 in size; pair {i} is ({}, {})",
                delta_response[i], delta_cost[i]
            )));
        }
        if delta_cost.iter().fold(0.0f64, |m, v| m.max(v.abs())) < MIN_SPEND_GAP {
            return Err(GeoError::Invalid(
                "delta_spends are all too close to 0!".into(),
            ));
        }
        // Ties in delta spend (2), in the pairwise slopes only (1), or none (0).
        let ties = if has_ties(&mut delta_cost.to_vec()) {
            2
        } else {
            let mut theta = Vec::with_capacity(n * (n - 1) / 2);
            for i in 0..n {
                for j in i + 1..n {
                    theta.push(
                        (delta_response[i] - delta_response[j]) / (delta_cost[i] - delta_cost[j]),
                    );
                }
            }
            u8::from(has_ties(&mut theta))
        };
        let (mut pr, mut pc) = (vec![0.0; n], vec![0.0; n]);
        if ties > 0 {
            let base: Vec<f64> = (0..n).map(|i| (i as f64).powf(1.5)).collect();
            let med = median(&base);
            pr = base.iter().map(|v| (v - med) * PERTURBATION).collect();
            if ties == 2 {
                pc = (0..n)
                    .map(|i| (i as f64 - n as f64 * 0.5) * PERTURBATION)
                    .collect();
            }
        }
        // `_VectorPerturb`: (x + tiny) * (1 + y).
        let dr: Vec<f64> = delta_response
            .iter()
            .zip(&pr)
            .map(|(x, y)| (x + f64::MIN_POSITIVE) * (1.0 + y))
            .collect();
        let dc: Vec<f64> = delta_cost
            .iter()
            .zip(&pc)
            .map(|(x, y)| (x + f64::MIN_POSITIVE) * (1.0 + y))
            .collect();
        let wrapper_max = (0.5 - 1.0 / n as f64).min(max_trim_rate);
        let core_max = if wrapper_max >= K_MAX_TRIM_RATE {
            K_MAX_TRIM_RATE
        } else {
            wrapper_max.max(0.0)
        };
        Ok(Self {
            delta_response: delta_response.to_vec(),
            delta_cost: delta_cost.to_vec(),
            max_trim_rate,
            core_max_trim_rate: core_max,
            data: GeoxData::new(&dr, &dc),
        })
    }

    pub fn n_pairs(&self) -> usize {
        self.delta_response.len()
    }

    /// The root of the trimmed-mean equation (smallest symmetric norm if several).
    pub fn iroas(&self, trim_rate: f64) -> Result<f64> {
        if !(0.0..=self.core_max_trim_rate).contains(&trim_rate) {
            return Err(GeoError::Invalid(format!(
                "trim_rate {trim_rate} is outside [0, {}]",
                self.core_max_trim_rate
            )));
        }
        if trim_rate == 0.0 {
            return Ok(self.data.empirical_iroas());
        }
        let c = self.data.zeros_of_trimmed_mean(trim_rate);
        match c.len() {
            0 => Err(GeoError::Invalid(
                "Incremental cost for the untrimmed geo pairs is 0".into(),
            )),
            1 => Ok(c[0]),
            _ => {
                let mut best = f64::MAX;
                let mut out = 0.0;
                for &x in &c {
                    let norm = trimmed_symmetric_norm(&self.data.residuals(x), trim_rate);
                    if norm < best {
                        best = norm;
                        out = x;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Eq (8.2) of the paper: sqrt(asymptotic variance / n). Callers keep
    /// `trim_rate` within the core maximum, so `n1 <= n - 1 - n1`.
    ///
    /// `ceil(trim_rate * n)` is the reference's: for some rates it is one
    /// more than `trim_rate * n` suggests (e.g. (7/25) * 25 = 7.000000000000001
    /// trims 8 pairs), while `trimmed_pairs` rounds and reports 7. Kept for
    /// parity; don't "fix" one without the other.
    fn std_error(&self, trim_rate: f64, iroas: f64) -> f64 {
        let n = self.data.n();
        let res = self.data.residuals(iroas);
        let n1 = (trim_rate * n as f64).ceil() as usize;
        let n2 = n - 1 - n1;
        let mut rc: Vec<(f64, f64)> = res
            .iter()
            .zip(&self.data.d)
            .map(|(&r, p)| (r, p.dc))
            .collect();
        // Stable sort; the C++ std::sort may order tied residuals
        // differently, which only matters if a tie straddles the trim
        // boundary (the ties_* fixtures pass).
        rc.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ss = n1 as f64 * (square(rc[n1].0) + square(rc[n2].0));
        let mut tc = 0.0;
        for &(r, c) in &rc[n1..=n2] {
            tc += c;
            ss += square(r);
        }
        tc /= n as f64;
        let var = ss / (square(tc) * n as f64);
        (var / n as f64).sqrt()
    }

    /// `Report(confidence, trim_rate)`. A `trim_rate` outside
    /// `[0, max_trim_rate]` (default -1) chooses it from the data.
    pub fn report(&self, confidence: f64, trim_rate: f64) -> Result<TrimmedMatchReport> {
        if confidence <= 0.0 || confidence > 1.0 {
            return Err(GeoError::Invalid("Confidence is outside of (0, 1]".into()));
        }
        if trim_rate > self.max_trim_rate {
            return Err(GeoError::Invalid(format!(
                "trim_rate {trim_rate} is greater than max_trim_rate which is {}.",
                self.max_trim_rate
            )));
        }
        let nq = norm_ppf(0.5 + 0.5 * confidence);
        let n = self.data.n();
        let max_trim = self.core_max_trim_rate;
        let mut candidates = Vec::new();
        let chosen = if (0.0..=max_trim).contains(&trim_rate) {
            let iroas = self.iroas(trim_rate)?;
            let r = TrimAndError {
                trim_rate,
                iroas,
                std_error: self.std_error(trim_rate, iroas),
            };
            candidates.push(r);
            r
        } else {
            let max_num_trim = (max_trim * n as f64).ceil() as usize;
            for i in 0..=max_num_trim {
                let rate = i as f64 / n as f64;
                if rate > max_trim {
                    break;
                }
                let iroas = self.iroas(rate)?;
                candidates.push(TrimAndError {
                    trim_rate: rate,
                    iroas,
                    std_error: self.std_error(rate, iroas),
                });
            }
            let min_err = candidates
                .iter()
                .map(|c| c.std_error)
                .fold(f64::INFINITY, |a, b| if b < a { b } else { a });
            let cut = (1.0 + 0.25 / (n as f64).sqrt()) * min_err;
            *candidates
                .iter()
                .find(|c| c.std_error <= cut)
                .unwrap_or(&candidates[0])
        };
        // The C++ core CHECKs this in RangeFromStudentizedTrimmedMean; only a
        // caller-fixed trim rate on very few pairs can reach it.
        if chosen.trim_rate > 0.0 && n < 2 * (chosen.trim_rate * n as f64).ceil() as usize + 2 {
            return Err(GeoError::Invalid(
                "Less than 2 values are left after trimming".into(),
            ));
        }
        let (mut lo, mut hi) = self
            .data
            .range_from_studentized_trimmed_mean(chosen.trim_rate, nq);
        if hi - lo > K_EXTREME_CI_WIDTH * chosen.std_error {
            let w = chosen.std_error * nq * K_NORMAL_MULTIPLIER;
            lo = chosen.iroas - w;
            hi = chosen.iroas + w;
        }
        let epsilons: Vec<f64> = self
            .delta_response
            .iter()
            .zip(&self.delta_cost)
            .map(|(r, c)| r - c * chosen.iroas)
            .collect();
        // Ranks by numpy argsort, trimmed: rank < k or rank > n - k - 1 with
        // k = np.round(n * trim_rate) (half to even).
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| epsilons[a].total_cmp(&epsilons[b]));
        let mut ranks = vec![0usize; n];
        for (r, &i) in order.iter().enumerate() {
            ranks[i] = r;
        }
        let k = (n as f64 * chosen.trim_rate).round_ties_even();
        let trimmed_pairs = (0..n)
            .filter(|&i| (ranks[i] as f64) < k || ranks[i] as f64 > n as f64 - k - 1.0)
            .collect();
        Ok(TrimmedMatchReport {
            estimate: chosen.iroas,
            std_error: chosen.std_error,
            trim_rate: chosen.trim_rate,
            confidence,
            normal_quantile: nq,
            conf_interval_low: lo,
            conf_interval_up: hi,
            epsilons,
            trimmed_pairs,
            candidate_results: candidates,
        })
    }
}

/// Post-analysis totals (`calculate_experiment_results`): incremental
/// response = iROAS x incremental cost, bounds swapped when the cost is negative.
pub fn incremental_response(report: &TrimmedMatchReport, incremental_cost: f64) -> (f64, f64, f64) {
    incremental_response_from(
        report.estimate,
        report.conf_interval_low,
        report.conf_interval_up,
        incremental_cost,
    )
}

/// [`incremental_response`] from an iROAS estimate and interval.
pub fn incremental_response_from(
    iroas: f64,
    iroas_low: f64,
    iroas_up: f64,
    incremental_cost: f64,
) -> (f64, f64, f64) {
    let est = iroas * incremental_cost;
    if incremental_cost >= 0.0 {
        (
            est,
            iroas_low * incremental_cost,
            iroas_up * incremental_cost,
        )
    } else {
        (
            est,
            iroas_up * incremental_cost,
            iroas_low * incremental_cost,
        )
    }
}

// ---------------------------------------------------------------------------
// Pair-design utilities (`trimmed_match/design`).

/// One geo pair from [`pair_geos`].
#[derive(Clone, Debug, PartialEq)]
pub struct GeoPair {
    pub pair: usize,
    pub geo1: usize,
    pub geo2: usize,
    pub distance: f64,
}

/// `TrimmedMatchGeoXDesign.create_geo_pairs`: geos ranked by a weighted
/// score of their (training) metric totals, consecutive geos paired, pairs
/// numbered from the least similar (pair 1) to the most similar. With an
/// odd number of geos the one with the largest `response` total is left out.
///
/// `training[m][g]` is metric m's total for geo g over the training window,
/// `weights[m]` its weight, `response[g]` the geo's total response, and
/// `geo_order[g]` the rank of the geo's id (ties in score break by id).
pub fn pair_geos(
    training: &[Vec<f64>],
    weights: &[f64],
    response: &[f64],
    geo_order: &[usize],
) -> Vec<GeoPair> {
    let n = response.len();
    let mut geos: Vec<usize> = (0..n).collect();
    if n % 2 == 1 {
        // pandas sort_values(ascending=False) is quicksort; the first max wins.
        let mut best = 0;
        for g in 1..n {
            if response[g] > response[best] {
                best = g;
            }
        }
        geos.retain(|&g| g != best);
    }
    let totals: Vec<f64> = training
        .iter()
        .map(|m| geos.iter().map(|&g| m[g]).sum())
        .collect();
    let score = |g: usize| -> f64 {
        training
            .iter()
            .zip(weights)
            .zip(&totals)
            .map(|((m, w), t)| w * (m[g] / t))
            .sum()
    };
    let mut ordered = geos.clone();
    ordered.sort_by(|&a, &b| {
        score(b)
            .total_cmp(&score(a))
            .then(geo_order[a].cmp(&geo_order[b]))
    });
    let mut pairs: Vec<GeoPair> = ordered
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| {
            let d = training
                .iter()
                .zip(weights)
                .zip(&totals)
                .map(|((m, w), t)| w * ((m[p[0]] - m[p[1]]).abs() / t))
                .sum();
            GeoPair {
                pair: 0,
                geo1: p[0],
                geo2: p[1],
                distance: d,
            }
        })
        .collect();
    pairs.sort_by(|a, b| {
        b.distance
            .total_cmp(&a.distance)
            .then(geo_order[a.geo1].cmp(&geo_order[b.geo1]))
    });
    for (i, p) in pairs.iter_mut().enumerate() {
        p.pair = i + 1;
    }
    pairs
}

fn binom_cdf_half(k: i64, n: u64) -> f64 {
    if k < 0 {
        return 0.0;
    }
    if k as u64 >= n {
        return 1.0;
    }
    // sum_{i<=k} C(n, i) / 2^n, in logs to stay finite for large n.
    let ln2n = n as f64 * std::f64::consts::LN_2;
    let mut log_c = 0.0f64; // ln C(n, 0)
    let mut total = 0.0;
    for i in 0..=k as u64 {
        if i > 0 {
            log_c += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        total += (log_c - ln2n).exp();
    }
    total.min(1.0)
}

/// `scipy.stats.binom.ppf(q, n, 0.5)`: the smallest k with CDF(k) >= q.
pub fn binom_ppf_half(q: f64, n: u64) -> f64 {
    for k in 0..=n as i64 {
        if binom_cdf_half(k, n) >= q * (1.0 - 1e-15) {
            return k as f64;
        }
    }
    n as f64
}

/// `geo_assignment.binomial_sign_test`: are positive and negative pairs
/// both within the two-sided `confidence` interval of Binomial(n, 1/2)?
pub fn binomial_sign_test(delta_responses: &[f64], confidence: f64) -> bool {
    let upper = binom_ppf_half(0.5 + 0.5 * confidence, delta_responses.len() as u64);
    let pos = delta_responses.iter().filter(|&&x| x > 0.0).count() as f64;
    let neg = delta_responses.iter().filter(|&&x| x < 0.0).count() as f64;
    pos <= upper && neg <= upper
}

/// `geo_assignment.representativeness_test`. An empty group that passes
/// the count check is an error, as numpy's `max` of an empty array is; a
/// group with zero total response compares as Python's `max(nan, x)` does.
pub fn representativeness_test(
    geo_values: &[f64],
    assignment: &[bool],
    min_response_per_group: f64,
    min_number_of_geos_per_group: usize,
    max_fraction_largest_geo: f64,
) -> Result<bool> {
    if geo_values.len() != assignment.len() {
        return Err(GeoError::Shape(
            "geo_values and assignment differ in length".into(),
        ));
    }
    // numpy's max propagates NaN where f64::max skips it; rather than mimic
    // that, refuse non-finite responses like the estimator does.
    if geo_values.iter().any(|v| !v.is_finite()) {
        return Err(GeoError::Invalid(
            "geo_values must be finite (no NaN or infinity)".into(),
        ));
    }
    let (mut nt, mut nf, mut rt, mut rf) = (0usize, 0usize, 0.0, 0.0);
    let (mut mt, mut mf) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (&v, &a) in geo_values.iter().zip(assignment) {
        if a {
            nt += 1;
            rt += v;
            mt = mt.max(v);
        } else {
            nf += 1;
            rf += v;
            mf = mf.max(v);
        }
    }
    if nt.min(nf) < min_number_of_geos_per_group {
        return Ok(false);
    }
    if rt.min(rf) < min_response_per_group {
        return Ok(false);
    }
    if nt == 0 || nf == 0 {
        return Err(GeoError::Invalid(
            "zero-size array to reduction operation maximum which has no identity".into(),
        ));
    }
    // Python's builtin max(a, b) returns a unless b > a. With finite values a
    // share is NaN only for a 0/0 group total.
    let (a, b) = (mt / rt, mf / rf);
    let largest = if b > a { b } else { a };
    // NaN > threshold is false in Python, so a NaN share passes.
    Ok(largest.is_nan() || largest <= max_fraction_largest_geo)
}

/// `geo_assignment.trimmed_match_aa_test`: does the interval cover 0?
pub fn trimmed_match_aa_test(
    delta_responses: &[f64],
    delta_spends: &[f64],
    confidence: f64,
) -> Result<bool> {
    let r = TrimmedMatch::new(delta_responses, delta_spends, RATE_TO_TRIM_HALF_DATA)?
        .report(confidence, -1.0)?;
    Ok(r.conf_interval_up > 0.0 && r.conf_interval_low < 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docstring_example_runs() {
        let tm = TrimmedMatch::new(&[1.0, 10.0, 3.0, 8.0], &[1.0, 5.0, 2.0, 5.0], 0.25).unwrap();
        let r = tm.report(0.8, -1.0).unwrap();
        assert!(r.estimate.is_finite());
        assert!(r.conf_interval_low <= r.estimate && r.estimate <= r.conf_interval_up);
    }

    #[test]
    fn untrimmed_is_ratio_of_sums() {
        let tm = TrimmedMatch::new(&[2.0, 4.0, 9.0], &[1.0, 2.0, 3.5], 0.25).unwrap();
        let v = tm.iroas(0.0).unwrap();
        assert!((v - 15.0 / 6.5).abs() < 1e-12);
    }

    #[test]
    fn binomial_quantile_matches_scipy() {
        // scipy.stats.binom.ppf(0.6, 20, 0.5) == 11, ppf(0.9, 7, 0.5) == 5.
        assert_eq!(binom_ppf_half(0.6, 20), 11.0);
        assert_eq!(binom_ppf_half(0.9, 7), 5.0);
    }

    #[test]
    fn representativeness_refuses_non_finite_values() {
        let a = [true, false, true, false];
        assert!(representativeness_test(&[1.0, f64::NAN, 2.0, 3.0], &a, 0.0, 1, 1.0).is_err());
        assert!(representativeness_test(&[1.0, 2.0, 2.0, 3.0], &a, 0.0, 1, 1.0).unwrap());
    }
}

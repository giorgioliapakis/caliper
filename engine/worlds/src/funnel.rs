//! World version 2: funnels, count observation, lags, cohorts and word of mouth.
//!
//! Everything here is linear in its inputs except the observation step, so a
//! funnel can be run once per component (baseline, each channel) and the
//! components add up exactly to the whole. Truth totals use that: the funnel
//! is the same in every geo, so the national sum of a channel's inflow run
//! through it once gives the channel's national total.
//!
//! **Stages** (`s = 0..S`): stage 0 receives `inflow(t)` (baseline plus media,
//! after any marketplace step) plus word of mouth. A conversion stage `s >= 1`
//! is `rate_s * lag_s(stage s-1)(t) + direct_s(t)`, where `lag_s` is a causal
//! filter with weights summing to one (none, geometric, or Erlang: `shape`
//! geometric filters in a row, a discretised negative binomial with mean
//! `mean_days`). A revenue stage is `value * stage s-1` (one-off), or with
//! retention `value / 30.4375 * sum_k S(k) stage_{s-1}(t - k)` where
//! `S(k) = w h1^k + (1 - w) h2^k`, `w = early_churn`, `h1 = exp(-1/30)` and
//! `h2 = (1 - monthly_churn)^(1/30.4375)`.
//!
//! **Word of mouth**: `stage_0(t) += strength * W(t)` with
//! `W(t+1) = q W(t) + (1 - q) stage_src(t)` and `q = 1 - 1 / mean_lag_days`,
//! so each source-stage unit brings `strength` first-stage units, arriving
//! after a geometric delay with mean `mean_lag_days`. The loop runs on
//! expected values, so it stays linear.
//!
//! **Warm start**: the baseline (and so the world as a whole) is run for
//! [`WARM_UP_DAYS`] days at its first four weeks' mean inflow before day 0, so
//! a world starts with customers already in every stage and paying cohorts
//! already active. Channels have no warm-up: pre-history customers count as
//! baseline.
//!
//! **Observation** (common random numbers): one uniform per (stage, geo, day)
//! from a fixed stream; a count stage reports the Poisson quantile of that
//! uniform at its mean (negative binomial: the mean times a mean-one gamma
//! draw from another fixed stream). An intervention moves the mean, and the
//! count moves monotonically with it; the noise draws never change.

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, Gamma};

use crate::WorldError;
use crate::config::{Funnel, LagFamily, Observation, StageKind, StageLag};
use crate::rng::{Purpose, stream, uniform};

/// Days the baseline runs before day 0 (see the module docs).
pub const WARM_UP_DAYS: usize = 1095;

/// Days per month used for monthly ARPU and churn.
pub const DAYS_PER_MONTH: f64 = 30.4375;

/// A causal lag filter: `shape` geometric filters `y = (1 - q) x + q y_prev`.
#[derive(Debug, Clone, PartialEq)]
pub struct LagFilter {
    q: f64,
    shape: usize,
}

impl LagFilter {
    pub fn from_config(lag: &StageLag) -> Result<Self, WorldError> {
        let bad = |m: String| Err(WorldError::Invalid(m));
        match lag.family {
            LagFamily::None => Ok(Self { q: 0.0, shape: 0 }),
            LagFamily::Geometric | LagFamily::Erlang => {
                let k = if lag.family == LagFamily::Geometric {
                    1
                } else {
                    lag.shape as usize
                };
                if !(1..=12).contains(&k) {
                    return bad(format!("erlang lag shape {k} must be in 1..=12"));
                }
                if !(lag.mean_days > 0.0 && lag.mean_days.is_finite() && lag.mean_days <= 3650.0) {
                    return bad(format!(
                        "lag mean_days {} must be in (0, 3650]",
                        lag.mean_days
                    ));
                }
                let per = lag.mean_days / k as f64;
                Ok(Self {
                    q: per / (1.0 + per),
                    shape: k,
                })
            }
        }
    }

    /// Weights of the filter for lags `0..n` (for tests and documentation).
    pub fn weights(&self, n: usize) -> Vec<f64> {
        let mut x = vec![0.0; n];
        if n > 0 {
            x[0] = 1.0;
        }
        let mut st = vec![0.0; self.shape];
        x.iter().map(|v| self.step(&mut st, *v)).collect()
    }

    #[inline]
    fn step(&self, state: &mut [f64], mut x: f64) -> f64 {
        for s in state.iter_mut() {
            *s = (1.0 - self.q) * x + self.q * *s;
            x = *s;
        }
        x
    }
}

/// Cohort survival `S(k)` for a revenue stage with retention.
#[derive(Debug, Clone, PartialEq)]
pub struct Survival {
    pub w: f64,
    pub h1: f64,
    pub h2: f64,
}

impl Survival {
    pub fn at(&self, k: f64) -> f64 {
        self.w * self.h1.powf(k) + (1.0 - self.w) * self.h2.powf(k)
    }

    /// `sum_{k=0}^{h-1} S(k)`: expected active days in the first `h` days.
    pub fn active_days(&self, h: usize) -> f64 {
        let geo = |r: f64| {
            if r >= 1.0 {
                h as f64
            } else {
                (1.0 - r.powi(h as i32)) / (1.0 - r)
            }
        };
        self.w * geo(self.h1) + (1.0 - self.w) * geo(self.h2)
    }
}

#[derive(Debug, Clone)]
pub struct StagePlan {
    pub name: String,
    pub kind: StageKind,
    pub rate: f64,
    pub lag: LagFilter,
    pub value: f64,
    pub survival: Option<Survival>,
    pub observation: Observation,
    pub dispersion: f64,
    pub report_lag_days: usize,
    pub is_currency: bool,
}

impl StagePlan {
    /// Revenue per unit of the previous stage over its first `h` days.
    pub fn value_per_unit(&self, h: usize) -> f64 {
        match &self.survival {
            None => self.value,
            Some(s) => self.value / DAYS_PER_MONTH * s.active_days(h),
        }
    }
}

/// A resolved funnel (or the implicit one-stage funnel of a world without one).
#[derive(Debug, Clone)]
pub struct FunnelPlan {
    pub stages: Vec<StagePlan>,
    /// (source stage, strength, q)
    pub organic: Option<(usize, f64, f64)>,
    pub long_run_days: usize,
}

impl FunnelPlan {
    pub fn single(name: &str, is_currency: bool) -> Self {
        Self {
            stages: vec![StagePlan {
                name: name.to_string(),
                kind: StageKind::Conversion,
                rate: 1.0,
                lag: LagFilter { q: 0.0, shape: 0 },
                value: 0.0,
                survival: None,
                observation: Observation::None,
                dispersion: 10.0,
                report_lag_days: 0,
                is_currency,
            }],
            organic: None,
            long_run_days: 0,
        }
    }

    pub fn from_config(f: &Funnel) -> Result<Self, WorldError> {
        let bad = |m: String| Err(WorldError::Invalid(m));
        if f.stages.is_empty() {
            return bad("funnel needs at least one stage".into());
        }
        let mut names = std::collections::BTreeSet::new();
        let mut stages = Vec::with_capacity(f.stages.len());
        for (i, s) in f.stages.iter().enumerate() {
            if s.name.is_empty() || !names.insert(s.name.as_str()) {
                return bad(format!(
                    "funnel stage name {:?} is empty or repeated",
                    s.name
                ));
            }
            let is_currency = s.unit == crate::config::StageUnit::Currency;
            if s.kind == StageKind::Revenue {
                if i == 0 || i + 1 != f.stages.len() {
                    return bad(format!(
                        "revenue stage {:?} must be the last stage, after at least one other",
                        s.name
                    ));
                }
                if !is_currency || s.observation != Observation::None {
                    return bad(format!(
                        "revenue stage {:?} is in currency and takes its noise from the stage before",
                        s.name
                    ));
                }
                if !(s.value > 0.0 && s.value.is_finite()) {
                    return bad(format!("revenue stage {:?} needs value > 0", s.name));
                }
                if s.lag.family != LagFamily::None {
                    return bad(format!(
                        "revenue stage {:?} has no lag (use retention)",
                        s.name
                    ));
                }
            } else if s.retention.is_some() || s.value != 0.0 {
                return bad(format!(
                    "stage {:?}: value and retention are for revenue stages",
                    s.name
                ));
            }
            if i == 0 && (s.rate != 1.0 || s.lag.family != LagFamily::None) {
                return bad(format!(
                    "first stage {:?} has no rate or lag (it is driven by baseline and media)",
                    s.name
                ));
            }
            if s.kind == StageKind::Conversion && !(s.rate >= 0.0 && s.rate.is_finite()) {
                return bad(format!("stage {:?}: rate must be >= 0", s.name));
            }
            if matches!(
                s.observation,
                Observation::Poisson | Observation::NegativeBinomial
            ) && is_currency
            {
                return bad(format!(
                    "stage {:?}: count noise needs unit 'count'",
                    s.name
                ));
            }
            if !(s.dispersion > 0.0 && s.dispersion.is_finite()) {
                return bad(format!("stage {:?}: dispersion must be > 0", s.name));
            }
            let survival = match &s.retention {
                None => None,
                Some(r) => {
                    if !((0.0..1.0).contains(&r.early_churn)
                        && (0.0..1.0).contains(&r.monthly_churn))
                    {
                        return bad(format!(
                            "stage {:?}: early_churn and monthly_churn must be in [0, 1)",
                            s.name
                        ));
                    }
                    Some(Survival {
                        w: r.early_churn,
                        h1: (-1.0f64 / 30.0).exp(),
                        h2: (1.0 - r.monthly_churn).powf(1.0 / DAYS_PER_MONTH),
                    })
                }
            };
            stages.push(StagePlan {
                name: s.name.clone(),
                kind: s.kind,
                rate: s.rate,
                lag: LagFilter::from_config(&s.lag)?,
                value: s.value,
                survival,
                observation: s.observation,
                dispersion: s.dispersion,
                report_lag_days: s.report_lag_days,
                is_currency,
            });
        }
        let organic = match &f.organic {
            None => None,
            Some(o) => {
                let Some(src) = stages.iter().position(|s| s.name == o.source_stage) else {
                    return bad(format!(
                        "organic source_stage {:?} is not a stage",
                        o.source_stage
                    ));
                };
                if stages[src].kind == StageKind::Revenue {
                    return bad("organic source_stage can't be a revenue stage".into());
                }
                if !(o.strength >= 0.0 && o.strength.is_finite())
                    || o.mean_lag_days.is_nan()
                    || o.mean_lag_days < 1.0
                {
                    return bad("organic strength must be >= 0 and mean_lag_days >= 1".into());
                }
                // Loop gain: first-stage units each first-stage unit eventually brings back.
                let gain: f64 =
                    o.strength * stages[1..=src].iter().map(|s| s.rate).product::<f64>();
                if gain >= 0.95 {
                    return bad(format!(
                        "word of mouth loop gain {gain:.3} must be < 0.95 (it would explode)"
                    ));
                }
                Some((src, o.strength, 1.0 - 1.0 / o.mean_lag_days))
            }
        };
        Ok(Self {
            stages,
            organic,
            long_run_days: f.long_run_days,
        })
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.stages.iter().position(|s| s.name == name)
    }

    /// Run expected values for `n_out` days. `inflow` and each `direct[s]`
    /// (empty for none) are zero beyond their length. Returns `[stage][t]`.
    pub fn run(&self, inflow: &[f64], direct: &[Vec<f64>], n_out: usize) -> Vec<Vec<f64>> {
        self.run_warm(inflow, direct, n_out, 0, 0.0)
    }

    /// As [`FunnelPlan::run`], after `warm` days of constant first-stage
    /// inflow `level` (not returned): a business that already has customers
    /// in every stage, not one that starts from nothing on day 0.
    pub fn run_warm(
        &self,
        inflow: &[f64],
        direct: &[Vec<f64>],
        n_out: usize,
        warm: usize,
        level: f64,
    ) -> Vec<Vec<f64>> {
        self.run_warm_with_cohorts(inflow, direct, n_out, warm, level)
            .0
    }

    /// As [`FunnelPlan::run_warm`], also returning each revenue stage's cohort
    /// state on day 0 (the customers the warm-up left paying), for
    /// [`FunnelPlan::revenue_of`].
    pub fn run_warm_with_cohorts(
        &self,
        inflow: &[f64],
        direct: &[Vec<f64>],
        n_out: usize,
        warm: usize,
        level: f64,
    ) -> (Vec<Vec<f64>>, Vec<[f64; 2]>) {
        let ns = self.stages.len();
        let mut mu = vec![vec![0.0; n_out]; ns];
        let mut lag_state: Vec<Vec<f64>> =
            self.stages.iter().map(|s| vec![0.0; s.lag.shape]).collect();
        let mut cohorts = vec![[0.0f64; 2]; ns];
        let mut wom = 0.0;
        let at = |v: &[f64], t: usize| v.get(t).copied().unwrap_or(0.0);
        let mut warm_mu = vec![0.0; ns];
        let mut day0 = cohorts.clone();
        for tt in 0..warm + n_out {
            if tt == warm {
                day0 = cohorts.clone();
            }
            let warming = tt < warm;
            let t = tt.saturating_sub(warm);
            let mut x = if warming { level } else { at(inflow, t) };
            if let Some((_, strength, _)) = self.organic {
                x += strength * wom;
            }
            let row = &mut warm_mu;
            row[0] = x;
            for s in 1..ns {
                let st = &self.stages[s];
                let prev = row[s - 1];
                let v = match st.kind {
                    StageKind::Conversion => {
                        let lagged = st.lag.step(&mut lag_state[s], prev);
                        let d = if warming {
                            0.0
                        } else {
                            direct.get(s).map_or(0.0, |d| at(d, t))
                        };
                        st.rate * lagged + d
                    }
                    StageKind::Revenue => match &st.survival {
                        None => st.value * prev,
                        Some(sv) => {
                            let c = &mut cohorts[s];
                            c[0] = prev + sv.h1 * c[0];
                            c[1] = prev + sv.h2 * c[1];
                            st.value / DAYS_PER_MONTH * (sv.w * c[0] + (1.0 - sv.w) * c[1])
                        }
                    },
                };
                row[s] = v;
            }
            if let Some((src, _, q)) = self.organic {
                wom = q * wom + (1.0 - q) * row[src];
            }
            if !warming {
                for s in 0..ns {
                    mu[s][t] = row[s];
                }
            }
        }
        (mu, day0)
    }

    /// Apply the revenue stage to realised counts of the stage before it,
    /// starting from cohort state `init` (zero, or the warm-up's day-0 state).
    pub fn revenue_of(&self, s: usize, prev: &[f64], init: [f64; 2]) -> Vec<f64> {
        let st = &self.stages[s];
        match &st.survival {
            None => prev.iter().map(|v| st.value * v).collect(),
            Some(sv) => {
                let [mut a, mut b] = init;
                prev.iter()
                    .map(|v| {
                        a = v + sv.h1 * a;
                        b = v + sv.h2 * b;
                        st.value / DAYS_PER_MONTH * (sv.w * a + (1.0 - sv.w) * b)
                    })
                    .collect()
            }
        }
    }
}

/// Count observation noise for one (stage, geo): fixed uniforms and, for the
/// negative binomial, fixed mean-one gamma multipliers.
pub struct CountNoise {
    pub u: Vec<f64>,
    pub mult: Vec<f64>,
}

impl CountNoise {
    pub fn new(seed: u64, stage: &StagePlan, geo: &str, n: usize) -> Self {
        let key = format!("stage:{}", stage.name);
        let mut rng = stream(seed, Purpose::CountNoise, geo, &key);
        let u = (0..n).map(|_| uniform(&mut rng)).collect();
        let mult = if stage.observation == Observation::NegativeBinomial {
            let r = stage.dispersion;
            let gamma = Gamma::new(r, 1.0 / r).expect("dispersion checked > 0");
            let mut g: ChaCha12Rng = stream(seed, Purpose::CountDispersion, geo, &key);
            (0..n).map(|_| gamma.sample(&mut g)).collect()
        } else {
            Vec::new()
        };
        Self { u, mult }
    }

    /// The count at day `t` for mean `mu`.
    #[inline]
    pub fn count(&self, t: usize, mu: f64) -> f64 {
        let lam = mu * self.mult.get(t).copied().unwrap_or(1.0);
        poisson_quantile(self.u[t], lam)
    }
}

/// Smallest `k` with `P(Poisson(lam) <= k) >= u`: exact inversion of the
/// Poisson CDF for every `lam` (D184). Small means walk the pmf from 0; larger
/// ones start from a Cornish-Fisher guess and step to the exact answer with the
/// CDF as a regularised incomplete gamma, so a few CDF evaluations per count.
/// Being exact, it is monotone in `u` and in `lam` (no switch between methods).
pub fn poisson_quantile(u: f64, lam: f64) -> f64 {
    if lam.is_nan() || lam <= 0.0 {
        return 0.0;
    }
    if !lam.is_finite() {
        return f64::INFINITY;
    }
    if lam < 30.0 {
        let mut k = 0u32;
        let mut p = (-lam).exp();
        let mut f = p;
        while u > f && k < 10_000 {
            k += 1;
            p *= lam / f64::from(k);
            f += p;
            if p < 1e-300 && f < u {
                // u is within rounding of 1: the far tail.
                break;
            }
        }
        return f64::from(k);
    }
    let z = norm_ppf(u.clamp(1e-300, 1.0 - 1e-16));
    let s = lam.sqrt();
    let x = lam + s * z + (z * z - 1.0) / 6.0 + (11.0 * z - 5.0 * z * z * z) / (72.0 * s);
    let mut k = (x - 0.5).ceil().max(0.0);
    // Exact correction from one CDF evaluation, stepping with the pmf:
    // the answer has F(k) >= u and (k == 0 or F(k - 1) < u).
    let ln_lam = lam.ln();
    let pmf = |k: f64| (k * ln_lam - lam - ln_gamma(k + 1.0)).exp();
    let mut f = poisson_cdf(k, lam);
    while f < u {
        k += 1.0;
        let p = pmf(k);
        f += p;
        if p == 0.0 {
            break; // u within rounding of 1
        }
    }
    while k > 0.0 {
        let below = f - pmf(k);
        if below < u {
            break;
        }
        f = below;
        k -= 1.0;
    }
    k
}

/// `P(Poisson(lam) <= k)` = the upper regularised gamma `Q(k + 1, lam)`.
pub fn poisson_cdf(k: f64, lam: f64) -> f64 {
    if k < 0.0 {
        return 0.0;
    }
    gamma_q(k + 1.0, lam)
}

/// Upper regularised incomplete gamma `Q(a, x)` (series below `a + 1`, Lentz
/// continued fraction above; relative accuracy ~1e-14).
fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let log_pre = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        let (mut ap, mut sum) = (a, 1.0 / a);
        let mut del = sum;
        for _ in 0..100_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        1.0 - sum * log_pre.exp()
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 {
                break;
            }
        }
        log_pre.exp() * h
    }
}

/// `ln Gamma(x)` for `x > 0` (Lanczos, g = 7, 9 terms; ~1e-15 relative).
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Inverse standard normal CDF (Acklam's rational approximation, relative
/// error below 1.2e-9).
pub fn norm_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let lo = 0.02425;
    if p < lo {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - lo {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_quantile(u: f64, lam: f64) -> f64 {
        // Sum in log space from the mode outward is overkill; lam <= 2000 is fine
        // with a running pmf started at k = 0 in log space.
        let mut k = 0u32;
        let mut logp = -lam;
        let mut f = logp.exp();
        while f < u {
            k += 1;
            logp += lam.ln() - f64::from(k).ln();
            f += logp.exp();
        }
        f64::from(k)
    }

    #[test]
    fn poisson_quantile_is_exact_for_every_mean() {
        for &lam in &[
            0.01, 0.3, 1.0, 4.5, 12.0, 29.9, 30.0, 30.5, 55.0, 200.0, 1500.0,
        ] {
            for i in 1..1000 {
                let u = i as f64 / 1000.0;
                assert_eq!(
                    poisson_quantile(u, lam),
                    exact_quantile(u, lam),
                    "u {u} lam {lam}"
                );
            }
        }
    }

    #[test]
    fn poisson_quantile_is_monotone() {
        let mut prev = 0.0;
        for i in 1..2000 {
            let lam = i as f64 * 0.37;
            let k = poisson_quantile(0.73, lam);
            assert!(k >= prev, "lam {lam}");
            prev = k;
        }
    }

    /// Review #1: a mean moving from 30 to just under 30 must never raise the
    /// count (the old approximation switched methods there).
    #[test]
    fn poisson_quantile_is_monotone_across_the_old_switch() {
        for i in 1..20_000 {
            let u = i as f64 / 20_000.0;
            let mut prev = poisson_quantile(u, 29.0);
            for j in 1..=400 {
                let lam = 29.0 + j as f64 * 0.005; // 29.005 .. 31.0
                let k = poisson_quantile(u, lam);
                assert!(k >= prev, "u {u}: lam {lam} gives {k} < {prev}");
                prev = k;
            }
            assert!(
                poisson_quantile(u, 29.999_999) <= poisson_quantile(u, 30.0),
                "u {u}"
            );
        }
    }

    #[test]
    fn poisson_cdf_matches_the_pmf_sum() {
        for lam in [0.5f64, 7.0, 30.0, 120.0, 900.0] {
            let mut logp = -lam;
            let mut f = logp.exp();
            for k in 0..(lam * 2.0) as u32 {
                if k > 0 {
                    logp += lam.ln() - f64::from(k).ln();
                    f += logp.exp();
                }
                let c = poisson_cdf(f64::from(k), lam);
                assert!((c - f).abs() < 1e-11, "k {k} lam {lam}: {c} vs {f}");
            }
        }
    }

    #[test]
    fn lag_weights_sum_to_one_with_the_right_mean() {
        for (family, mean, shape) in [
            (LagFamily::Geometric, 5.0, 1),
            (LagFamily::Erlang, 20.0, 3),
            (LagFamily::Erlang, 60.0, 2),
        ] {
            let f = LagFilter::from_config(&StageLag {
                family,
                mean_days: mean,
                shape,
            })
            .unwrap();
            let w = f.weights(5000);
            let total: f64 = w.iter().sum();
            let m: f64 = w.iter().enumerate().map(|(j, v)| j as f64 * v).sum();
            assert!((total - 1.0).abs() < 1e-9, "{total}");
            assert!((m - mean).abs() < 1e-6, "{m} vs {mean}");
        }
    }

    #[test]
    fn survival_active_days_matches_the_sum() {
        let s = Survival {
            w: 0.3,
            h1: (-1.0f64 / 30.0).exp(),
            h2: 0.97f64.powf(1.0 / DAYS_PER_MONTH),
        };
        let direct: f64 = (0..400).map(|k| s.at(k as f64)).sum();
        assert!((s.active_days(400) - direct).abs() < 1e-9);
    }
}

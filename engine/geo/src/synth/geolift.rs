// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! GeoLift's readout (`GeoLift()`, GeoLift 2.7.5 `R/post_test_analysis.R`).
//!
//! The panel is every unit's outcome up to the end of the test; the units in
//! `treated` were treated from period `t0` (0-based, GeoLift's
//! `treatment_start_time - 1`). The model is augsynth's single augmented synthetic
//! control ([`super::ascm`]); the p-value is the conformal test of no effect; the
//! interval, when asked for, is GeoLift's `ConfIntervals` (conformal, with a
//! jackknife+ fallback, or jackknife+ on request). Covariates, GeoLift's `"GSYN"`
//! and `"best"` models are not ported (DECISIONS D431).

use serde::{Deserialize, Serialize};

use super::ascm::{Ascm, AscmConfig};
use super::inference::{
    Draws, Permutation, Statistic, average_interval, conformal_inf, jackknife_plus,
};
use super::linalg::r_round;
use crate::error::{GeoError, Result};

/// GeoLift's `stat_test`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatTest {
    /// Two-sided (GeoLift's default).
    Total,
    /// One-sided, for a positive lift.
    Positive,
    /// One-sided, for a negative lift.
    Negative,
}

impl StatTest {
    pub fn statistic(self) -> Statistic {
        match self {
            StatTest::Total => Statistic::Total,
            StatTest::Positive => Statistic::Positive,
            StatTest::Negative => Statistic::Negative,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalMethod {
    Conformal,
    #[serde(rename = "jackknife+")]
    JackknifePlus,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeoLiftConfig {
    pub ascm: AscmConfig,
    pub alpha: f64,
    pub stat_test: StatTest,
    pub permutation: Permutation,
    /// GeoLift's `ConfidenceIntervals`.
    pub confidence_intervals: bool,
    pub interval_method: IntervalMethod,
    /// GeoLift's `grid_size` (250).
    pub grid_size: usize,
    /// Also compute augsynth's pointwise intervals (what `summary()` prints per period;
    /// GeoLift computes them on every call). Off by default in Caliper.
    pub pointwise: bool,
    /// augsynth's pointwise grid (50).
    pub pointwise_grid_size: usize,
    pub seed: u64,
}

impl Default for GeoLiftConfig {
    fn default() -> Self {
        Self {
            ascm: AscmConfig::default(),
            alpha: 0.1,
            stat_test: StatTest::Total,
            permutation: Permutation::Iid { ns: 1000 },
            confidence_intervals: false,
            interval_method: IntervalMethod::Conformal,
            grid_size: 250,
            pointwise: false,
            pointwise_grid_size: 50,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeoLiftReadout {
    /// The average ATT per treated unit and post period (GeoLift's `ATT`).
    #[serde(with = "crate::synth::nf::f")]
    pub att_average: f64,
    /// GeoLift's `Perc.Lift` (percent, rounded to 0.1 as GeoLift prints it).
    #[serde(with = "crate::synth::nf::f")]
    pub percent_lift: f64,
    /// The unrounded lift: treated mean total over counterfactual total, minus 1.
    #[serde(with = "crate::synth::nf::f")]
    pub lift: f64,
    /// Observed minus counterfactual, summed over treated units and post periods.
    #[serde(with = "crate::synth::nf::f")]
    pub incremental: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub p_value: f64,
    /// Interval of the average ATT (NaN when not asked for).
    #[serde(with = "crate::synth::nf::f")]
    pub ci_lower: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub ci_upper: f64,
    pub ci_method: Option<String>,
    /// The interval as a total over treated units and post periods.
    #[serde(with = "crate::synth::nf::f")]
    pub lower_bound: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub upper_bound: f64,
    /// The ATT in every period, and the treated mean's counterfactual.
    #[serde(with = "crate::synth::nf::vec")]
    pub att: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub y_hat: Vec<f64>,
    /// Pointwise intervals for the post periods (when asked for).
    #[serde(with = "crate::synth::nf::vec")]
    pub pointwise_lower: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub pointwise_upper: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub pointwise_p_values: Vec<f64>,
    pub fit: Ascm,
}

/// GeoLift's readout on `comb` (`n x tt`, row-major units by periods).
pub fn geolift(
    comb: &[f64],
    n: usize,
    tt: usize,
    treated: &[bool],
    t0: usize,
    cfg: &GeoLiftConfig,
) -> Result<GeoLiftReadout> {
    if comb.len() != n * tt || treated.len() != n {
        return Err(GeoError::Shape(
            "the panel and the treatment flags differ".into(),
        ));
    }
    if t0 == 0 || t0 >= tt {
        return Err(GeoError::Invalid(
            "the test needs pre-treatment and treatment periods".into(),
        ));
    }
    if !(0.0 < cfg.alpha && cfg.alpha < 1.0) {
        return Err(GeoError::Invalid("alpha should be between 0 and 1".into()));
    }
    let tpost = tt - t0;
    let mut pre = vec![0.0; n * t0];
    for i in 0..n {
        pre[i * t0..(i + 1) * t0].copy_from_slice(&comb[i * tt..i * tt + t0]);
    }
    let fit = Ascm::fit(&pre, n, t0, treated, &cfg.ascm)?;
    let stat = cfg.stat_test.statistic();
    let draws = Draws {
        seed: cfg.seed,
        tags: vec![],
    };
    let conf = conformal_inf(
        &fit,
        comb,
        tt,
        cfg.alpha,
        cfg.permutation,
        stat,
        cfg.pointwise_grid_size,
        cfg.pointwise,
        &draws,
    )?;
    let att = conf.att.clone();
    let y_hat = fit.counterfactual(comb, tt);
    let att_average = att[t0..].iter().sum::<f64>() / tpost as f64;
    let n1 = treated.iter().filter(|&&b| b).count();
    let tm = fit.treated_mean(comb, tt);
    let pred: f64 = y_hat[t0..].iter().sum();
    let lift = (tm[t0..].iter().sum::<f64>() - pred) / pred.abs();
    let observed: f64 = (0..n)
        .filter(|&i| treated[i])
        .map(|i| comb[i * tt + t0..(i + 1) * tt].iter().sum::<f64>())
        .sum();
    let incremental = observed - pred * n1 as f64;
    let (mut lo, mut hi, mut method) = (f64::NAN, f64::NAN, None);
    if cfg.confidence_intervals {
        // jackknife+ is GeoLift's for two-sided tests only
        let m = if cfg.stat_test != StatTest::Total {
            IntervalMethod::Conformal
        } else {
            cfg.interval_method
        };
        match m {
            IntervalMethod::JackknifePlus => {
                let j = jackknife_plus(&fit, comb, tt, cfg.alpha)?;
                lo = j.average_lower;
                hi = j.average_upper;
                method = Some("jackknife+".to_string());
            }
            IntervalMethod::Conformal => {
                let ci = average_interval(
                    &fit,
                    comb,
                    tt,
                    cfg.alpha,
                    cfg.permutation,
                    stat,
                    cfg.grid_size,
                    &draws,
                )?;
                lo = ci.lower;
                hi = ci.upper;
                method = Some(ci.method);
            }
        }
    }
    let k = (tpost * n1) as f64;
    Ok(GeoLiftReadout {
        att_average,
        percent_lift: 100.0 * r_round(lift, 3),
        lift,
        incremental,
        p_value: conf.p_value,
        ci_lower: lo,
        ci_upper: hi,
        ci_method: method,
        lower_bound: lo * k,
        upper_bound: hi * k,
        att,
        y_hat,
        pointwise_lower: conf.lower,
        pointwise_upper: conf.upper,
        pointwise_p_values: conf.p_values,
        fit,
    })
}

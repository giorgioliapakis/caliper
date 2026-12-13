//! Lift calibration (MAPE.LIFT), Robyn 3.12.1 `lift_calibration`
//! (`R/calibration.R`).
//!
//! For each lift study (an experiment that measured a channel's incremental
//! KPI over some dates), the model's own estimate of that channel's effect
//! over the same dates is compared with the measured lift:
//! `mape_lift = |model - lift| / |lift|`, with the model's effect scaled from
//! the rows it covers to the study's length in days. With the
//! "immediate" scope, the carryover from spend before the study is removed
//! first (adstock restarted at the study's first row), since a lift test only
//! sees the response to spend during the test.

use crate::error::{Result, input};
use crate::model::{Hyper, Prepared, ScreenData};
use crate::rmath;
use crate::transform::{self, AdstockKind};
use serde::{Deserialize, Serialize};

/// Which part of the effect a study measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// Response to spend during the study only (Robyn's default).
    #[default]
    Immediate,
    /// Immediate plus carryover.
    Total,
}

/// One lift study (a row of Robyn's `calibration_input`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiftStudy {
    /// Positions in the media list (paid then organic) of the channels the
    /// study treated together (Robyn's "a+b").
    pub channels: Vec<usize>,
    /// First and last day of the study (days since 1970-01-01, inclusive).
    pub start_day: i64,
    pub end_day: i64,
    /// Measured incremental KPI.
    pub lift_abs: f64,
    #[serde(default)]
    pub scope: Scope,
}

impl LiftStudy {
    pub(crate) fn validate(&self, d: &ScreenData, media: &[usize]) -> Result<()> {
        if self.channels.is_empty() || self.channels.iter().any(|&c| c >= media.len()) {
            return Err(input("a lift study names no channel or an unknown one"));
        }
        if !(self.lift_abs.is_finite()) || self.lift_abs == 0.0 {
            return Err(input("lift_abs must be finite and non-zero"));
        }
        if self.start_day > self.end_day {
            return Err(input("a lift study ends before it starts"));
        }
        let (s, e) = d.window;
        let first = d.days[s];
        let last = d.days[e] + d.day_interval - 1;
        if self.start_day < first || self.end_day > last {
            return Err(input(format!(
                "lift study {}..{} is outside the modelling window",
                self.start_day, self.end_day
            )));
        }
        let rows: Vec<usize> = (0..d.n())
            .filter(|&i| d.days[i] >= self.start_day && d.days[i] <= self.end_day)
            .collect();
        let Some(&first) = rows.first() else {
            return Err(input("a lift study covers no row of the data"));
        };
        // The rows the model's effect is taken over: the study's rows, plus
        // the row before when the study starts between rows (Robyn's
        // `lift_calibration`). Its effect is scaled by the days between the
        // first and last of them, so it needs at least two.
        let starts_on_row = d.days.contains(&self.start_day);
        if !starts_on_row && first == 0 {
            return Err(input("a lift study starts before the first row"));
        }
        let timestamps = rows.len() + usize::from(!starts_on_row);
        if timestamps < 2 {
            return Err(input(format!(
                "lift study {}..{} spans one row of the data: at least two are needed",
                self.start_day, self.end_day
            )));
        }
        Ok(())
    }
}

/// One study's comparison (Robyn's `liftCollect` row).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiftResult {
    #[serde(with = "crate::nf::f")]
    pub lift_abs: f64,
    /// First and last date of the rows used.
    pub decomp_start_day: i64,
    pub decomp_end_day: i64,
    /// Model effect (calibrated scope), scaled to the study's length.
    #[serde(with = "crate::nf::f")]
    pub decomp_abs_scaled: f64,
    /// Model total effect, scaled.
    #[serde(with = "crate::nf::f")]
    pub decomp_abs_total_scaled: f64,
    #[serde(with = "crate::nf::f")]
    pub calibrated_pct: f64,
    #[serde(with = "crate::nf::f")]
    pub mape_lift: f64,
}

/// Compute every study for one fit. `dec` is the window decomposition
/// (row-major, `terms` = intercept + variables).
pub(crate) fn lift(
    prep: &Prepared,
    h: &Hyper,
    coefs: &[f64],
    dec: &[f64],
    terms: usize,
) -> Result<Vec<LiftResult>> {
    let d = &prep.data;
    let (s, e) = d.window;
    let mut out = Vec::with_capacity(prep.studies.len());
    for st in &prep.studies {
        let study_pos: Vec<usize> = (0..d.n())
            .filter(|&i| d.days[i] >= st.start_day && d.days[i] <= st.end_day)
            .collect();
        let calib_pos: Vec<usize> = if d.days.contains(&st.start_day) {
            study_pos.clone()
        } else {
            let first = study_pos[0];
            if first == 0 {
                return Err(input("a lift study starts before the first row"));
            }
            std::iter::once(first - 1)
                .chain(study_pos.iter().copied())
                .collect()
        };
        let dates: Vec<i64> = calib_pos.iter().map(|&i| d.days[i]).collect();
        let pos_rw: Vec<usize> = (s..=e)
            .filter(|&i| dates.contains(&d.days[i]))
            .map(|i| i - s)
            .collect();
        let mut pred = 0.0;
        let mut pred_total = 0.0;
        let mut parts = Vec::new();
        let mut parts_total = Vec::new();
        for &k in &st.channels {
            let j = prep.media[k];
            let total: Vec<f64> = pos_rw.iter().map(|&r| dec[r * terms + j + 1]).collect();
            let decomp: Vec<f64> = match st.scope {
                Scope::Total => total.clone(),
                Scope::Immediate => {
                    let m = &d.vars[j].values;
                    let hk = &h.media[k];
                    let adstock = |x: &[f64]| match prep.config.adstock {
                        AdstockKind::Geometric => transform::geometric(x, hk.theta),
                        kind => transform::weibull(x, hk.shape, hk.scale, kind),
                    };
                    let full = adstock(m);
                    let sub: Vec<f64> = calib_pos.iter().map(|&i| m[i]).collect();
                    let cal = adstock(&sub);
                    let caov: Vec<f64> = calib_pos
                        .iter()
                        .enumerate()
                        .map(|(q, &i)| full.decayed[i] - cal.decayed[q])
                        .collect();
                    let (sat, _) = transform::hill(
                        &full.decayed[s..=e],
                        hk.alpha,
                        hk.gamma,
                        Some(&caov),
                        prep.config.inflexion,
                    );
                    if sat.len() != total.len() {
                        return Err(input("a lift study's rows fall partly outside the window"));
                    }
                    total
                        .iter()
                        .zip(&sat)
                        .map(|(t, c)| t - c * coefs[j])
                        .collect()
                }
            };
            parts.extend(decomp);
            parts_total.extend(total);
        }
        pred += rmath::sum(parts.iter().copied());
        pred_total += rmath::sum(parts_total.iter().copied());
        let d0 = *dates.iter().min().unwrap_or(&0);
        let d1 = *dates.iter().max().unwrap_or(&0);
        let lift_days = (st.end_day - st.start_day) as f64;
        let decomp_days = (d1 - d0) as f64;
        let scaled = pred / decomp_days * lift_days;
        let scaled_total = pred_total / decomp_days * lift_days;
        out.push(LiftResult {
            lift_abs: st.lift_abs,
            decomp_start_day: d0,
            decomp_end_day: d1,
            decomp_abs_scaled: scaled,
            decomp_abs_total_scaled: scaled_total,
            calibrated_pct: scaled / scaled_total,
            mape_lift: ((scaled - st.lift_abs) / st.lift_abs).abs(),
        });
    }
    Ok(out)
}

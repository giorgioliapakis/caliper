// Copyright 2026 The Meridian GeoX Authors (meridian-geox 1.0.1, Apache-2.0).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Time-based regression (TBR) as meridian-geox 1.0.1 implements it
//! (`meridian_geox/methodology/tbr.py` and `methodology/util.py`).
//!
//! TBR regresses the treatment group's mean daily response on the control
//! group's mean in the pre-period (`y = a + b x`, slope clamped at 0), then
//! predicts what the treatment group would have done in the test period
//! without the change. The gap between observed and predicted is the effect.
//!
//! The interval comes from placebo tests: the same regression is fitted to
//! many fake treatment groups drawn from the control geos, where the true
//! effect is zero. How far their "effects" stray, measured in units of each
//! placebo's out-of-sample error, sets the interval and the p-value
//! (a studentised placebo, or permutation, test).
//!
//! The MDE (minimum detectable effect) of a design uses a simpler
//! design-aware placebo: the spread of the pre-test "effects" across all
//! candidate designs of the batch, times `z_alpha + z_power`. So the MDE of
//! a design depends on the batch it was scored with, exactly as in the
//! reference.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{GeoError, Result};
use crate::panel::{Masks, Panel, group_means, mean_where};
use crate::special::norm_cdf;
use crate::stats::{mean, quantile_in_place, std, var};

/// What the treatment cell changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentType {
    /// Ads run only in treatment geos (the control geos are held back).
    Holdback,
    /// Ads switched off in treatment geos. Effects are reported with the sign
    /// flipped, so a positive lift means the ads were working.
    GoDark,
    /// Extra spend in treatment geos.
    HeavyUp,
}

impl ExperimentType {
    pub fn is_go_dark_or_heavy_up(self) -> bool {
        matches!(self, ExperimentType::GoDark | ExperimentType::HeavyUp)
    }

    /// `-1` for go-dark (incremental metrics are negated), else `1`.
    pub fn sign(self) -> f64 {
        if self == ExperimentType::GoDark {
            -1.0
        } else {
            1.0
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TestType {
    OneSided,
    TwoSided,
}

/// `y ~ alpha + beta * x` by least squares, with the slope clamped at zero
/// and set to zero when `x` is (nearly) constant. Returns `(intercept, slope)`.
pub fn fit_linear_regression(x: &[f64], y: &[f64]) -> (f64, f64) {
    let xm = mean(x);
    let ym = mean(y);
    let mut ss_xx = 0.0;
    let mut ss_xy = 0.0;
    for (&a, &b) in x.iter().zip(y) {
        ss_xx += (a - xm) * (a - xm);
        ss_xy += (a - xm) * (b - ym);
    }
    let slope = if ss_xx > 1e-10 { ss_xy / ss_xx } else { 0.0 };
    // jnp.maximum propagates NaN.
    let slope = if slope.is_nan() {
        slope
    } else {
        slope.max(0.0)
    };
    (ym - slope * xm, slope)
}

/// `log(y_num / y_den)` with both sides floored at `max(1e-3 * scale, 1e-9)`;
/// `scale` defaults to `max(|y_num|, |y_den|)`.
pub fn regularized_log_ratio(y_num: f64, y_den: f64, scale: Option<f64>) -> f64 {
    let scale = scale.unwrap_or_else(|| y_num.abs().max(y_den.abs()));
    let threshold = (1e-3 * scale).max(1e-9);
    (y_num.max(threshold) / y_den.max(threshold)).ln()
}

/// Out-of-sample R² per design and cell: fit on `pre`, score on `val`.
/// NaN for every cell of a design with no control geo or an empty cell.
/// Returns `n_designs x cells.len()` values, row-major.
pub fn r2_scores(pre: &Panel, val: &Panel, masks: &Masks, cells: &[u32]) -> Result<Vec<f64>> {
    check_geos(pre, masks)?;
    check_geos(val, masks)?;
    let k = cells.len();
    let rows: Vec<Vec<f64>> = (0..masks.len())
        .into_par_iter()
        .map(|i| r2_one(pre, val, masks.row(i), cells))
        .collect();
    let mut out = Vec::with_capacity(masks.len() * k);
    for r in rows {
        out.extend(r);
    }
    Ok(out)
}

pub(crate) fn r2_one(pre: &Panel, val: &Panel, mask: &[u32], cells: &[u32]) -> Vec<f64> {
    let gp = group_means(pre, mask, cells);
    let gv = group_means(val, mask, cells);
    let valid = gp.n_control > 0 && gp.n_treated.iter().all(|&n| n > 0);
    (0..cells.len())
        .map(|j| {
            if !valid {
                return f64::NAN;
            }
            let (a, b) = fit_linear_regression(&gp.control, gp.cell(j));
            let y = gv.cell(j);
            let mse = y
                .iter()
                .zip(&gv.control)
                .map(|(&yv, &xv)| {
                    let r = yv - (a + b * xv);
                    r * r
                })
                .sum::<f64>()
                / y.len() as f64;
            let vy = var(y);
            if vy > 1e-10 { 1.0 - mse / vy } else { 0.0 }
        })
        .collect()
}

/// MDE results for a batch of designs (`tbr.MdeResults`). Arrays are
/// row-major `n_designs x n_cells` (and `x n_time` for the series).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MdeResults {
    pub n_designs: usize,
    pub n_cells: usize,
    pub n_time: usize,
    /// Absolute MDE in mean-geo units (equal for every design of a cell).
    pub mde_abs: Vec<f64>,
    /// MDE relative to the design's mean test-period response.
    pub mde_pct: Vec<f64>,
    /// A/A p-value: is the pre-test "effect" of this design unusual?
    pub p_value: Vec<f64>,
    /// Total treatment response over pre + test (`n_treated * mean`).
    pub observed: Vec<f64>,
    /// Its counterfactual prediction.
    pub counterfactual: Vec<f64>,
}

/// `tbr.get_mde`: design-aware placebo MDE over a batch of designs.
/// `pre` trains the regression, `val` is the period the effect is read on.
pub fn mde(
    pre: &Panel,
    val: &Panel,
    masks: &Masks,
    z_score_sum: f64,
    cells: &[u32],
    test_type: TestType,
) -> Result<MdeResults> {
    check_geos(pre, masks)?;
    check_geos(val, masks)?;
    let n = masks.len();
    let k = cells.len();
    let tp = pre.n_time();
    let tv = val.n_time();
    let tt = tp + tv;
    struct One {
        effect: Vec<f64>,
        baseline: Vec<f64>,
        observed: Vec<f64>,
        counterfactual: Vec<f64>,
    }
    let per: Vec<One> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mask = masks.row(i);
            let gp = group_means(pre, mask, cells);
            let gv = group_means(val, mask, cells);
            let mut o = One {
                effect: Vec::with_capacity(k),
                baseline: Vec::with_capacity(k),
                observed: Vec::with_capacity(k * tt),
                counterfactual: Vec::with_capacity(k * tt),
            };
            for j in 0..k {
                let (a, b) = fit_linear_regression(&gp.control, gp.cell(j));
                let yv = gv.cell(j);
                let pred: Vec<f64> = gv.control.iter().map(|&x| a + b * x).collect();
                let diff: Vec<f64> = yv.iter().zip(&pred).map(|(y, p)| y - p).collect();
                o.effect.push(mean(&diff));
                o.baseline.push(mean(yv));
                let nt = gp.n_treated[j] as f64;
                o.observed.extend(gp.cell(j).iter().map(|v| nt * v));
                o.observed.extend(yv.iter().map(|v| nt * v));
                o.counterfactual
                    .extend(gp.control.iter().map(|&x| nt * (a + b * x)));
                o.counterfactual.extend(pred.iter().map(|v| nt * v));
            }
            o
        })
        .collect();

    let mut res = MdeResults {
        n_designs: n,
        n_cells: k,
        n_time: tt,
        mde_abs: vec![0.0; n * k],
        mde_pct: vec![0.0; n * k],
        p_value: vec![0.0; n * k],
        observed: Vec::with_capacity(n * k * tt),
        counterfactual: Vec::with_capacity(n * k * tt),
    };
    for j in 0..k {
        let effects: Vec<f64> = per.iter().map(|o| o.effect[j]).collect();
        let se = std(&effects);
        let mde_abs = se * z_score_sum;
        for (i, o) in per.iter().enumerate() {
            let b = o.baseline[j];
            res.mde_abs[i * k + j] = mde_abs;
            res.mde_pct[i * k + j] = if b > 1e-9 { mde_abs / b } else { f64::NAN };
            let z = o.effect[j] / se.max(1e-10);
            let p = match test_type {
                TestType::TwoSided => 2.0 * (1.0 - norm_cdf(z.abs())),
                TestType::OneSided => 1.0 - norm_cdf(z),
            };
            res.p_value[i * k + j] = if se > 1e-10 { p } else { 1.0 };
        }
    }
    for o in per {
        res.observed.extend(o.observed);
        res.counterfactual.extend(o.counterfactual);
    }
    Ok(res)
}

/// `tbr.check_slope_similarity`: does the treatment-vs-control slope of the
/// response match that of spend? (Go-dark and heavy-up tests assume the
/// response moves with spend.) True when the symmetric difference
/// `2|b1 - b2| / (|b1| + |b2|)` is at most `tolerance`; false if either slope
/// is (nearly) zero.
pub fn slope_similarity(
    masks: &Masks,
    conversions: &Panel,
    spend: &Panel,
    tolerance: f64,
    cell: u32,
) -> Result<Vec<bool>> {
    check_geos(conversions, masks)?;
    check_geos(spend, masks)?;
    Ok((0..masks.len())
        .into_par_iter()
        .map(|i| slope_ok(masks.row(i), conversions, spend, tolerance, cell))
        .collect())
}

pub(crate) fn slope_ok(
    mask: &[u32],
    conversions: &Panel,
    spend: &Panel,
    tolerance: f64,
    cell: u32,
) -> bool {
    let gc = group_means(conversions, mask, &[cell]);
    let (_, b_conv) = fit_linear_regression(&gc.control, gc.cell(0));
    let gs = group_means(spend, mask, &[cell]);
    let (_, b_spend) = fit_linear_regression(&gs.control, gs.cell(0));
    let denom = b_conv.abs() + b_spend.abs();
    let is_zero = b_conv.abs() < 1e-10 || b_spend.abs() < 1e-10;
    let diff = if is_zero {
        f64::INFINITY
    } else {
        2.0 * (b_conv - b_spend).abs() / denom
    };
    diff <= tolerance
}

/// An estimate with its interval (`api.Estimate`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub point_estimate: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub standard_deviation: f64,
    pub p_value: f64,
}

/// Inputs to [`analyze`] (`tbr.analyze`).
pub struct AnalyzeInput<'a> {
    /// Pre-test response: training dates then validation dates.
    pub pretest: &'a Panel,
    /// How many of the last pre-test dates are the validation split (the
    /// experiment duration in the reference).
    pub n_val: usize,
    pub test: &'a Panel,
    /// The real assignment: 0 control, k for cell k.
    pub treatment_mask: &'a [u32],
    /// Placebo assignments over all geos (real treatment geos are 0).
    pub placebo_masks: &'a Masks,
    pub alpha: f64,
    pub experiment_type: ExperimentType,
    pub test_type: TestType,
    pub cell: u32,
    pub pretest_spend: Option<&'a Panel>,
    pub test_spend: Option<&'a Panel>,
}

/// Result of [`analyze`] (`tbr.TbrAnalysisResult`). Series are per date.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TbrAnalysis {
    /// Total incremental response over the test period.
    pub lift: Estimate,
    /// Lift relative to the counterfactual.
    pub percent_lift: Estimate,
    /// Incremental response per unit of incremental spend (iROAS when the
    /// response is revenue).
    pub icpd: Option<Estimate>,
    /// Test period: `[lift, lower, upper]` of the cumulative lift.
    pub cumulative_lift: Vec<[f64; 3]>,
    pub cumulative_icpd: Option<Vec<[f64; 3]>>,
    /// Pre-test and test: `[observed, counterfactual, lower, upper]`
    /// (bounds NaN in the pre-test).
    pub counterfactual: Vec<[f64; 4]>,
    /// Pre-test and test: `[difference, lower, upper]`.
    pub pointwise: Vec<[f64; 3]>,
    pub counterfactual_spend: Option<Vec<f64>>,
    /// Out-of-sample RMSE of the validation fit (geo-mean units).
    pub rmse: f64,
    pub n_placebos: usize,
    pub n_treatment_geos: usize,
}

struct Placebo {
    y_test: Vec<f64>,
    y_pred: Vec<f64>,
    rmse: f64,
    log_rmse: f64,
}

/// Fit on train, score on validation, refit on the whole pre-test, predict
/// the test period. `y` and `x` cover pre-test then test.
fn fit_and_predict(y: &[f64], x: &[f64], n_pre: usize, n_val: usize) -> Placebo {
    let n_train = n_pre - n_val;
    let (a_tr, b_tr) = fit_linear_regression(&x[..n_train], &y[..n_train]);
    let yv = &y[n_train..n_pre];
    let xv = &x[n_train..n_pre];
    let pv: Vec<f64> = xv.iter().map(|&v| a_tr + b_tr * v).collect();
    let rmse = (yv
        .iter()
        .zip(&pv)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / yv.len() as f64)
        .sqrt();
    let scale = yv.iter().map(|v| v.abs()).sum::<f64>() / yv.len() as f64;
    let log_rmse = (yv
        .iter()
        .zip(&pv)
        .map(|(&a, &b)| {
            let e = regularized_log_ratio(a, b, Some(scale));
            e * e
        })
        .sum::<f64>()
        / yv.len() as f64)
        .sqrt();
    let (a, b) = fit_linear_regression(&x[..n_pre], &y[..n_pre]);
    let y_test = y[n_pre..].to_vec();
    let y_pred = x[n_pre..].iter().map(|&v| a + b * v).collect();
    Placebo {
        y_test,
        y_pred,
        rmse,
        log_rmse,
    }
}

fn cumsum(x: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    x.iter()
        .map(|v| {
            acc += v;
            acc
        })
        .collect()
}

/// `util.compute_cis`.
pub fn compute_cis(
    estimate: f64,
    rmse: f64,
    t_placebo: &[f64],
    alpha: f64,
    test_type: TestType,
) -> (f64, f64) {
    let mut s = t_placebo.to_vec();
    match test_type {
        TestType::TwoSided => {
            let hi = quantile_in_place(&mut s, 1.0 - alpha / 2.0);
            let lo = quantile_in_place(&mut s, alpha / 2.0);
            (estimate - hi * rmse, estimate - lo * rmse)
        }
        TestType::OneSided => {
            let hi = quantile_in_place(&mut s, 1.0 - alpha);
            (estimate - hi * rmse, f64::INFINITY)
        }
    }
}

/// `util.compute_studentized_p_value`.
pub fn studentized_p_value(
    estimate: f64,
    rmse: f64,
    t_placebo: &[f64],
    test_type: TestType,
) -> f64 {
    let t_obs = estimate / rmse.max(1e-9);
    let n = t_placebo.len();
    let n_extreme = match test_type {
        TestType::TwoSided => {
            let left = t_placebo.iter().filter(|&&t| t <= t_obs).count();
            let right = t_placebo.iter().filter(|&&t| t >= t_obs).count();
            (2 * left.min(right)).min(n)
        }
        TestType::OneSided => t_placebo.iter().filter(|&&t| t >= t_obs).count(),
    };
    (1.0 + n_extreme as f64) / (1.0 + n as f64)
}

/// `util.get_percent_lift`: percent lift on the log scale, with the
/// interval from the placebos' log-scale t statistics.
#[allow(clippy::too_many_arguments)]
pub fn percent_lift(
    y_test: f64,
    y_pred: f64,
    log_rmse: f64,
    y_test_placebos: &[f64],
    y_pred_placebos: &[f64],
    placebo_log_rmses: &[f64],
    alpha: f64,
    experiment_type: ExperimentType,
    test_type: TestType,
) -> Estimate {
    let log_estimate = regularized_log_ratio(y_test, y_pred, None);
    let t_obs = log_estimate / log_rmse.max(1e-9);
    let t_placebo: Vec<f64> = y_test_placebos
        .iter()
        .zip(y_pred_placebos)
        .zip(placebo_log_rmses)
        .map(|((&a, &b), &r)| regularized_log_ratio(a, b, None) / r.max(1e-9))
        .collect();
    let n = t_placebo.len();
    let mut s = t_placebo.clone();
    let (n_extreme, mut lower, mut upper) = match test_type {
        TestType::TwoSided => {
            let left = t_placebo.iter().filter(|&&t| t <= t_obs).count();
            let right = t_placebo.iter().filter(|&&t| t >= t_obs).count();
            let ne = (2 * left.min(right)).min(n);
            let qh = quantile_in_place(&mut s, 1.0 - alpha / 2.0);
            let ql = quantile_in_place(&mut s, alpha / 2.0);
            (
                ne,
                (log_estimate - qh * log_rmse).exp() - 1.0,
                (log_estimate - ql * log_rmse).exp() - 1.0,
            )
        }
        TestType::OneSided => {
            if experiment_type == ExperimentType::GoDark {
                let ne = t_placebo.iter().filter(|&&t| t <= t_obs).count();
                let q = quantile_in_place(&mut s, alpha);
                (
                    ne,
                    f64::NEG_INFINITY,
                    (log_estimate - q * log_rmse).exp() - 1.0,
                )
            } else {
                let ne = t_placebo.iter().filter(|&&t| t >= t_obs).count();
                let q = quantile_in_place(&mut s, 1.0 - alpha);
                (ne, (log_estimate - q * log_rmse).exp() - 1.0, f64::INFINITY)
            }
        }
    };
    let p_value = (1.0 + n_extreme as f64) / (1.0 + n as f64);
    let mut estimate = log_estimate.exp() - 1.0;
    let se_log = std(&t_placebo) * log_rmse;
    let sd = log_estimate.exp() * se_log;
    if experiment_type == ExperimentType::GoDark {
        estimate = -estimate;
        (lower, upper) = (-upper, -lower);
    }
    Estimate {
        point_estimate: estimate,
        lower_bound: lower,
        upper_bound: upper,
        standard_deviation: sd,
        p_value,
    }
}

/// `tbr.analyze`: the TBR readout of one cell, with placebo-based intervals.
pub fn analyze(inp: &AnalyzeInput<'_>) -> Result<TbrAnalysis> {
    let g = inp.treatment_mask.len();
    for p in [inp.pretest, inp.test] {
        if p.n_geo() != g {
            return Err(GeoError::Shape(
                "panels and treatment mask have different geos".into(),
            ));
        }
    }
    if inp.placebo_masks.n_geo() != g {
        return Err(GeoError::Shape(
            "placebo masks have the wrong geo count".into(),
        ));
    }
    if inp.placebo_masks.is_empty() {
        return Err(GeoError::Invalid("no placebo masks".into()));
    }
    let n_pre = inp.pretest.n_time();
    if inp.n_val == 0 || inp.n_val >= n_pre {
        return Err(GeoError::Invalid(format!(
            "validation split of {} dates needs a longer pre-test than {n_pre} dates",
            inp.n_val
        )));
    }
    let full = inp.pretest.concat_time(inp.test)?;
    let n_test = inp.test.n_time();
    let mask = inp.treatment_mask;
    let cell = inp.cell;

    // Real fit.
    let (y, n_t) = mean_where(&full, |i| mask[i] == cell);
    let (x, _) = mean_where(&full, |i| mask[i] == 0);
    let real = fit_and_predict(&y, &x, n_pre, inp.n_val);
    let (a_pre, b_pre) = fit_linear_regression(&x[..n_pre], &y[..n_pre]);
    let y_pretest = &y[..n_pre];
    let y_pred_pre: Vec<f64> = x[..n_pre].iter().map(|&v| a_pre + b_pre * v).collect();
    let rmse = real.rmse;
    let n_treat = n_t as f64;

    let y_test_cumul = cumsum(&real.y_test);
    let y_pred_cumul = cumsum(&real.y_pred);
    let geo_avg_cumul: Vec<f64> = y_test_cumul
        .iter()
        .zip(&y_pred_cumul)
        .map(|(a, b)| a - b)
        .collect();

    // Placebos.
    let placebos: Vec<Placebo> = (0..inp.placebo_masks.len())
        .into_par_iter()
        .map(|i| {
            let p = inp.placebo_masks.row(i);
            let (py, _) = mean_where(&full, |j| p[j] == cell);
            let (px, _) = mean_where(&full, |j| mask[j] == 0 && p[j] == 0);
            fit_and_predict(&py, &px, n_pre, inp.n_val)
        })
        .collect();
    let n_pl = placebos.len();
    let sign = inp.experiment_type.sign();

    // t statistics per placebo and date, stored date-major for the quantiles.
    let mut t_cum = vec![0.0; n_test * n_pl];
    let mut t_point = vec![0.0; n_test * n_pl];
    let mut pl_test_cumul_last = Vec::with_capacity(n_pl);
    let mut pl_pred_cumul_last = Vec::with_capacity(n_pl);
    let mut pl_log_rmse = Vec::with_capacity(n_pl);
    for (i, p) in placebos.iter().enumerate() {
        let d = p.rmse.max(1e-9);
        let (mut ct, mut cp) = (0.0, 0.0);
        for t in 0..n_test {
            ct += p.y_test[t];
            cp += p.y_pred[t];
            t_cum[t * n_pl + i] = sign * ((ct - cp) / d);
            t_point[t * n_pl + i] = sign * ((p.y_test[t] - p.y_pred[t]) / d);
        }
        pl_test_cumul_last.push(ct);
        pl_pred_cumul_last.push(cp);
        pl_log_rmse.push(p.log_rmse);
    }

    let mut cumulative_lift = Vec::with_capacity(n_test);
    for t in 0..n_test {
        let est = sign * geo_avg_cumul[t];
        let (lo, hi) = compute_cis(
            est,
            rmse,
            &t_cum[t * n_pl..(t + 1) * n_pl],
            inp.alpha,
            inp.test_type,
        );
        cumulative_lift.push([
            sign * (n_treat * geo_avg_cumul[t]),
            n_treat * lo,
            n_treat * hi,
        ]);
    }
    let last = n_test - 1;
    let t_last = &t_cum[last * n_pl..];
    let p_value = studentized_p_value(sign * geo_avg_cumul[last], rmse, t_last, inp.test_type);
    let lift_sd = n_treat * (std(t_last) * rmse);
    let lift = Estimate {
        point_estimate: cumulative_lift[last][0],
        lower_bound: cumulative_lift[last][1],
        upper_bound: cumulative_lift[last][2],
        standard_deviation: lift_sd,
        p_value,
    };
    let percent = percent_lift(
        n_treat * y_test_cumul[last],
        n_treat * y_pred_cumul[last],
        real.log_rmse,
        &pl_test_cumul_last,
        &pl_pred_cumul_last,
        &pl_log_rmse,
        inp.alpha,
        inp.experiment_type,
        inp.test_type,
    );

    // Pointwise.
    let mut pointwise = Vec::with_capacity(n_pre + n_test);
    let mut counterfactual = Vec::with_capacity(n_pre + n_test);
    for t in 0..n_pre {
        let obs = n_treat * y_pretest[t];
        let cf = n_treat * y_pred_pre[t];
        pointwise.push([sign * (obs - cf), f64::NAN, f64::NAN]);
        counterfactual.push([obs, cf, f64::NAN, f64::NAN]);
    }
    for t in 0..n_test {
        let total_effect = sign * (n_treat * (real.y_test[t] - real.y_pred[t]));
        let (lo, hi) = compute_cis(
            total_effect / n_treat,
            rmse,
            &t_point[t * n_pl..(t + 1) * n_pl],
            inp.alpha,
            inp.test_type,
        );
        let (lo, hi) = (n_treat * lo, n_treat * hi);
        pointwise.push([total_effect, lo, hi]);
        let obs = n_treat * real.y_test[t];
        let pred = n_treat * real.y_pred[t];
        let (cf_lo, cf_hi) = if sign == 1.0 {
            (obs - hi, obs - lo)
        } else {
            (obs + lo, obs + hi)
        };
        counterfactual.push([obs, pred, cf_lo, cf_hi]);
    }

    // Incremental cost per dollar.
    let (mut icpd, mut cumulative_icpd, mut counterfactual_spend) = (None, None, None);
    if let (Some(ps), Some(ts)) = (inp.pretest_spend, inp.test_spend) {
        if ps.n_geo() != g || ts.n_geo() != g || ts.n_time() != n_test {
            return Err(GeoError::Shape(
                "spend panels don't match the response".into(),
            ));
        }
        let (ys_pre, _) = mean_where(ps, |i| mask[i] == cell);
        let (xs_pre, _) = mean_where(ps, |i| mask[i] == 0);
        let (a_s, b_s) = fit_linear_regression(&xs_pre, &ys_pre);
        let (ys_test, _) = mean_where(ts, |i| mask[i] == cell);
        let (xs_test, _) = mean_where(ts, |i| mask[i] == 0);
        let ys_pred: Vec<f64> = xs_test.iter().map(|&v| a_s + b_s * v).collect();
        let inc: Vec<f64> = ys_test
            .iter()
            .zip(&ys_pred)
            .map(|(a, b)| sign * n_treat * (a - b))
            .collect();
        let cum_inc = cumsum(&inc);
        let series: Vec<[f64; 3]> = (0..n_test)
            .map(|t| {
                [
                    cumulative_lift[t][0] / cum_inc[t],
                    cumulative_lift[t][1] / cum_inc[t],
                    cumulative_lift[t][2] / cum_inc[t],
                ]
            })
            .collect();
        icpd = Some(Estimate {
            point_estimate: series[last][0],
            lower_bound: series[last][1],
            upper_bound: series[last][2],
            standard_deviation: lift_sd / cum_inc[last],
            p_value,
        });
        cumulative_icpd = Some(series);
        counterfactual_spend = Some(ys_pred.iter().map(|v| v * n_treat).collect());
    }

    Ok(TbrAnalysis {
        lift,
        percent_lift: percent,
        icpd,
        cumulative_lift,
        cumulative_icpd,
        counterfactual,
        pointwise,
        counterfactual_spend,
        rmse,
        n_placebos: n_pl,
        n_treatment_geos: n_t,
    })
}

fn check_geos(p: &Panel, m: &Masks) -> Result<()> {
    if p.n_geo() != m.n_geo() {
        return Err(GeoError::Shape(format!(
            "panel has {} geos, masks have {}",
            p.n_geo(),
            m.n_geo()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn regression_cases_from_reference_tests() {
        // tbr_test.py: test_fit_linear_regression*
        let (a, b) = fit_linear_regression(&[0.0, 1.0, 2.0, 3.0, 4.0], &[1.0, 3.0, 5.0, 7.0, 9.0]);
        assert_relative_eq!(a, 1.0);
        assert_relative_eq!(b, 2.0);
        let (a, b) = fit_linear_regression(&[100.0; 3], &[110.0, 120.0, 130.0]);
        assert_eq!((a, b), (120.0, 0.0));
        let (a, b) = fit_linear_regression(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5.0, 4.0, 3.0, 2.0, 1.0]);
        assert_eq!((a, b), (3.0, 0.0));
    }

    #[test]
    fn p_values_and_cis_from_reference_tests() {
        // test_compute_studentized_p_value: n_extreme = 2 * min(3, 2) capped at 4
        let p = studentized_p_value(10.0, 1.0, &[0.0, 5.0, 10.0, 15.0], TestType::TwoSided);
        assert_relative_eq!(p, 1.0);
        // test_compute_cis_two_sided / one_sided: estimate 100, rmse 10, alpha 0.1
        let (lo, hi) = compute_cis(100.0, 10.0, &[-1.0, 0.0, 1.0], 0.1, TestType::TwoSided);
        assert_relative_eq!(lo, 91.0, max_relative = 1e-14);
        assert_relative_eq!(hi, 109.0, max_relative = 1e-14);
        let (lo, hi) = compute_cis(100.0, 10.0, &[-1.0, 0.0, 1.0], 0.1, TestType::OneSided);
        assert_relative_eq!(lo, 92.0, max_relative = 1e-14);
        assert!(hi.is_infinite());
    }

    #[test]
    fn invalid_designs_have_nan_r2() {
        let p = Panel::from_time_major(&[0.0; 40], 10, 4).unwrap();
        let m = Masks::new(vec![0, 0, 0, 0, 1, 1, 1, 1], 4).unwrap();
        let r = r2_scores(&p, &p, &m, &[1]).unwrap();
        assert!(r[0].is_nan() && r[1].is_nan());
    }

    #[test]
    fn identical_geos_have_zero_mde() {
        let t: Vec<f64> = (0..15).map(|v| v as f64).collect();
        let mut tm = Vec::new();
        for v in &t {
            tm.extend([*v; 3]);
        }
        let all = Panel::from_time_major(&tm, 15, 3).unwrap();
        let pre = all.time_slice(0, 10);
        let val = all.time_slice(10, 15);
        let m = Masks::new(vec![1, 0, 0], 3).unwrap();
        let r = mde(&pre, &val, &m, 1.96, &[1], TestType::TwoSided).unwrap();
        assert_eq!(r.mde_abs, vec![0.0]);
        assert_eq!(r.mde_pct, vec![0.0]);
        assert_eq!(r.p_value, vec![1.0]);
    }
}

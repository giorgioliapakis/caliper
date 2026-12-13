//! One Robyn model at fixed hyperparameters: transforms, ridge, decomposition
//! and objectives (`robyn_mmm`'s inner `robyn_iterations`, `model_refit`,
//! `model_decomp` and the DECOMP.RSSD block of Robyn 3.12.1 `R/model.R`).
//!
//! Glossary:
//! * **NRMSE**: root mean squared error of the fit divided by the range of
//!   the KPI, so it is comparable across brands. Lower is a closer fit.
//! * **DECOMP.RSSD**: the distance between each paid channel's share of
//!   spend and its share of modelled effect (`sqrt(sum((effect - spend)^2))`).
//!   Robyn uses it to prefer models whose story isn't wildly different from
//!   how the money was spent. It is a plausibility heuristic, not a truth
//!   score.
//! * **MAPE.LIFT**: the mean absolute percentage error between the model's
//!   effect during a lift study and the study's measured lift.

use crate::calibration::{self, LiftResult, LiftStudy};
use crate::error::{Result, ScreenError, input};
use crate::ridge::{self, Solver};
use crate::rmath;
use crate::transform::{self, AdstockKind, Inflexion};
use serde::{Deserialize, Serialize};

/// A variable's role in the model, in Robyn's column order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Trend, season, holiday... (Prophet decomposition columns). Robyn
    /// bounds their coefficients to [0, 1] (trend [-1, 0] when it sums
    /// negative over the training rows).
    Prophet,
    /// Controls (competitor sales, events, prices...).
    Context,
    /// Paid media: adstocked, saturated, constrained by sign; has spend.
    Paid,
    /// Organic media (newsletters, PR): transformed like paid media, no spend.
    Organic,
}

/// Coefficient sign constraint (Robyn's "positive" / "negative" / "default").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Sign {
    #[default]
    Default,
    Positive,
    Negative,
}

/// One independent variable of the modelling table (`dt_mod`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Variable {
    pub name: String,
    pub role: Role,
    #[serde(default)]
    pub sign: Sign,
    /// Values over every row of the modelling data.
    pub values: Vec<f64>,
}

/// The modelling data: Robyn's `dt_mod` plus the window and raw spend.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScreenData {
    /// The KPI (`dep_var`), every row.
    pub dep: Vec<f64>,
    /// Dates as days since 1970-01-01, ascending.
    pub days: Vec<i64>,
    /// Days between rows (7 for weekly).
    pub day_interval: i64,
    /// Modelling window, 0-based inclusive row indices.
    pub window: (usize, usize),
    /// Independent variables, in the order prophet, context, paid, organic.
    pub vars: Vec<Variable>,
    /// Raw spend of each paid variable, every row, in paid order (Robyn's
    /// `dt_input` spends; the paid column itself may be exposure scaled to
    /// spend).
    pub spend: Vec<Vec<f64>>,
}

impl ScreenData {
    pub fn n(&self) -> usize {
        self.dep.len()
    }

    /// Indices of media variables (paid then organic) in `vars`.
    pub fn media(&self) -> Vec<usize> {
        let mut m: Vec<usize> = (0..self.vars.len())
            .filter(|&i| self.vars[i].role == Role::Paid)
            .collect();
        m.extend((0..self.vars.len()).filter(|&i| self.vars[i].role == Role::Organic));
        m
    }

    pub fn paid(&self) -> Vec<usize> {
        (0..self.vars.len())
            .filter(|&i| self.vars[i].role == Role::Paid)
            .collect()
    }

    /// Check shapes, order and values.
    pub fn validate(&self) -> Result<()> {
        let n = self.n();
        if n < 3 {
            return Err(input("need at least 3 rows"));
        }
        if self.days.len() != n {
            return Err(input("days and dep have different lengths"));
        }
        if self.days.windows(2).any(|w| w[1] <= w[0]) {
            return Err(input("dates must be strictly increasing"));
        }
        let (s, e) = self.window;
        if s > e || e >= n {
            return Err(input(format!("window {s}..={e} outside 0..{n}")));
        }
        if e - s + 1 < 3 {
            return Err(input("the window needs at least 3 rows"));
        }
        if self.dep.iter().any(|v| !v.is_finite()) {
            return Err(input("the KPI has missing or infinite values"));
        }
        let rank = |r: Role| match r {
            Role::Prophet => 0,
            Role::Context => 1,
            Role::Paid => 2,
            Role::Organic => 3,
        };
        if self
            .vars
            .windows(2)
            .any(|w| rank(w[1].role) < rank(w[0].role))
        {
            return Err(input(
                "variables must be ordered prophet, context, paid, organic",
            ));
        }
        for v in &self.vars {
            if v.values.len() != n {
                return Err(input(format!(
                    "{} has {} rows, expected {n}",
                    v.name,
                    v.values.len()
                )));
            }
            if v.values.iter().any(|x| !x.is_finite()) {
                return Err(input(format!("{} has missing or infinite values", v.name)));
            }
            if matches!(v.role, Role::Paid | Role::Organic) {
                if v.values.iter().any(|x| *x < 0.0) {
                    return Err(input(format!("{} has negative values", v.name)));
                }
                if v.values[s..=e].iter().all(|x| *x == 0.0) {
                    return Err(input(format!(
                        "{} is zero over the whole window; drop it or widen the window",
                        v.name
                    )));
                }
            }
        }
        let paid = self.paid();
        if paid.is_empty() {
            return Err(input("need at least one paid media variable"));
        }
        if self.spend.len() != paid.len() {
            return Err(input("spend must have one series per paid variable"));
        }
        for (k, sp) in self.spend.iter().enumerate() {
            if sp.len() != n || sp.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(input(format!(
                    "spend of {} must be {n} finite non-negative values",
                    self.vars[paid[k]].name
                )));
            }
        }
        Ok(())
    }
}

/// Whether a negative intercept is dropped (Robyn's `intercept_sign`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InterceptSign {
    /// Refit without an intercept when it comes out negative (Robyn default).
    #[default]
    NonNegative,
    Unconstrained,
}

/// Model settings shared by every fit in a screen (Robyn's `robyn_run`
/// arguments).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub adstock: AdstockKind,
    #[serde(default)]
    pub inflexion: Inflexion,
    #[serde(default = "yes")]
    pub intercept: bool,
    #[serde(default)]
    pub intercept_sign: InterceptSign,
    /// Multiply DECOMP.RSSD by (1 + share of paid channels with zero effect).
    #[serde(default = "yes")]
    pub rssd_zero_penalty: bool,
    /// Split train / validation / test by `train_size` and score NRMSE on the
    /// validation rows.
    #[serde(default)]
    pub ts_validation: bool,
    #[serde(default)]
    pub solver: Solver,
}

fn yes() -> bool {
    true
}

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig {
            adstock: AdstockKind::Geometric,
            inflexion: Inflexion::MaxTimesGamma,
            intercept: true,
            intercept_sign: InterceptSign::NonNegative,
            rssd_zero_penalty: true,
            ts_validation: false,
            solver: Solver::default(),
        }
    }
}

/// Transform hyperparameters of one media variable.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct MediaHyper {
    /// Geometric decay rate.
    #[serde(default)]
    pub theta: f64,
    /// Weibull shape and scale.
    #[serde(default)]
    pub shape: f64,
    #[serde(default)]
    pub scale: f64,
    pub alpha: f64,
    pub gamma: f64,
}

/// Every hyperparameter of one model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hyper {
    /// One per media variable (paid then organic).
    pub media: Vec<MediaHyper>,
    /// The ridge penalty (already scaled: Robyn's `lambda`, not `lambda_hp`).
    pub lambda: f64,
    /// Share of the window used for training (1 = all).
    pub train_size: f64,
}

/// Per-model quantities that don't depend on hyperparameters.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub data: ScreenData,
    pub config: ModelConfig,
    pub media: Vec<usize>,
    pub paid: Vec<usize>,
    /// Robyn's `lambda_max` (0.1 x the largest value of `lambda_seq`) and
    /// `lambda_min = lambda_max * 1e-4`.
    pub lambda_max: f64,
    pub lambda_min: f64,
    pub total_spend: Vec<f64>,
    pub mean_spend: Vec<f64>,
    pub spend_share: Vec<f64>,
    pub studies: Vec<LiftStudy>,
}

/// Robyn's `lambda_min_ratio`.
pub const LAMBDA_MIN_RATIO: f64 = 1e-4;

impl Prepared {
    pub fn new(data: ScreenData, config: ModelConfig, studies: Vec<LiftStudy>) -> Result<Self> {
        data.validate()?;
        let n = data.n();
        let p = data.vars.len();
        let mut x = vec![0.0; n * p];
        for (j, v) in data.vars.iter().enumerate() {
            for i in 0..n {
                x[i * p + j] = v.values[i];
            }
        }
        let seq = ridge::lambda_seq(&x, n, p, &data.dep, 100, LAMBDA_MIN_RATIO);
        let lambda_max = seq.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 0.1;
        let lambda_min = lambda_max * LAMBDA_MIN_RATIO;
        let (s, e) = data.window;
        let total_spend: Vec<f64> = data
            .spend
            .iter()
            .map(|sp| rmath::sum(sp[s..=e].iter().copied()))
            .collect();
        let mean_spend: Vec<f64> = data
            .spend
            .iter()
            .map(|sp| rmath::mean(&sp[s..=e]))
            .collect();
        let all = rmath::sum(total_spend.iter().copied());
        let spend_share = total_spend.iter().map(|t| t / all).collect();
        let media = data.media();
        let paid = data.paid();
        for st in &studies {
            st.validate(&data, &media)?;
        }
        Ok(Prepared {
            data,
            config,
            media,
            paid,
            lambda_max,
            lambda_min,
            total_spend,
            mean_spend,
            spend_share,
            studies,
        })
    }

    /// Robyn's scaling of `lambda_hp` in [0, 1] to a penalty.
    pub fn lambda_from_hp(&self, hp: f64) -> f64 {
        self.lambda_min + (self.lambda_max - self.lambda_min) * hp
    }
}

/// Decomposition totals of one term (Robyn's `xDecompAgg` row).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TermDecomp {
    pub name: String,
    #[serde(with = "crate::nf::f")]
    pub coef: f64,
    #[serde(with = "crate::nf::f")]
    pub xdecomp_agg: f64,
    #[serde(with = "crate::nf::f")]
    pub xdecomp_perc: f64,
    #[serde(with = "crate::nf::f")]
    pub xdecomp_mean_non0: f64,
    #[serde(with = "crate::nf::f")]
    pub xdecomp_mean_non0_perc: f64,
    pub pos: bool,
}

/// What one fit returns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fit {
    #[serde(with = "crate::nf::f")]
    pub intercept: f64,
    /// One per variable, in `ScreenData::vars` order.
    #[serde(with = "crate::nf::vec")]
    pub coefs: Vec<f64>,
    /// 0 when the intercept was dropped (Robyn's `df.int`).
    pub df_int: u8,
    #[serde(with = "crate::nf::f")]
    pub rsq_train: f64,
    #[serde(with = "crate::nf::f")]
    pub rsq_val: f64,
    #[serde(with = "crate::nf::f")]
    pub rsq_test: f64,
    #[serde(with = "crate::nf::f")]
    pub nrmse_train: f64,
    #[serde(with = "crate::nf::f")]
    pub nrmse_val: f64,
    #[serde(with = "crate::nf::f")]
    pub nrmse_test: f64,
    /// The objective: `nrmse_val` with time-series validation, else `nrmse_train`.
    #[serde(with = "crate::nf::f")]
    pub nrmse: f64,
    #[serde(with = "crate::nf::f")]
    pub decomp_rssd: f64,
    /// Mean lift MAPE (0 without studies).
    #[serde(with = "crate::nf::f")]
    pub mape: f64,
    #[serde(with = "crate::nf::f")]
    pub lambda: f64,
    #[serde(with = "crate::nf::f")]
    pub train_size: f64,
    /// Hill inflexion and adstock inflation per media variable.
    #[serde(with = "crate::nf::vec")]
    pub inflexions: Vec<f64>,
    #[serde(with = "crate::nf::vec")]
    pub inflations: Vec<f64>,
    /// Intercept first, then every variable.
    pub decomp: Vec<TermDecomp>,
    /// Per paid variable.
    #[serde(with = "crate::nf::vec")]
    pub effect_share: Vec<f64>,
    #[serde(with = "crate::nf::vec")]
    pub spend_share: Vec<f64>,
    #[serde(with = "crate::nf::vec")]
    pub total_spend: Vec<f64>,
    #[serde(with = "crate::nf::vec")]
    pub mean_spend: Vec<f64>,
    /// Total ROI: modelled effect over the window / spend over the window.
    #[serde(with = "crate::nf::vec")]
    pub roi_total: Vec<f64>,
    pub lift: Vec<LiftResult>,
    pub ridge_passes: usize,
}

/// The window design and transform pieces of one hyperparameter set.
#[derive(Clone, Debug)]
pub struct Design {
    /// Window rows x variables, row-major (Robyn's `x_window`).
    pub x: Vec<f64>,
    pub rows: usize,
    pub inflexions: Vec<f64>,
    pub inflations: Vec<f64>,
    /// Saturated immediate and carryover parts per media (window rows).
    pub immediate: Vec<Vec<f64>>,
    pub carryover: Vec<Vec<f64>>,
}

fn check_hyper(prep: &Prepared, h: &Hyper) -> Result<()> {
    if h.media.len() != prep.media.len() {
        return Err(ScreenError::Hyper(format!(
            "{} media hyperparameter sets for {} media variables",
            h.media.len(),
            prep.media.len()
        )));
    }
    if !(h.lambda >= 0.0 && h.lambda.is_finite()) {
        return Err(ScreenError::Hyper("lambda must be finite and >= 0".into()));
    }
    if !(h.train_size > 0.1 && h.train_size <= 1.0) {
        return Err(ScreenError::Hyper("train_size must be in (0.1, 1]".into()));
    }
    for (k, m) in h.media.iter().enumerate() {
        let name = &prep.data.vars[prep.media[k]].name;
        let bad = |what: &str| ScreenError::Hyper(format!("{name}: {what}"));
        match prep.config.adstock {
            AdstockKind::Geometric => {
                if !(0.0..1.0).contains(&m.theta) {
                    return Err(bad("theta must be in [0, 1)"));
                }
            }
            _ => {
                if !(0.0..20.0).contains(&m.shape) {
                    return Err(bad("shape must be in [0, 20)"));
                }
                if !(0.0..=1.0).contains(&m.scale) {
                    return Err(bad("scale must be in [0, 1]"));
                }
            }
        }
        if !(m.alpha > 0.0 && m.alpha < 10.0) {
            return Err(bad("alpha must be in (0, 10)"));
        }
        if !(m.gamma > 0.0 && m.gamma <= 1.0) {
            return Err(bad("gamma must be in (0, 1]"));
        }
    }
    Ok(())
}

/// Robyn's `run_transformations`: adstock over all rows, saturation over the
/// window; the window design matrix.
pub fn design(prep: &Prepared, h: &Hyper) -> Result<Design> {
    check_hyper(prep, h)?;
    let d = &prep.data;
    let (s, e) = d.window;
    let rows = e - s + 1;
    let p = d.vars.len();
    let mut x = vec![0.0; rows * p];
    for (j, v) in d.vars.iter().enumerate() {
        if matches!(v.role, Role::Paid | Role::Organic) {
            continue;
        }
        for i in 0..rows {
            x[i * p + j] = v.values[s + i];
        }
    }
    let mut inflexions = Vec::with_capacity(prep.media.len());
    let mut inflations = Vec::with_capacity(prep.media.len());
    let mut immediate = Vec::with_capacity(prep.media.len());
    let mut carryover = Vec::with_capacity(prep.media.len());
    for (k, &j) in prep.media.iter().enumerate() {
        let m = &d.vars[j].values;
        let hk = &h.media[k];
        let ad = match prep.config.adstock {
            AdstockKind::Geometric => transform::geometric(m, hk.theta),
            kind => transform::weibull(m, hk.shape, hk.scale, kind),
        };
        let total_rw = &ad.decayed[s..=e];
        let imm_src: &[f64] = if prep.config.adstock == AdstockKind::WeibullPdf {
            &ad.immediate
        } else {
            m
        };
        let caov_rw: Vec<f64> = (s..=e).map(|t| ad.decayed[t] - imm_src[t]).collect();
        let (sat, inflexion) =
            transform::hill(total_rw, hk.alpha, hk.gamma, None, prep.config.inflexion);
        let (sat_c, _) = transform::hill(
            total_rw,
            hk.alpha,
            hk.gamma,
            Some(&caov_rw),
            prep.config.inflexion,
        );
        for i in 0..rows {
            x[i * p + j] = sat[i];
        }
        let nan0 = |v: f64| if v.is_nan() { 0.0 } else { v };
        immediate.push((0..rows).map(|i| nan0(sat[i] - sat_c[i])).collect());
        carryover.push(sat_c.iter().map(|&v| nan0(v)).collect());
        inflexions.push(inflexion);
        inflations.push(ad.inflation);
    }
    Ok(Design {
        x,
        rows,
        inflexions,
        inflations,
        immediate,
        carryover,
    })
}

/// R's `get_rsq` (adjusted R²).
fn adj_rsq(truth: &[f64], pred: &[f64], p: usize, df_int: u8, n_train: Option<usize>) -> f64 {
    let sse = rmath::sum(truth.iter().zip(pred).map(|(t, q)| (q - t) * (q - t)));
    let m = rmath::mean(truth);
    let sst = rmath::sum(truth.iter().map(|t| (t - m) * (t - m)));
    let rsq = 1.0 - sse / sst;
    let n = n_train.unwrap_or(truth.len()) as f64;
    let rdf = n - p as f64 - 1.0;
    1.0 - (1.0 - rsq) * ((n - df_int as f64) / rdf)
}

fn nrmse(truth: &[f64], pred: &[f64]) -> f64 {
    let mse = rmath::mean(
        &truth
            .iter()
            .zip(pred)
            .map(|(t, q)| (t - q) * (t - q))
            .collect::<Vec<_>>(),
    );
    let (lo, hi) = truth
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    mse.sqrt() / (hi - lo)
}

/// The coefficient limits Robyn passes to glmnet for the training rows.
pub fn limits(prep: &Prepared, x_train: &[f64], n_train: usize) -> (Vec<f64>, Vec<f64>) {
    let d = &prep.data;
    let p = d.vars.len();
    let mut lo = vec![0.0; p];
    let mut hi = vec![0.0; p];
    for (j, v) in d.vars.iter().enumerate() {
        match v.role {
            Role::Prophet => {
                lo[j] = 0.0;
                hi[j] = 1.0;
                if v.name == "trend" {
                    let s = rmath::sum((0..n_train).map(|i| x_train[i * p + j]));
                    if s < 0.0 {
                        lo[j] = -1.0;
                        hi[j] = 0.0;
                    }
                }
            }
            _ => {
                lo[j] = if v.sign == Sign::Positive {
                    0.0
                } else {
                    f64::NEG_INFINITY
                };
                hi[j] = if v.sign == Sign::Negative {
                    0.0
                } else {
                    f64::INFINITY
                };
            }
        }
    }
    (lo, hi)
}

/// Fit one model and compute its decomposition and objectives.
pub fn fit(prep: &Prepared, h: &Hyper) -> Result<Fit> {
    let des = design(prep, h)?;
    fit_design(prep, h, &des, None)
}

/// [`fit`] on a precomputed design; `decomp_out` receives the per-row
/// decomposition (`xDecompVec`: intercept then variables, row-major) when given.
pub fn fit_design(
    prep: &Prepared,
    h: &Hyper,
    des: &Design,
    decomp_out: Option<&mut Vec<f64>>,
) -> Result<Fit> {
    let d = &prep.data;
    let cfg = &prep.config;
    let p = d.vars.len();
    let rows = des.rows;
    let (s, e) = d.window;
    let y: &[f64] = &d.dep[s..=e];
    // Split.
    let (n_train, n_val) = if h.train_size < 1.0 {
        let tr = rmath::quantile_seq(rows, h.train_size).floor() as usize;
        let val_size = (1.0 - h.train_size) / 2.0;
        let va = tr + (val_size * rows as f64).floor() as usize;
        (tr, va - tr)
    } else {
        (rows, 0)
    };
    if n_train < 2 || (h.train_size < 1.0 && (n_val == 0 || n_train + n_val >= rows)) {
        return Err(ScreenError::Hyper(
            "train_size leaves an empty split".into(),
        ));
    }
    let x_train = &des.x[..n_train * p];
    let y_train = &y[..n_train];
    let (lo, hi) = limits(prep, x_train, n_train);
    let mut fit = ridge::fit(
        x_train,
        n_train,
        y_train,
        h.lambda,
        &lo,
        &hi,
        cfg.intercept,
        cfg.solver,
    )?;
    let mut df_int = 1u8;
    if cfg.intercept_sign == InterceptSign::NonNegative && fit.intercept < 0.0 {
        fit = ridge::fit(
            x_train, n_train, y_train, h.lambda, &lo, &hi, false, cfg.solver,
        )?;
        df_int = 0;
    }
    let y_pred = fit.predict(&des.x, rows);
    let pred_train = &y_pred[..n_train];
    let rsq_train = adj_rsq(y_train, pred_train, p, df_int, None);
    let nrmse_train = nrmse(y_train, pred_train);
    let (rsq_val, rsq_test, nrmse_val, nrmse_test) = if n_val > 0 {
        let (a, b) = (n_train, n_train + n_val);
        (
            adj_rsq(&y[a..b], &y_pred[a..b], p, df_int, Some(n_train)),
            adj_rsq(&y[b..], &y_pred[b..], p, df_int, Some(n_train)),
            nrmse(&y[a..b], &y_pred[a..b]),
            nrmse(&y[b..], &y_pred[b..]),
        )
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };
    let nrmse_obj = if cfg.ts_validation {
        nrmse_val
    } else {
        nrmse_train
    };

    // Decomposition (model_decomp): term contributions per window row.
    let terms = p + 1;
    let coef_at = |t: usize| {
        if t == 0 {
            fit.intercept
        } else {
            fit.coefs[t - 1]
        }
    };
    let mut dec = vec![0.0; rows * terms];
    for i in 0..rows {
        dec[i * terms] = fit.intercept;
        for j in 0..p {
            dec[i * terms + j + 1] = des.x[i * p + j] * fit.coefs[j];
        }
    }
    let y_hat_sum =
        rmath::sum((0..rows).map(|i| rmath::sum(dec[i * terms..(i + 1) * terms].iter().copied())));
    let mut decomp = Vec::with_capacity(terms);
    let mut col = vec![0.0; rows];
    let mut mean_non0 = vec![0.0; terms];
    let mut aggs = vec![0.0; terms];
    for t in 0..terms {
        for i in 0..rows {
            col[i] = dec[i * terms + t];
        }
        aggs[t] = rmath::sum(col.iter().copied());
        let any_pos = col.iter().any(|v| *v > 0.0);
        let mn = if any_pos {
            let nz: Vec<f64> = col.iter().copied().filter(|v| *v != 0.0).collect();
            rmath::mean(&nz)
        } else {
            0.0
        };
        mean_non0[t] = if mn.is_nan() { 0.0 } else { mn };
    }
    let mean_non0_sum = rmath::sum(mean_non0.iter().copied());
    for t in 0..terms {
        decomp.push(TermDecomp {
            name: if t == 0 {
                "(Intercept)".to_string()
            } else {
                d.vars[t - 1].name.clone()
            },
            coef: coef_at(t),
            xdecomp_agg: aggs[t],
            xdecomp_perc: aggs[t] / y_hat_sum,
            xdecomp_mean_non0: mean_non0[t],
            xdecomp_mean_non0_perc: mean_non0[t] / mean_non0_sum,
            pos: aggs[t] >= 0.0,
        });
    }

    // DECOMP.RSSD over paid media.
    let paid_perc: Vec<f64> = prep
        .paid
        .iter()
        .map(|&j| decomp[j + 1].xdecomp_perc)
        .collect();
    let perc_sum = rmath::sum(paid_perc.iter().copied());
    let effect_share: Vec<f64> = paid_perc.iter().map(|v| v / perc_sum).collect();
    let mut rssd = rmath::sum(
        effect_share
            .iter()
            .zip(&prep.spend_share)
            .map(|(a, b)| (a - b) * (a - b)),
    )
    .sqrt();
    if cfg.rssd_zero_penalty {
        let zeros = effect_share
            .iter()
            .filter(|v| rmath::round_digits(**v, 4) == 0.0)
            .count();
        rssd *= 1.0 + zeros as f64 / effect_share.len() as f64;
    }
    let mut effect_share = effect_share;
    if rssd.is_nan() {
        rssd = f64::INFINITY;
        // Robyn: effect shares that are NA stay NA, the rest become 0.
        for v in effect_share.iter_mut() {
            if !v.is_nan() {
                *v = 0.0;
            }
        }
    }

    // Lift calibration (MAPE.LIFT).
    let lift = if prep.studies.is_empty() {
        Vec::new()
    } else {
        calibration::lift(prep, h, &fit.coefs, &dec, terms)?
    };
    let mape = if lift.is_empty() {
        0.0
    } else {
        let v: Vec<f64> = lift
            .iter()
            .map(|l| l.mape_lift)
            .filter(|m| !m.is_nan())
            .collect();
        if v.is_empty() {
            f64::NAN
        } else {
            rmath::mean(&v)
        }
    };

    let roi_total = prep
        .paid
        .iter()
        .enumerate()
        .map(|(k, &j)| decomp[j + 1].xdecomp_agg / prep.total_spend[k])
        .collect();
    if let Some(out) = decomp_out {
        *out = dec;
    }
    Ok(Fit {
        intercept: fit.intercept,
        coefs: fit.coefs.clone(),
        df_int,
        rsq_train,
        rsq_val,
        rsq_test,
        nrmse_train,
        nrmse_val,
        nrmse_test,
        nrmse: nrmse_obj,
        decomp_rssd: rssd,
        mape,
        lambda: h.lambda,
        train_size: h.train_size,
        inflexions: des.inflexions.clone(),
        inflations: des.inflations.clone(),
        decomp,
        effect_share,
        spend_share: prep.spend_share.clone(),
        total_spend: prep.total_spend.clone(),
        mean_spend: prep.mean_spend.clone(),
        roi_total,
        lift,
        ridge_passes: fit.passes,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small synthetic table: trend, one control, two paid, one organic.
    pub fn toy() -> ScreenData {
        let n = 60;
        let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let w = |a: f64, b: f64| -> Vec<f64> {
            t.iter()
                .map(|i| (100.0 * (1.0 + (a * i).sin()) * (1.0 + 0.5 * (b * i).cos())).max(0.0))
                .collect()
        };
        let tv = w(0.3, 0.11);
        let search = w(0.17, 0.05);
        let news = w(0.5, 0.2);
        let ctrl: Vec<f64> = t.iter().map(|i| 50.0 + (0.4 * i).sin() * 10.0).collect();
        let trend: Vec<f64> = t.iter().map(|i| 1000.0 + 5.0 * i).collect();
        let dep: Vec<f64> = (0..n)
            .map(|i| {
                trend[i]
                    + 2.0 * ctrl[i]
                    + 1.5 * tv[i]
                    + 0.8 * search[i]
                    + 0.3 * news[i]
                    + (i as f64 * 1.7).sin() * 20.0
            })
            .collect();
        ScreenData {
            dep,
            days: (0..n as i64).map(|i| 16_800 + 7 * i).collect(),
            day_interval: 7,
            window: (4, n - 1),
            vars: vec![
                Variable {
                    name: "trend".into(),
                    role: Role::Prophet,
                    sign: Sign::Default,
                    values: trend,
                },
                Variable {
                    name: "ctrl".into(),
                    role: Role::Context,
                    sign: Sign::Default,
                    values: ctrl,
                },
                Variable {
                    name: "tv".into(),
                    role: Role::Paid,
                    sign: Sign::Positive,
                    values: tv.clone(),
                },
                Variable {
                    name: "search".into(),
                    role: Role::Paid,
                    sign: Sign::Positive,
                    values: search.clone(),
                },
                Variable {
                    name: "news".into(),
                    role: Role::Organic,
                    sign: Sign::Positive,
                    values: news,
                },
            ],
            spend: vec![tv, search],
        }
    }

    pub fn toy_prepared() -> Prepared {
        Prepared::new(toy(), ModelConfig::default(), vec![]).unwrap()
    }

    #[test]
    fn short_lift_studies_are_rejected() {
        use crate::calibration::{LiftStudy, Scope};
        let study = |start: i64, end: i64| LiftStudy {
            channels: vec![0],
            start_day: start,
            end_day: end,
            lift_abs: 100.0,
            scope: Scope::Immediate,
        };
        let row = 16_800 + 7 * 10; // a Monday row
        // Monday to Friday: one row, and it starts on that row
        let err = Prepared::new(toy(), ModelConfig::default(), vec![study(row, row + 4)]);
        assert!(err.is_err_and(|e| e.to_string().contains("at least two")));
        // starting mid-week takes the row before: two timestamps
        assert!(
            Prepared::new(toy(), ModelConfig::default(), vec![study(row - 3, row + 4)]).is_ok()
        );
        // two whole weeks
        assert!(Prepared::new(toy(), ModelConfig::default(), vec![study(row, row + 13)]).is_ok());
    }

    #[test]
    fn fit_runs_and_shares_sum_to_one() {
        let prep = Prepared::new(toy(), ModelConfig::default(), vec![]).unwrap();
        let h = Hyper {
            media: vec![
                MediaHyper {
                    theta: 0.3,
                    alpha: 1.5,
                    gamma: 0.6,
                    ..Default::default()
                };
                3
            ],
            lambda: prep.lambda_from_hp(0.1),
            train_size: 1.0,
        };
        let f = fit(&prep, &h).unwrap();
        assert!(f.nrmse > 0.0 && f.nrmse < 1.0);
        let s: f64 = f.effect_share.iter().sum();
        assert!((s - 1.0).abs() < 1e-12);
        assert!(f.coefs[2] >= 0.0 && f.coefs[3] >= 0.0);
        let perc: f64 = f.decomp.iter().map(|t| t.xdecomp_perc).sum();
        assert!((perc - 1.0).abs() < 1e-12);
    }
}

// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! The augmented synthetic control fit (augsynth's `single_augsynth`, as GeoLift
//! calls it: `scm = TRUE`, outcome model `"none"` or `"ridge"`, optional unit fixed
//! effects, no covariates).
//!
//! * **Fixed effects** (`fixedeff`): each unit's pre-period mean is removed before
//!   fitting and added back as its prediction (`demean_data`).
//! * **SCM weights**: least squares on the simplex ([`super::qp`]), on outcomes
//!   centred by the control units' mean in each period.
//! * **Ridge augmentation** (`progfunc = "ridge"`): the weights are corrected by a
//!   ridge regression of the treated mean's remaining imbalance on the controls,
//!   `w = w_scm + (X_c X_c' + lambda I)^-1 X_c (x_1 - X_c' w_scm)` (the push-through
//!   form of augsynth's `t(x_1 - t(X_c) w) (X_c'X_c + lambda I)^-1 X_c'`). Lambda is
//!   chosen by leave-one-period-out cross-validation over augsynth's grid, the
//!   largest lambda within one standard error of the smallest error.
//! * **Prediction**: the counterfactual of the treated mean in period t is
//!   `m_1 + sum_c w_c (Y_ct - m_c)`, where m are the unit means (zero without fixed
//!   effects); the ATT is the treated mean minus it.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::linalg::{chol_solve, cholesky, gram_rows, sd, sym_eigenvalues};
use super::qp::simplex_qp;
use crate::error::{GeoError, Result};

/// The outcome model that augments the synthetic control (augsynth's `progfunc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Progfunc {
    /// Synthetic control weights only.
    None,
    /// Ridge-augmented synthetic control (Ben-Michael, Feller and Rothstein 2021).
    Ridge,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AscmConfig {
    pub progfunc: Progfunc,
    /// Unit fixed effects (GeoLift's `fixed_effects`, default true).
    pub fixed_effects: bool,
    /// Ridge penalty; `None` chooses it by cross-validation.
    pub lambda: Option<f64>,
    pub lambda_min_ratio: f64,
    pub n_lambda: usize,
    /// Largest lambda within one SE of the smallest CV error (else the smallest).
    pub min_1se: bool,
    /// Consecutive periods held out per CV fold.
    pub holdout_length: usize,
}

impl Default for AscmConfig {
    fn default() -> Self {
        Self {
            progfunc: Progfunc::None,
            fixed_effects: true,
            lambda: None,
            lambda_min_ratio: 1e-8,
            n_lambda: 20,
            min_1se: true,
            holdout_length: 1,
        }
    }
}

/// A fitted augmented synthetic control.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ascm {
    /// Units (rows) in the fit, treated or not.
    pub n: usize,
    /// Periods the weights were fitted on.
    pub t0: usize,
    pub treated: Vec<bool>,
    /// Weights on the control units, in panel order (ridge weights may be negative).
    #[serde(with = "crate::synth::nf::vec")]
    pub weights: Vec<f64>,
    /// The synthetic control (simplex) part of the weights.
    #[serde(with = "crate::synth::nf::vec")]
    pub synw: Vec<f64>,
    /// Unit means removed by the fixed effects (zeros without them).
    #[serde(with = "crate::synth::nf::vec")]
    pub means: Vec<f64>,
    /// The ridge penalty used (`None` without ridge).
    pub lambda: Option<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub lambdas: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub lambda_errors: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub lambda_errors_se: Vec<f64>,
    /// `||X_0 w - x_1||` over the fitted periods.
    #[serde(with = "crate::synth::nf::f")]
    pub l2_imbalance: f64,
    /// The same over uniform weights' imbalance (0 perfect, 1 no better than uniform).
    #[serde(with = "crate::synth::nf::f")]
    pub scaled_l2_imbalance: f64,
    pub config: AscmConfig,
}

/// Rows of `x` (row-major, `n x t`) where `keep` is true.
fn rows(x: &[f64], t: usize, keep: impl Fn(usize) -> bool, n: usize) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 0..n {
        if keep(i) {
            out.extend_from_slice(&x[i * t..(i + 1) * t]);
        }
    }
    out
}

fn col_means(x: &[f64], rows: usize, t: usize) -> Vec<f64> {
    let mut m = vec![0.0; t];
    for r in 0..rows {
        for (j, v) in m.iter_mut().enumerate() {
            *v += x[r * t + j];
        }
    }
    for v in m.iter_mut() {
        *v /= rows as f64;
    }
    m
}

fn cross(x: &[f64], rows: usize, t: usize, v: &[f64]) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            x[r * t..(r + 1) * t]
                .iter()
                .zip(v)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

fn l2(x0: &[f64], n0: usize, t: usize, w: &[f64], x1: &[f64]) -> f64 {
    let mut s = 0.0;
    for j in 0..t {
        let mut p = 0.0;
        for a in 0..n0 {
            p += x0[a * t + j] * w[a];
        }
        let d = p - x1[j];
        s += d * d;
    }
    s.sqrt()
}

/// augsynth's lambda grid: `lambda_max * scaler^k`, k = 0..=n_lambda, with
/// `scaler = lambda_min_ratio^(1/n_lambda)` (R's `^`, with `x^2` as `x * x`).
pub fn lambda_grid(lambda_max: f64, lambda_min_ratio: f64, n_lambda: usize) -> Vec<f64> {
    let scaler = lambda_min_ratio.powf(1.0 / n_lambda as f64);
    (0..=n_lambda)
        .map(|k| {
            let p = match k {
                0 => 1.0,
                2 => scaler * scaler,
                _ => scaler.powf(k as f64),
            };
            lambda_max * p
        })
        .collect()
}

/// `w_scm + (G + lambda I)^-1 b`, with `b = X_c (x_1 - X_c' w_scm) = c - G w_scm`.
fn ridge_weights(g: &[f64], n0: usize, b: &[f64], lambda: f64) -> Result<Vec<f64>> {
    let mut a = g.to_vec();
    for i in 0..n0 {
        a[i * n0 + i] += lambda;
    }
    match cholesky(&a, n0) {
        Some(l) => Ok(chol_solve(&l, n0, b)),
        None => Err(GeoError::Invalid(
            "the ridge system is singular (lambda too small for these controls)".into(),
        )),
    }
}

impl Ascm {
    /// Fit on the pre-period matrix `x` (`n x t0`, row-major units by periods).
    pub fn fit(x: &[f64], n: usize, t0: usize, treated: &[bool], cfg: &AscmConfig) -> Result<Ascm> {
        if x.len() != n * t0 || treated.len() != n {
            return Err(GeoError::Shape(
                "the panel and the treatment flags differ".into(),
            ));
        }
        let n1 = treated.iter().filter(|&&b| b).count();
        let n0 = n - n1;
        if n1 == 0 || n0 == 0 {
            return Err(GeoError::Invalid(
                "a synthetic control needs treated and control units".into(),
            ));
        }
        if t0 < 2 {
            return Err(GeoError::Invalid(
                "a synthetic control needs 2+ pre-periods".into(),
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(GeoError::Invalid("the outcomes must be finite".into()));
        }
        // fixed effects: unit pre-period means
        let means: Vec<f64> = if cfg.fixed_effects {
            (0..n)
                .map(|i| x[i * t0..(i + 1) * t0].iter().sum::<f64>() / t0 as f64)
                .collect()
        } else {
            vec![0.0; n]
        };
        let xd: Vec<f64> = (0..n * t0).map(|k| x[k] - means[k / t0]).collect();
        // synth_data of the (demeaned) fit
        let fit_x0 = rows(&xd, t0, |i| !treated[i], n);
        let fit_x1 = col_means(&rows(&xd, t0, |i| treated[i], n), n1, t0);
        // centre by the control mean of each period
        let cm = col_means(&fit_x0, n0, t0);
        let xc: Vec<f64> = (0..n0 * t0).map(|k| fit_x0[k] - cm[k % t0]).collect();
        let x1: Vec<f64> = (0..t0).map(|j| fit_x1[j] - cm[j]).collect();
        let g = gram_rows(&xc, n0, t0);
        let c = cross(&xc, n0, t0, &x1);
        let synw = simplex_qp(&g, &c, n0, None);

        let mut lambda = None;
        let (mut lambdas, mut errs, mut errs_se) = (Vec::new(), Vec::new(), Vec::new());
        let mut weights = synw.clone();
        if cfg.progfunc == Progfunc::Ridge {
            let lam = match cfg.lambda {
                Some(l) => l,
                None => {
                    let lmax = lambda_max(&xc, n0, t0, &g);
                    lambdas = lambda_grid(lmax, cfg.lambda_min_ratio, cfg.n_lambda);
                    let (e, se) = cv_errors(&xc, n0, t0, &x1, &g, &c, &synw, &lambdas, cfg)?;
                    let l = choose_lambda(&lambdas, &e, &se, cfg.min_1se);
                    errs = e;
                    errs_se = se;
                    l
                }
            };
            let gw: Vec<f64> = cross(&g, n0, n0, &synw);
            let b: Vec<f64> = c.iter().zip(&gw).map(|(a, b)| a - b).collect();
            let rw = ridge_weights(&g, n0, &b, lam)?;
            weights = synw.iter().zip(&rw).map(|(a, b)| a + b).collect();
            lambda = Some(lam);
        }
        if synw.iter().chain(&weights).any(|w| !w.is_finite()) {
            return Err(GeoError::Invalid(
                "the synthetic control weights aren't finite (the control geos don't vary)".into(),
            ));
        }
        let l2_imbalance = l2(&fit_x0, n0, t0, &weights, &fit_x1);
        let uni = vec![1.0 / n0 as f64; n0];
        let unif = l2(&fit_x0, n0, t0, &uni, &fit_x1);
        let mut config = cfg.clone();
        config.lambda = lambda;
        Ok(Ascm {
            n,
            t0,
            treated: treated.to_vec(),
            weights,
            synw,
            means,
            lambda,
            lambdas,
            lambda_errors: errs,
            lambda_errors_se: errs_se,
            l2_imbalance,
            scaled_l2_imbalance: l2_imbalance / unif,
            config,
        })
    }

    /// The counterfactual of the treated mean in every period of `comb` (`n x tt`,
    /// the fitted periods first, as augsynth's `predict(att = FALSE)`).
    pub fn counterfactual(&self, comb: &[f64], tt: usize) -> Vec<f64> {
        let n = self.n;
        let n1 = self.treated.iter().filter(|&&b| b).count() as f64;
        let m1 = (0..n)
            .filter(|&i| self.treated[i])
            .map(|i| self.means[i])
            .sum::<f64>()
            / n1;
        let mut y0 = vec![m1; tt];
        let mut a = 0;
        for i in 0..n {
            if self.treated[i] {
                continue;
            }
            let w = self.weights[a];
            a += 1;
            let m = self.means[i];
            for (j, v) in y0.iter_mut().enumerate() {
                *v += (comb[i * tt + j] - m) * w;
            }
        }
        y0
    }

    /// The treated mean in every period of `comb`.
    pub fn treated_mean(&self, comb: &[f64], tt: usize) -> Vec<f64> {
        let n1 = self.treated.iter().filter(|&&b| b).count() as f64;
        let mut m = vec![0.0; tt];
        for i in 0..self.n {
            if self.treated[i] {
                for (j, v) in m.iter_mut().enumerate() {
                    *v += comb[i * tt + j];
                }
            }
        }
        m.iter().map(|v| v / n1).collect()
    }

    /// The ATT in every period: treated mean minus counterfactual.
    pub fn att(&self, comb: &[f64], tt: usize) -> Vec<f64> {
        let y0 = self.counterfactual(comb, tt);
        self.treated_mean(comb, tt)
            .iter()
            .zip(&y0)
            .map(|(a, b)| a - b)
            .collect()
    }
}

/// `svd(X_c)$d[1]^2`: the largest eigenvalue of the smaller Gram matrix.
fn lambda_max(xc: &[f64], n0: usize, t0: usize, g: &[f64]) -> f64 {
    let e = if n0 <= t0 {
        sym_eigenvalues(g, n0)
    } else {
        // X_c' X_c (t0 x t0)
        let mut xt = vec![0.0; t0 * n0];
        for a in 0..n0 {
            for j in 0..t0 {
                xt[j * n0 + a] = xc[a * t0 + j];
            }
        }
        sym_eigenvalues(&gram_rows(&xt, t0, n0), t0)
    };
    e.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// augsynth's `choose_lambda`.
pub fn choose_lambda(lambdas: &[f64], errors: &[f64], se: &[f64], min_1se: bool) -> f64 {
    let mut k = 0;
    for i in 1..errors.len() {
        if errors[i] < errors[k] {
            k = i;
        }
    }
    if !min_1se {
        return lambdas[k];
    }
    let bar = errors[k] + se[k];
    lambdas
        .iter()
        .zip(errors)
        .filter(|(_, e)| **e <= bar)
        .map(|(l, _)| *l)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The CV errors of augsynth's `get_lambda_errors`: for each run of
/// `holdout_length` periods (all but the last), refit the SCM weights without them,
/// add the ridge correction for each lambda, and score the held-out squared error.
#[allow(clippy::too_many_arguments)]
fn cv_errors(
    xc: &[f64],
    n0: usize,
    t0: usize,
    x1: &[f64],
    g: &[f64],
    c: &[f64],
    synw: &[f64],
    lambdas: &[f64],
    cfg: &AscmConfig,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let hl = cfg.holdout_length.max(1);
    if t0 <= hl {
        return Err(GeoError::Invalid(
            "too few pre-periods to cross-validate the ridge penalty".into(),
        ));
    }
    let folds = t0 - hl;
    let support: Vec<bool> = synw.iter().map(|&v| v > 0.0).collect();
    let nl = lambdas.len();
    let fold = |i: usize| -> Result<Vec<f64>> {
        let held: Vec<usize> = (i..i + hl).collect();
        let mut gi = g.to_vec();
        let mut ci = c.to_vec();
        for &t in &held {
            for a in 0..n0 {
                let xa = xc[a * t0 + t];
                ci[a] -= xa * x1[t];
                for b in 0..n0 {
                    gi[a * n0 + b] -= xa * xc[b * t0 + t];
                }
            }
        }
        let syn = simplex_qp(&gi, &ci, n0, Some(&support));
        let gw = cross(&gi, n0, n0, &syn);
        let b: Vec<f64> = ci.iter().zip(&gw).map(|(a, b)| a - b).collect();
        let mut out = Vec::with_capacity(nl);
        for &lam in lambdas {
            let rw = ridge_weights(&gi, n0, &b, lam)?;
            let mut err = 0.0;
            for &t in &held {
                let mut p = 0.0;
                for a in 0..n0 {
                    p += xc[a * t0 + t] * (syn[a] + rw[a]);
                }
                let e = x1[t] - p;
                err += e * e;
            }
            out.push(err);
        }
        Ok(out)
    };
    let per_fold: Vec<Vec<f64>> = (0..folds)
        .into_par_iter()
        .map(fold)
        .collect::<Result<Vec<_>>>()?;
    let mut mean = vec![0.0; nl];
    let mut se = vec![0.0; nl];
    for j in 0..nl {
        let col: Vec<f64> = per_fold.iter().map(|r| r[j]).collect();
        mean[j] = col.iter().sum::<f64>() / folds as f64;
        se[j] = sd(&col) / (folds as f64).sqrt();
    }
    Ok((mean, se))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::stream;
    use rand::Rng;

    /// 12 units x 60 periods: unit levels, a common trend, noise; unit 0 treated.
    fn panel(seed: u64) -> (Vec<f64>, usize, usize, Vec<bool>) {
        let (n, t) = (12, 60);
        let mut r = stream(seed, &[5]);
        let lv: Vec<f64> = (0..n).map(|_| 50.0 + 100.0 * r.random::<f64>()).collect();
        let x: Vec<f64> = (0..n * t)
            .map(|k| {
                let (i, j) = (k / t, k % t);
                lv[i] * (1.0 + 0.01 * j as f64) + 5.0 * (r.random::<f64>() - 0.5)
            })
            .collect();
        let mut tr = vec![false; n];
        tr[0] = true;
        (x, n, t, tr)
    }

    #[test]
    fn weights_sum_to_one_and_fit_better_than_uniform() {
        let (x, n, t, tr) = panel(1);
        for prog in [Progfunc::None, Progfunc::Ridge] {
            for fe in [true, false] {
                let cfg = AscmConfig {
                    progfunc: prog,
                    fixed_effects: fe,
                    ..Default::default()
                };
                let f = Ascm::fit(&x, n, t, &tr, &cfg).unwrap();
                let s: f64 = f.weights.iter().sum();
                assert!((s - 1.0).abs() < 1e-9, "{prog:?} {fe} {s}");
                assert!(f.scaled_l2_imbalance < 1.0);
                if prog == Progfunc::Ridge {
                    assert_eq!(f.lambdas.len(), 21);
                    assert!(f.lambda.is_some());
                }
            }
        }
    }

    #[test]
    fn ridge_reduces_imbalance() {
        let (x, n, t, tr) = panel(2);
        let none = Ascm::fit(&x, n, t, &tr, &AscmConfig::default()).unwrap();
        let ridge = Ascm::fit(
            &x,
            n,
            t,
            &tr,
            &AscmConfig {
                progfunc: Progfunc::Ridge,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(ridge.l2_imbalance <= none.l2_imbalance + 1e-9);
    }

    #[test]
    fn exact_copy_has_zero_att() {
        // the treated unit is the mean of controls 1 and 2: the ATT is 0 everywhere
        let (mut x, n, t, tr) = panel(3);
        for j in 0..t {
            x[j] = 0.5 * x[t + j] + 0.5 * x[2 * t + j];
        }
        let f = Ascm::fit(&x, n, t, &tr, &AscmConfig::default()).unwrap();
        let att = f.att(&x, t);
        assert!(att.iter().all(|v| v.abs() < 1e-8), "{att:?}");
    }

    #[test]
    fn lambda_grid_matches_augsynth() {
        let g = lambda_grid(1.0, 1e-8, 20);
        assert_eq!(g.len(), 21);
        assert!((g[20] - 1e-8).abs() < 1e-20);
        assert_eq!(g[0], 1.0);
    }
}

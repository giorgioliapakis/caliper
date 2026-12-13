// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Inference for the augmented synthetic control, as augsynth and GeoLift publish it.
//!
//! * **Conformal p-value** (Chernozhukov, Wuthrich and Zhu 2021; augsynth's
//!   `compute_permute_pval`): impose a null effect `h0` on the treated units' post
//!   periods, refit the weights on every period (pre and post), and compare the post
//!   residuals' test statistic with the same statistic over permuted residuals:
//!   random permutations of all periods (`iid`, `ns` of them) or every cyclic shift
//!   (`block`). The p-value is the share of permutations at least as extreme.
//! * **Pointwise conformal intervals** (augsynth's `conformal_inf`): each post
//!   period in turn is added to the fit and its interval is the nulls on a 50-point
//!   grid (plus 0) that the test doesn't reject.
//! * **GeoLift's interval for the average effect** (`ConfIntervals`): the conformal
//!   test inverted over a 250-point grid of constant effects (plus 0), from the mean
//!   ATT minus 6 RMS to plus 6 RMS; jackknife+ if no grid point is accepted.
//! * **Jackknife+ over time** (augsynth's `time_jackknife_plus`): refit without each
//!   pre period, add the held-out error to each post prediction, and take quantiles.
//!
//! The iid permutations use Caliper's ChaCha8 streams, not R's Mersenne Twister, so
//! iid p-values match augsynth in distribution; block p-values match exactly.

use rand::seq::SliceRandom;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::ascm::{Ascm, AscmConfig};
use super::linalg::quantile7;
use crate::error::{GeoError, Result};
use crate::rng::stream;

/// The test statistic over post-period residuals (GeoLift's `type_of_test`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Statistic {
    /// Two-sided: `sum(abs(x))` (GeoLift's "Total").
    Total,
    /// One-sided against negative effects: `sum(x)`.
    Positive,
    /// One-sided against positive effects: `-sum(x)`.
    Negative,
    /// augsynth's default: `(sum(|x|^q) / sqrt(len))^(1/q)`.
    Lq(f64),
}

impl Statistic {
    pub fn eval(&self, x: &[f64]) -> f64 {
        match *self {
            Statistic::Total => x.iter().map(|v| v.abs()).sum(),
            Statistic::Positive => x.iter().sum(),
            Statistic::Negative => -x.iter().sum::<f64>(),
            Statistic::Lq(q) => (x.iter().map(|v| v.abs().powf(q)).sum::<f64>()
                / (x.len() as f64).sqrt())
            .powf(1.0 / q),
        }
    }
}

/// How the residuals are permuted.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "type")]
pub enum Permutation {
    /// `ns` random permutations of every period (augsynth and GeoLift's default, 1000).
    Iid { ns: usize },
    /// Every cyclic shift of the periods (deterministic).
    Block,
}

/// Where the random permutations of one p-value come from: Caliper's stream for
/// `seed` and `tags` (so parallel grids are reproducible).
#[derive(Clone, Debug, PartialEq)]
pub struct Draws {
    pub seed: u64,
    pub tags: Vec<u64>,
}

impl Draws {
    pub fn with(&self, tag: u64) -> Draws {
        let mut tags = self.tags.clone();
        tags.push(tag);
        Draws {
            seed: self.seed,
            tags,
        }
    }
}

const STREAM_SYNTH: u64 = 0x5_c0_f0;

/// The residuals of augsynth's `compute_permute_test_stats`: `comb` (`n x tt`) with
/// `h0` (one value per post period, `post_len` of them) taken from the treated
/// units' last `post_len` periods, refitted on all `tt` periods with `cfg` (the
/// original fit's lambda), then the ATT in every period.
pub fn null_residuals(
    comb: &[f64],
    n: usize,
    tt: usize,
    treated: &[bool],
    post_len: usize,
    h0: &[f64],
    cfg: &AscmConfig,
) -> Result<Vec<f64>> {
    let t0 = tt - post_len;
    let mut x = comb.to_vec();
    for i in 0..n {
        if treated[i] {
            for (k, j) in (t0..tt).enumerate() {
                x[i * tt + j] -= h0[if h0.len() == 1 { 0 } else { k }];
            }
        }
    }
    let fit = Ascm::fit(&x, n, tt, treated, cfg)?;
    Ok(fit.att(&x, tt))
}

/// The conformal p-value of the residuals: share of permuted statistics at least
/// as large as the observed one.
pub fn permutation_pvalue(
    resid: &[f64],
    post_len: usize,
    perm: Permutation,
    stat: Statistic,
    draws: &Draws,
) -> f64 {
    let tt = resid.len();
    if resid.iter().any(|r| !r.is_finite()) {
        return f64::NAN; // no test from non-finite residuals (not a p-value of 0)
    }
    let t0 = tt - post_len;
    let obs = stat.eval(&resid[t0..]);
    match perm {
        Permutation::Block => {
            let mut hits = 0usize;
            let mut buf = vec![0.0; post_len];
            for j in 0..tt {
                // augsynth: reorder <- resids[(0:tpost - 1 + j) %% tpost + 1], j = 1..tpost
                for (k, b) in buf.iter_mut().enumerate() {
                    *b = resid[(t0 + k + j) % tt];
                }
                if obs <= stat.eval(&buf) {
                    hits += 1;
                }
            }
            hits as f64 / tt as f64
        }
        Permutation::Iid { ns } => {
            let mut rng = stream(draws.seed, &[&[STREAM_SYNTH][..], &draws.tags].concat());
            let mut v = resid.to_vec();
            let mut hits = 0usize;
            for _ in 0..ns {
                let (chosen, _) = v.partial_shuffle(&mut rng, post_len);
                if obs <= stat.eval(chosen) {
                    hits += 1;
                }
            }
            hits as f64 / ns as f64
        }
    }
}

/// augsynth's `compute_permute_pval`.
#[allow(clippy::too_many_arguments)]
pub fn permute_pvalue(
    comb: &[f64],
    n: usize,
    tt: usize,
    treated: &[bool],
    post_len: usize,
    h0: &[f64],
    cfg: &AscmConfig,
    perm: Permutation,
    stat: Statistic,
    draws: &Draws,
) -> Result<f64> {
    let r = null_residuals(comb, n, tt, treated, post_len, h0, cfg)?;
    Ok(permutation_pvalue(&r, post_len, perm, stat, draws))
}

/// R's `seq(from, to, length.out = len)`.
pub fn r_seq(from: f64, to: f64, len: usize) -> Vec<f64> {
    match len {
        0 => vec![],
        1 => vec![from],
        2 => vec![from, to],
        _ => {
            if from == to {
                return vec![from; len];
            }
            let n1 = (len - 1) as f64;
            let by = (to - from) / n1;
            let mut out = Vec::with_capacity(len);
            out.push(from);
            for k in 1..len - 1 {
                out.push(from + k as f64 * by);
            }
            out.push(to);
            out
        }
    }
}

/// p-values of constant nulls `grid` on the post periods of `comb`.
#[allow(clippy::too_many_arguments)]
fn grid_pvalues(
    comb: &[f64],
    n: usize,
    tt: usize,
    treated: &[bool],
    post_len: usize,
    grid: &[f64],
    cfg: &AscmConfig,
    perm: Permutation,
    stat: Statistic,
    draws: &Draws,
) -> Result<Vec<f64>> {
    grid.par_iter()
        .enumerate()
        .map(|(g, &h)| {
            permute_pvalue(
                comb,
                n,
                tt,
                treated,
                post_len,
                &[h],
                cfg,
                perm,
                stat,
                &draws.with(g as u64),
            )
        })
        .collect()
}

fn accepted_range(grid: &[f64], ps: &[f64], alpha: f64) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (g, p) in grid.iter().zip(ps) {
        if *p >= alpha {
            lo = lo.min(*g);
            hi = hi.max(*g);
        }
    }
    (lo, hi)
}

/// What [`conformal_inf`] returns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Conformal {
    /// The ATT in every period (pre then post).
    #[serde(with = "crate::synth::nf::vec")]
    pub att: Vec<f64>,
    /// Pointwise interval bounds and p-values for the post periods (`inf` bounds when
    /// no grid point is accepted, as in R).
    #[serde(with = "crate::synth::nf::vec")]
    pub lower: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub upper: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub p_values: Vec<f64>,
    /// p-value of no effect in any post period.
    #[serde(with = "crate::synth::nf::f")]
    pub p_value: f64,
}

/// augsynth's `conformal_inf` for a fit on `comb[.., ..t0]` (`n x tt`): pointwise
/// intervals on a `grid_size`-point grid (augsynth's 50) and the joint null p-value.
/// `pointwise = false` skips the intervals (their p-values come with them).
#[allow(clippy::too_many_arguments)]
pub fn conformal_inf(
    fit: &Ascm,
    comb: &[f64],
    tt: usize,
    alpha: f64,
    perm: Permutation,
    stat: Statistic,
    grid_size: usize,
    pointwise: bool,
    draws: &Draws,
) -> Result<Conformal> {
    let (n, t0) = (fit.n, fit.t0);
    let tpost = tt - t0;
    let att = fit.att(comb, tt);
    let post = &att[t0..];
    let post_sd = (post.iter().map(|v| v * v).sum::<f64>() / tpost as f64).sqrt();
    let cfg = &fit.config;
    let (mut lower, mut upper, mut pvals) = (vec![], vec![], vec![]);
    if pointwise {
        for j in 0..tpost {
            // fit with post period j as one more pre period, at the end
            let w = t0 + 1;
            let mut x = vec![0.0; n * w];
            for i in 0..n {
                x[i * w..i * w + t0].copy_from_slice(&comb[i * tt..i * tt + t0]);
                x[i * w + t0] = comb[i * tt + t0 + j];
            }
            let mut grid = r_seq(post[j] - 2.0 * post_sd, post[j] + 2.0 * post_sd, grid_size);
            grid.push(0.0);
            let ps = grid_pvalues(
                &x,
                n,
                w,
                &fit.treated,
                1,
                &grid,
                cfg,
                perm,
                stat,
                &draws.with(1000 + j as u64),
            )?;
            let (lo, hi) = accepted_range(&grid, &ps, alpha);
            lower.push(lo);
            upper.push(hi);
            pvals.push(*ps.last().unwrap());
        }
    }
    let p_value = permute_pvalue(
        comb,
        n,
        tt,
        &fit.treated,
        tpost,
        &[0.0],
        cfg,
        perm,
        stat,
        &draws.with(1),
    )?;
    Ok(Conformal {
        att,
        lower,
        upper,
        p_values: pvals,
        p_value,
    })
}

/// What GeoLift's `ConfIntervals` returns: the interval for the average ATT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AverageInterval {
    #[serde(with = "crate::synth::nf::f")]
    pub lower: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub upper: f64,
    /// "conformal", or "jackknife+" (requested, or the fallback when the conformal
    /// grid accepts nothing).
    pub method: String,
    /// The conformal grid and its p-values (empty for jackknife+).
    #[serde(with = "crate::synth::nf::vec")]
    pub grid: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub p_values: Vec<f64>,
}

/// GeoLift's `ConfIntervals` with `method = "conformal"`: invert the test over a
/// constant effect on `c(0, seq(mean - 6 rms, mean + 6 rms, length.out = grid_size))`.
#[allow(clippy::too_many_arguments)]
pub fn average_interval(
    fit: &Ascm,
    comb: &[f64],
    tt: usize,
    alpha: f64,
    perm: Permutation,
    stat: Statistic,
    grid_size: usize,
    draws: &Draws,
) -> Result<AverageInterval> {
    let t0 = fit.t0;
    let tpost = tt - t0;
    let att = fit.att(comb, tt);
    let post = &att[t0..];
    let mean = post.iter().sum::<f64>() / tpost as f64;
    let post_sd = (post.iter().map(|v| v * v).sum::<f64>() / tpost as f64).sqrt();
    let mut grid = vec![0.0];
    grid.extend(r_seq(mean - 6.0 * post_sd, mean + 6.0 * post_sd, grid_size));
    let ps = grid_pvalues(
        comb,
        fit.n,
        tt,
        &fit.treated,
        tpost,
        &grid,
        &fit.config,
        perm,
        stat,
        &draws.with(2),
    )?;
    let (lo, hi) = accepted_range(&grid, &ps, alpha);
    if lo == f64::INFINITY || hi == f64::NEG_INFINITY {
        let j = jackknife_plus(fit, comb, tt, alpha)?;
        return Ok(AverageInterval {
            lower: j.average_lower,
            upper: j.average_upper,
            method: "jackknife+".into(),
            grid,
            p_values: ps,
        });
    }
    Ok(AverageInterval {
        lower: lo,
        upper: hi,
        method: "conformal".into(),
        grid,
        p_values: ps,
    })
}

/// What [`jackknife_plus`] returns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JackknifePlus {
    /// Bounds on the ATT for each post period, then their average.
    #[serde(with = "crate::synth::nf::vec")]
    pub lower: Vec<f64>,
    #[serde(with = "crate::synth::nf::vec")]
    pub upper: Vec<f64>,
    #[serde(with = "crate::synth::nf::f")]
    pub average_lower: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub average_upper: f64,
    /// Each pre period's held-out error.
    #[serde(with = "crate::synth::nf::vec")]
    pub held_out_errors: Vec<f64>,
}

/// augsynth's `time_jackknife_plus` (not the conservative variant).
pub fn jackknife_plus(fit: &Ascm, comb: &[f64], tt: usize, alpha: f64) -> Result<JackknifePlus> {
    check_alpha(alpha)?;
    jackknife_at(fit, comb, tt, alpha / 2.0, 1.0 - alpha / 2.0)
}

/// jackknife+ for a one-sided test at level `1 - alpha`: each bound is a quantile at
/// `alpha` (or `1 - alpha`), not `alpha / 2`, so each is a one-sided bound at the test's
/// level and any `0 < alpha < 1` is valid. Only the bound on the tested side is
/// meant to be read; for `alpha > 0.5` the two cross.
pub fn jackknife_plus_one_sided(
    fit: &Ascm,
    comb: &[f64],
    tt: usize,
    alpha: f64,
) -> Result<JackknifePlus> {
    check_alpha(alpha)?;
    jackknife_at(fit, comb, tt, alpha, 1.0 - alpha)
}

fn check_alpha(alpha: f64) -> Result<()> {
    if !(alpha.is_finite() && 0.0 < alpha && alpha < 1.0) {
        return Err(GeoError::Invalid("alpha should be between 0 and 1".into()));
    }
    Ok(())
}

fn jackknife_at(
    fit: &Ascm,
    comb: &[f64],
    tt: usize,
    q_lo: f64,
    q_hi: f64,
) -> Result<JackknifePlus> {
    let (n, t0) = (fit.n, fit.t0);
    let tpost = tt - t0;
    let tm = fit.treated_mean(comb, tt);
    let rows: Vec<(f64, Vec<f64>)> = (0..t0)
        .into_par_iter()
        .map(|d| -> Result<(f64, Vec<f64>)> {
            // pre periods without d, then d, then the post periods
            let mut order: Vec<usize> = (0..t0).filter(|&j| j != d).collect();
            order.push(d);
            order.extend(t0..tt);
            let mut re = vec![0.0; n * tt];
            for i in 0..n {
                for (k, &j) in order.iter().enumerate() {
                    re[i * tt + k] = comb[i * tt + j];
                }
            }
            let mut x = vec![0.0; n * (t0 - 1)];
            for i in 0..n {
                x[i * (t0 - 1)..(i + 1) * (t0 - 1)].copy_from_slice(&re[i * tt..i * tt + t0 - 1]);
            }
            let f = Ascm::fit(&x, n, t0 - 1, &fit.treated, &fit.config)?;
            let y0 = f.counterfactual(&re, tt);
            let mut est: Vec<f64> = y0[t0..].to_vec();
            est.push(est.iter().sum::<f64>() / tpost as f64);
            Ok((tm[d] - y0[t0 - 1], est))
        })
        .collect::<Result<Vec<_>>>()?;
    let errs: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let mut ub0 = Vec::with_capacity(tpost + 1);
    let mut lb0 = Vec::with_capacity(tpost + 1);
    for k in 0..=tpost {
        let plus: Vec<f64> = rows.iter().map(|(e, est)| est[k] + e.abs()).collect();
        let minus: Vec<f64> = rows.iter().map(|(e, est)| est[k] - e.abs()).collect();
        lb0.push(quantile7(&minus, q_lo));
        ub0.push(quantile7(&plus, q_hi));
    }
    // shift back to the ATT scale: y1 - bounds of the counterfactual
    let mut y1: Vec<f64> = tm[t0..].to_vec();
    y1.push(y1.iter().sum::<f64>() / tpost as f64);
    let lower: Vec<f64> = (0..=tpost).map(|k| y1[k] - ub0[k]).collect();
    let upper: Vec<f64> = (0..=tpost).map(|k| y1[k] - lb0[k]).collect();
    Ok(JackknifePlus {
        average_lower: lower[tpost],
        average_upper: upper[tpost],
        lower: lower[..tpost].to_vec(),
        upper: upper[..tpost].to_vec(),
        held_out_errors: errs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ascm::Progfunc;
    use rand::Rng;

    fn panel(seed: u64, effect: f64) -> (Vec<f64>, usize, usize, usize, Vec<bool>) {
        let (n, t, t0) = (15, 80, 65);
        let mut r = stream(seed, &[8]);
        let lv: Vec<f64> = (0..n).map(|_| 100.0 + 50.0 * r.random::<f64>()).collect();
        let mut x: Vec<f64> = (0..n * t)
            .map(|k| lv[k / t] + 10.0 * (r.random::<f64>() - 0.5))
            .collect();
        let mut tr = vec![false; n];
        tr[0] = true;
        tr[1] = true;
        for i in 0..2 {
            for j in t0..t {
                x[i * t + j] += effect;
            }
        }
        (x, n, t, t0, tr)
    }

    fn fit(x: &[f64], n: usize, t: usize, t0: usize, tr: &[bool], p: Progfunc) -> Ascm {
        let mut pre = vec![0.0; n * t0];
        for i in 0..n {
            pre[i * t0..(i + 1) * t0].copy_from_slice(&x[i * t..i * t + t0]);
        }
        Ascm::fit(
            &pre,
            n,
            t0,
            tr,
            &AscmConfig {
                progfunc: p,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn block_pvalues_are_multiples_of_one_over_t() {
        let (x, n, t, t0, tr) = panel(1, 0.0);
        let f = fit(&x, n, t, t0, &tr, Progfunc::None);
        let d = Draws {
            seed: 1,
            tags: vec![],
        };
        let p = permute_pvalue(
            &x,
            n,
            t,
            &tr,
            t - t0,
            &[0.0],
            &f.config,
            Permutation::Block,
            Statistic::Total,
            &d,
        )
        .unwrap();
        assert!(((p * t as f64) - (p * t as f64).round()).abs() < 1e-9);
        assert!(p >= 1.0 / t as f64);
    }

    #[test]
    fn a_big_effect_is_detected_and_covered() {
        let (x, n, t, t0, tr) = panel(2, 20.0);
        for p in [Progfunc::None, Progfunc::Ridge] {
            let f = fit(&x, n, t, t0, &tr, p);
            let d = Draws {
                seed: 7,
                tags: vec![],
            };
            let c = conformal_inf(
                &f,
                &x,
                t,
                0.1,
                Permutation::Iid { ns: 1000 },
                Statistic::Total,
                50,
                false,
                &d,
            )
            .unwrap();
            assert!(c.p_value < 0.05, "{p:?} {}", c.p_value);
            let ci = average_interval(
                &f,
                &x,
                t,
                0.1,
                Permutation::Iid { ns: 1000 },
                Statistic::Total,
                250,
                &d,
            )
            .unwrap();
            assert!(
                ci.lower < 20.0 && 20.0 < ci.upper && ci.lower > 0.0,
                "{ci:?}"
            );
            let j = jackknife_plus(&f, &x, t, 0.1).unwrap();
            assert!(j.average_lower < j.average_upper);
        }
    }

    #[test]
    fn iid_pvalues_are_reproducible() {
        let (x, n, t, t0, tr) = panel(3, 0.0);
        let f = fit(&x, n, t, t0, &tr, Progfunc::None);
        let d = Draws {
            seed: 9,
            tags: vec![1, 2],
        };
        let a = permute_pvalue(
            &x,
            n,
            t,
            &tr,
            t - t0,
            &[0.0],
            &f.config,
            Permutation::Iid { ns: 500 },
            Statistic::Total,
            &d,
        )
        .unwrap();
        let b = permute_pvalue(
            &x,
            n,
            t,
            &tr,
            t - t0,
            &[0.0],
            &f.config,
            Permutation::Iid { ns: 500 },
            Statistic::Total,
            &d,
        )
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn jackknife_rejects_alphas_outside_zero_one() {
        let (x, n, t, t0, tr) = panel(3, 0.0);
        let f = fit(&x, n, t, t0, &tr, Progfunc::None);
        for a in [-0.1, 0.0, 1.0, f64::NAN, f64::INFINITY] {
            assert!(jackknife_plus(&f, &x, t, a).is_err(), "alpha {a}");
        }
        assert!(jackknife_plus(&f, &x, t, 0.1).is_ok());
    }

    #[test]
    fn one_sided_jackknife_is_two_sided_at_twice_alpha() {
        let (x, n, t, t0, tr) = panel(3, 0.0);
        let f = fit(&x, n, t, t0, &tr, Progfunc::None);
        let a = jackknife_plus_one_sided(&f, &x, t, 0.1).unwrap();
        let b = jackknife_plus(&f, &x, t, 0.2).unwrap();
        assert_eq!(a, b);
        // valid where 2 alpha isn't: the bounds cross, each still a one-sided bound
        let c = jackknife_plus_one_sided(&f, &x, t, 0.6).unwrap();
        let d = jackknife_plus_one_sided(&f, &x, t, 0.4).unwrap();
        assert!(c.average_lower.is_finite() && c.average_upper.is_finite());
        assert!(c.average_lower >= d.average_lower && c.average_upper <= d.average_upper);
    }

    #[test]
    fn seq_matches_r() {
        let s = r_seq(-1.0, 1.0, 5);
        assert_eq!(s, vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
    }
}

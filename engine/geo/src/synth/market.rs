// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! GeoLift's power analysis and market selection (GeoLift 2.7.5
//! `R/pre_test_power.R`: `MarketSelection`, `stochastic_market_selector`,
//! `pvalueCalc`, `run_simulations`, `GeoLiftPower`, `GeoLiftMarketSelection`).
//!
//! **Candidates.** Each location with its `N - 1` most correlated locations (Pearson
//! correlation of the outcome series, GeoLift's `MarketCorrelations`), as sorted
//! sets, duplicates dropped; optionally a random pick from each pair of ranks.
//!
//! **Simulation.** For each candidate, test duration, effect size and look-back
//! window: the candidate's outcome in the window is multiplied by `1 + effect`, the
//! augmented synthetic control is fitted on the periods before it, and the
//! conformal p-value of no effect is recorded with the fit's scaled L2 imbalance,
//! detected lift and the investment `cpic x treated outcome x effect`.
//!
//! **Ranking.** Power is the share of look-back windows with p < alpha. For each
//! candidate and duration the MDE is the effect closest to zero with power above
//! 0.8 (the negative one when it is closer). Candidates are ranked by the mean of
//! three dense ranks: |MDE|, power, and |detected lift - MDE| rounded to 3 places;
//! then filtered by budget and holdout share and re-ranked.
//!
//! Location names sort by bytes (R in the C locale, as the oracle runs it).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::ascm::{Ascm, AscmConfig};
use super::inference::{Draws, Permutation, Statistic, permute_pvalue};
use super::linalg::{r_round, sd};
use crate::error::{GeoError, Result};
use crate::rng::stream;

/// A panel of locations by periods, in data order.
#[derive(Clone, Copy, Debug)]
pub struct Markets<'a> {
    /// Row-major `n x t` outcomes.
    pub y: &'a [f64],
    pub n: usize,
    pub t: usize,
    /// Location names (GeoLift lower-cases them; the caller passes them lower-cased).
    pub names: &'a [String],
}

impl Markets<'_> {
    fn check(&self) -> Result<()> {
        if self.y.len() != self.n * self.t || self.names.len() != self.n {
            return Err(GeoError::Shape("outcomes, periods and names differ".into()));
        }
        if self.y.iter().any(|v| !v.is_finite()) {
            return Err(GeoError::Invalid("the outcomes must be finite".into()));
        }
        Ok(())
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.y[i * self.t..(i + 1) * self.t]
    }
}

/// Pearson correlation, NaN when either series is constant.
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (x - ma, y - mb);
        sab += dx * dy;
        saa += dx * dx;
        sbb += dy * dy;
    }
    if saa == 0.0 || sbb == 0.0 {
        return f64::NAN;
    }
    (sab / (saa.sqrt() * sbb.sqrt())).clamp(-1.0, 1.0)
}

/// GeoLift's `MarketCorrelations` (and `MarketSelection` with `dtw = 0`) on the
/// locations in `keep`: one row per location, sorted by name, holding the
/// location and then the others by falling correlation (ties in data order, NaN
/// last). GeoLift drops the first of the ranking, assuming it is the location itself;
/// here the location is left out by index, so a perfectly correlated twin can't take
/// its place and put the location in its own row twice.
pub fn similarity_matrix(m: &Markets, keep: &[bool]) -> Vec<Vec<usize>> {
    let ids: Vec<usize> = (0..m.n).filter(|&i| keep[i]).collect();
    let mut var1 = ids.clone();
    var1.sort_by(|&a, &b| m.names[a].as_bytes().cmp(m.names[b].as_bytes()));
    var1.iter()
        .map(|&a| {
            let mut others: Vec<(usize, f64)> = ids
                .iter()
                .filter(|&&b| b != a)
                .map(|&b| (b, pearson(m.row(a), m.row(b))))
                .collect();
            // dplyr::arrange(-correlation): descending, stable, NA last
            others.sort_by(|x, y| match (x.1.is_nan(), y.1.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                _ => y.1.partial_cmp(&x.1).unwrap(),
            });
            let mut row = vec![a];
            row.extend(others.iter().map(|o| o.0));
            row
        })
        .collect()
}

fn sort_by_name(set: &mut [usize], names: &[String]) {
    set.sort_by(|&a, &b| names[a].as_bytes().cmp(names[b].as_bytes()));
}

/// GeoLift's `stochastic_market_selector`: deterministic (the first `size` columns)
/// or random (one of each pair of columns). Rows are sorted sets, duplicates dropped.
pub fn candidate_sets(
    sim: &[Vec<usize>],
    size: usize,
    names: &[String],
    stochastic: bool,
    seed: u64,
) -> Result<Vec<Vec<usize>>> {
    let ncol = sim.first().map_or(0, |r| r.len());
    let mut rows: Vec<Vec<usize>> = Vec::with_capacity(sim.len());
    if !stochastic {
        if size > ncol {
            return Err(GeoError::Invalid(format!(
                "{size} test markets but only {ncol} locations after exclusions"
            )));
        }
        for r in sim {
            let mut s = r[..size].to_vec();
            sort_by_name(&mut s, names);
            rows.push(s);
        }
    } else {
        if size as f64 > 0.5 * ncol as f64 {
            return Err(GeoError::Invalid(format!(
                "treatment size ({size}) should be <= half the number of units: {ncol}"
            )));
        }
        // one draw per pair of columns, shared by every row (as R's column binds)
        let mut rng = stream(seed, &[0x6e0_1f7, size as u64]);
        let mut cols = Vec::new();
        let mut i = 0;
        while i / 2 < size {
            let pick: usize = rand::Rng::random_range(&mut rng, 0..2);
            cols.push(i + pick);
            i += 2;
        }
        for r in sim {
            let mut s: Vec<usize> = cols.iter().map(|&c| r[c]).collect();
            sort_by_name(&mut s, names);
            rows.push(s);
        }
    }
    let mut out: Vec<Vec<usize>> = Vec::new();
    for r in rows {
        if r.windows(2).any(|w| w[0] == w[1]) {
            return Err(GeoError::Invalid(
                "a candidate test group repeats a location".into(),
            ));
        }
        if !out.contains(&r) {
            out.push(r);
        }
    }
    Ok(out)
}

/// One simulated test (GeoLift's `pvalueCalc`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerSim {
    pub locations: Vec<usize>,
    pub location: String,
    #[serde(with = "crate::synth::nf::f")]
    pub pvalue: f64,
    pub duration: usize,
    #[serde(with = "crate::synth::nf::f")]
    pub effect_size: f64,
    /// 1-based, as GeoLift reports it.
    pub treatment_start: usize,
    #[serde(with = "crate::synth::nf::f")]
    pub investment: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub scaled_l2_imbalance: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub att_estimator: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub detected_lift: f64,
}

/// Settings shared by [`power_simulations`], [`geolift_power`] and
/// [`market_selection`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PowerConfig {
    pub treatment_periods: Vec<usize>,
    pub effect_sizes: Vec<f64>,
    pub lookback_window: usize,
    pub cpic: f64,
    pub alpha: f64,
    pub normalize: bool,
    pub ascm: AscmConfig,
    /// "two_sided" or "one_sided" (the alternative follows the effect's sign).
    pub one_sided: bool,
    pub permutation: Permutation,
    pub seed: u64,
}

impl Default for PowerConfig {
    fn default() -> Self {
        Self {
            treatment_periods: vec![],
            effect_sizes: (0..=8).map(|k| -0.2 + 0.05 * k as f64).collect(),
            lookback_window: 1,
            cpic: 1.0,
            alpha: 0.1,
            normalize: false,
            ascm: AscmConfig::default(),
            one_sided: false,
            permutation: Permutation::Iid { ns: 1000 },
            seed: 0,
        }
    }
}

fn join_names(set: &[usize], names: &[String]) -> String {
    let mut v: Vec<&str> = set.iter().map(|&i| names[i].as_str()).collect();
    v.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    v.join(", ")
}

/// GeoLift's `pvalueCalc` for one test: the last `tp` periods ending `sim - 1`
/// periods before the data's end.
#[allow(clippy::too_many_arguments)]
pub fn pvalue_calc(
    m: &Markets,
    sim: usize,
    tp: usize,
    es: f64,
    locations: &[usize],
    cfg: &PowerConfig,
    draws: &Draws,
) -> Result<PowerSim> {
    let t = m.t;
    if tp + sim > t || sim == 0 {
        return Err(GeoError::Invalid(
            "the test window doesn't fit in the data".into(),
        ));
    }
    let t0 = t - tp - sim + 1; // 0-based treatment start
    let end = t0 + tp;
    let n = m.n;
    let factor = if cfg.normalize { sd(m.y) } else { 1.0 };
    let mut treated = vec![false; n];
    for &i in locations {
        treated[i] = true;
    }
    let mut comb = vec![0.0; n * end];
    let mut invest_y = 0.0;
    for i in 0..n {
        for j in 0..end {
            let y = m.y[i * t + j] / factor;
            let v = if treated[i] && j >= t0 {
                invest_y += y;
                y * (1.0 + es)
            } else {
                y
            };
            comb[i * end + j] = v;
        }
    }
    let mut pre = vec![0.0; n * t0];
    for i in 0..n {
        pre[i * t0..(i + 1) * t0].copy_from_slice(&comb[i * end..i * end + t0]);
    }
    let fit = Ascm::fit(&pre, n, t0, &treated, &cfg.ascm)?;
    let n1 = locations.len() as f64;
    let ave_treat: f64 = (0..n)
        .filter(|&i| treated[i])
        .map(|i| comb[i * end + t0..(i + 1) * end].iter().sum::<f64>())
        .sum::<f64>()
        / n1;
    let y0 = fit.counterfactual(&comb, end);
    let pred: f64 = y0[t0..end].iter().sum();
    let inc = ave_treat - pred;
    let stat = if !cfg.one_sided {
        Statistic::Total
    } else if es > 0.0 {
        Statistic::Positive
    } else {
        Statistic::Negative
    };
    let pvalue = permute_pvalue(
        &comb,
        n,
        end,
        &treated,
        tp,
        &[0.0],
        &fit.config,
        cfg.permutation,
        stat,
        draws,
    )?;
    Ok(PowerSim {
        locations: locations.to_vec(),
        location: join_names(locations, m.names),
        pvalue,
        duration: tp,
        effect_size: es,
        treatment_start: t0 + 1,
        investment: cfg.cpic * invest_y * es,
        scaled_l2_imbalance: fit.scaled_l2_imbalance,
        att_estimator: inc / tp as f64,
        detected_lift: inc / pred,
    })
}

/// GeoLift's `run_simulations` over candidate sets: every effect size, duration and
/// look-back window, in R's `expand.grid` order (effect size fastest).
pub fn power_simulations(
    m: &Markets,
    combos: &[Vec<usize>],
    cfg: &PowerConfig,
    tag: u64,
) -> Result<Vec<PowerSim>> {
    m.check()?;
    let lb = cfg.lookback_window.max(1);
    let mut grid = Vec::new();
    for (c, _) in combos.iter().enumerate() {
        for sim in 1..=lb {
            for (d, &tp) in cfg.treatment_periods.iter().enumerate() {
                for (e, &es) in cfg.effect_sizes.iter().enumerate() {
                    grid.push((c, sim, d, tp, e, es));
                }
            }
        }
    }
    grid.par_iter()
        .map(|&(c, sim, d, tp, e, es)| {
            let draws = Draws {
                seed: cfg.seed,
                tags: vec![tag, c as u64, sim as u64, d as u64, e as u64],
            };
            pvalue_calc(m, sim, tp, es, &combos[c], cfg, &draws)
        })
        .collect()
}

/// A row of GeoLift's power curves (`PowerCurves`): one candidate, duration and
/// effect size, over the look-back windows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerRow {
    pub locations: Vec<usize>,
    pub location: String,
    pub duration: usize,
    #[serde(with = "crate::synth::nf::f")]
    pub effect_size: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub power: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub avg_scaled_l2_imbalance: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub investment: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub avg_att: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub avg_detected_lift: f64,
}

/// Steps 1-3 of `GeoLiftMarketSelection` (also `GeoLiftPower`'s power): significance
/// at `alpha`, means over look-back windows, grouped and sorted by location, duration
/// and effect size.
pub fn summarise(sims: &[PowerSim], alpha: f64) -> Vec<PowerRow> {
    let mut keys: Vec<(String, usize, f64)> = Vec::new();
    for s in sims {
        let k = (s.location.clone(), s.duration, s.effect_size);
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys.sort_by(|a, b| {
        a.0.as_bytes()
            .cmp(b.0.as_bytes())
            .then(a.1.cmp(&b.1))
            .then(a.2.partial_cmp(&b.2).unwrap())
    });
    keys.into_iter()
        .map(|(loc, dur, es)| {
            let g: Vec<&PowerSim> = sims
                .iter()
                .filter(|s| s.location == loc && s.duration == dur && s.effect_size == es)
                .collect();
            let k = g.len() as f64;
            let mean = |f: &dyn Fn(&PowerSim) -> f64| g.iter().map(|s| f(s)).sum::<f64>() / k;
            PowerRow {
                locations: g[0].locations.clone(),
                location: loc,
                duration: dur,
                effect_size: es,
                power: mean(&|s| if s.pvalue < alpha { 1.0 } else { 0.0 }),
                avg_scaled_l2_imbalance: mean(&|s| s.scaled_l2_imbalance),
                investment: mean(&|s| s.investment),
                avg_att: mean(&|s| s.att_estimator),
                avg_detected_lift: mean(&|s| s.detected_lift),
            }
        })
        .collect()
}

/// GeoLift's `GeoLiftPower`: power curves for one set of test locations.
pub fn geolift_power(m: &Markets, locations: &[usize], cfg: &PowerConfig) -> Result<Vec<PowerRow>> {
    let mut set = locations.to_vec();
    sort_by_name(&mut set, m.names);
    let sims = power_simulations(m, &[set], cfg, 1)?;
    Ok(summarise(&sims, cfg.alpha))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MarketSelectionConfig {
    pub power: PowerConfig,
    /// Test-group sizes; empty is GeoLift's default (quantiles 0-50% of the count).
    pub n: Vec<usize>,
    /// Locations that must be in every test group, and that can't be (indices).
    pub include: Vec<usize>,
    pub exclude: Vec<usize>,
    /// Smallest and largest holdout share (of the total outcome) allowed.
    pub holdout: Option<(f64, f64)>,
    pub budget: Option<f64>,
    pub run_stochastic_process: bool,
    /// Also report each candidate's correlation with the rest.
    pub correlations: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BestMarket {
    pub id: usize,
    pub locations: Vec<usize>,
    pub location: String,
    pub duration: usize,
    #[serde(with = "crate::synth::nf::f")]
    pub effect_size: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub power: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub avg_scaled_l2_imbalance: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub investment: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub avg_att: f64,
    /// GeoLift's `Average_MDE`: the detected lift at the MDE.
    #[serde(with = "crate::synth::nf::f")]
    pub average_mde: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub proportion_total_y: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub abs_lift_in_zero: f64,
    #[serde(with = "crate::synth::nf::f")]
    pub holdout: f64,
    pub rank: usize,
    pub correlation: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MarketSelection {
    pub best_markets: Vec<BestMarket>,
    pub power_curves: Vec<PowerRow>,
    /// The test-group sizes searched.
    pub n: Vec<usize>,
    pub n_simulations: usize,
}

/// GeoLift's default `N`: `unique(round(quantile(1:n, seq(0, 0.5, 0.1), type = 1)))`.
pub fn default_sizes(n_locations: usize) -> Vec<usize> {
    if n_locations == 0 {
        return Vec::new();
    }
    let n = n_locations as f64;
    let fuzz = 4.0 * f64::EPSILON;
    let mut out: Vec<usize> = Vec::new();
    for k in 0..=5 {
        // R's seq(0, 0.5, 0.1): from + (0:n) * by
        let p = k as f64 * 0.1;
        let nppm = n * p;
        let j = (nppm + fuzz).floor();
        let h = if nppm > j { 1.0 } else { 0.0 }; // R: `h <- (nppm > j)`, no fuzz
        let idx = ((j + h) as usize).clamp(1, n_locations);
        if !out.contains(&idx) {
            out.push(idx);
        }
    }
    out
}

/// NaN after every number (R's `dense_rank` and `rank` keep NA last).
fn nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(&b).unwrap(), // -0 == 0, as R's
        (a_nan, b_nan) => a_nan.cmp(&b_nan),
    }
}

fn dense_rank(x: &[f64]) -> Vec<usize> {
    let mut u: Vec<f64> = x.to_vec();
    u.sort_by(|a, b| nan_last(*a, *b));
    u.dedup_by(|a, b| nan_last(*a, *b).is_eq());
    x.iter()
        .map(|v| u.iter().position(|w| nan_last(*w, *v).is_eq()).unwrap_or(0) + 1)
        .collect()
}

fn rank_min(x: &[f64]) -> Vec<usize> {
    x.iter()
        .map(|v| 1 + x.iter().filter(|w| nan_last(**w, *v).is_lt()).count())
        .collect()
}

/// GeoLift's `GeoLiftMarketSelection`.
pub fn market_selection(m: &Markets, cfg: &MarketSelectionConfig) -> Result<MarketSelection> {
    m.check()?;
    if m.n < 2 || m.t < 2 {
        return Err(GeoError::Invalid(format!(
            "market selection needs at least 2 locations and 2 periods; got {} and {}",
            m.n, m.t
        )));
    }
    let p = &cfg.power;
    if cfg.include.iter().any(|i| cfg.exclude.contains(i)) {
        return Err(GeoError::Invalid(
            "include_markets and exclude_markets overlap".into(),
        ));
    }
    if let Some((lo, hi)) = cfg.holdout
        && !(lo < hi && lo >= 0.0 && hi <= 1.0)
    {
        return Err(GeoError::Invalid(
            "holdout needs 0 <= min < max <= 1".into(),
        ));
    }
    if p.treatment_periods.is_empty() || p.effect_sizes.is_empty() {
        return Err(GeoError::Invalid(
            "market selection needs treatment periods and effect sizes".into(),
        ));
    }
    let mut sizes = if cfg.n.is_empty() {
        let s = default_sizes(m.n);
        let s: Vec<usize> = s.into_iter().filter(|&k| k >= cfg.include.len()).collect();
        if s.is_empty() {
            return Err(GeoError::Invalid(
                "all N are smaller than the number of included markets".into(),
            ));
        }
        s
    } else {
        cfg.n.clone()
    };
    if !cfg.include.is_empty() && sizes.iter().min().copied().unwrap_or(0) < cfg.include.len() {
        return Err(GeoError::Invalid(
            "more forced markets than test markets; increase N".into(),
        ));
    }
    let keep: Vec<bool> = (0..m.n).map(|i| !cfg.exclude.contains(&i)).collect();
    let sim = similarity_matrix(m, &keep);
    let ncol = sim.first().map_or(0, |r| r.len());
    // limit_test_markets
    if cfg.run_stochastic_process && *sizes.iter().max().unwrap() as f64 > 0.5 * ncol as f64 {
        sizes.retain(|&k| k as f64 <= 0.5 * ncol as f64);
        if sizes.is_empty() {
            sizes = vec![ncol / 2];
        }
    }
    if ncol < *sizes.iter().min().unwrap() {
        return Err(GeoError::Invalid(
            "the smallest N is larger than the markets left after exclusions".into(),
        ));
    }
    let mut sims = Vec::new();
    for (k, &size) in sizes.iter().enumerate() {
        let mut combos = candidate_sets(&sim, size, m.names, cfg.run_stochastic_process, p.seed)?;
        if !cfg.include.is_empty() {
            combos.retain(|r| cfg.include.iter().all(|i| r.contains(i)));
            if combos.is_empty() {
                continue;
            }
        }
        sims.extend(power_simulations(m, &combos, p, 100 + k as u64)?);
    }
    let n_simulations = sims.len();
    let mut curves = summarise(&sims, p.alpha);

    // Step 4: the MDE of each candidate and duration
    let lo_es = p.effect_sizes.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi_es = p
        .effect_sizes
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut locs: Vec<String> = Vec::new();
    for r in &curves {
        if !locs.contains(&r.location) {
            locs.push(r.location.clone());
        }
    }
    let mut picked: Vec<PowerRow> = Vec::new();
    for loc in &locs {
        for &ts in &p.treatment_periods {
            let aux: Vec<&PowerRow> = curves
                .iter()
                .filter(|r| &r.location == loc && r.duration == ts && r.power > 0.8)
                .collect();
            if aux.is_empty() {
                continue;
            }
            let neg = aux
                .iter()
                .map(|r| {
                    if r.effect_size < 0.0 {
                        r.effect_size
                    } else {
                        lo_es - 1.0
                    }
                })
                .fold(f64::NEG_INFINITY, f64::max);
            let pos = aux
                .iter()
                .map(|r| {
                    if r.effect_size > 0.0 {
                        r.effect_size
                    } else {
                        hi_es + 1.0
                    }
                })
                .fold(f64::INFINITY, f64::min);
            let mde = if pos > neg.abs() && neg != 0.0 {
                neg
            } else {
                pos
            };
            if mde != 0.0 {
                picked.extend(aux.into_iter().filter(|r| r.effect_size == mde).cloned());
            }
        }
    }
    if picked.is_empty() {
        return Err(GeoError::NoValidCandidates(
            "no markets meet the criteria; consider modifying the inputs".into(),
        ));
    }
    // Step 5: share of the total outcome (every location, every period)
    let totals: Vec<f64> = (0..m.n).map(|i| m.row(i).iter().sum()).collect();
    let grand: f64 = totals.iter().sum();
    // Step 6: one row per candidate and duration (highest power), sorted by them
    picked.sort_by(|a, b| {
        a.location
            .as_bytes()
            .cmp(b.location.as_bytes())
            .then(a.duration.cmp(&b.duration))
    });
    let mut best: Vec<PowerRow> = Vec::new();
    let mut i = 0;
    while i < picked.len() {
        let mut j = i;
        while j < picked.len()
            && picked[j].location == picked[i].location
            && picked[j].duration == picked[i].duration
        {
            j += 1;
        }
        let top = picked[i..j]
            .iter()
            .map(|r| r.power)
            .fold(f64::NEG_INFINITY, f64::max);
        best.extend(picked[i..j].iter().filter(|r| r.power == top).cloned());
        i = j;
    }
    // Step 7: ranks
    let abs0: Vec<f64> = best
        .iter()
        .map(|r| r_round((r.avg_detected_lift - r.effect_size).abs(), 3))
        .collect();
    let r_mde = dense_rank(&best.iter().map(|r| r.effect_size.abs()).collect::<Vec<_>>());
    let r_pow = dense_rank(&best.iter().map(|r| r.power).collect::<Vec<_>>());
    let r_abs = dense_rank(&abs0);
    let means: Vec<f64> = (0..best.len())
        .map(|k| (r_mde[k] + r_pow[k] + r_abs[k]) as f64 / 3.0)
        .collect();
    let ranks = rank_min(&means);
    let mut rows: Vec<BestMarket> = best
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let prop = r.locations.iter().map(|&i| totals[i]).sum::<f64>() / grand;
            BestMarket {
                id: 0,
                locations: r.locations.clone(),
                location: r.location.clone(),
                duration: r.duration,
                effect_size: r.effect_size,
                power: r.power,
                avg_scaled_l2_imbalance: r.avg_scaled_l2_imbalance,
                // Step 10: negative lifts' investment is negative
                investment: if r.effect_size < 0.0 {
                    -r.investment
                } else {
                    r.investment
                },
                avg_att: r.avg_att,
                average_mde: r.avg_detected_lift,
                proportion_total_y: prop,
                abs_lift_in_zero: abs0[k],
                // Step 12
                holdout: if r.effect_size < 0.0 {
                    prop
                } else {
                    1.0 - prop
                },
                rank: ranks[k],
                correlation: None,
            }
        })
        .collect();
    // Step 8: sort by rank, then location (stable)
    rows.sort_by(|a, b| {
        a.rank
            .cmp(&b.rank)
            .then(a.location.as_bytes().cmp(b.location.as_bytes()))
    });
    let rerank = |rows: &mut Vec<BestMarket>| {
        let r = rank_min(&rows.iter().map(|x| x.rank as f64).collect::<Vec<_>>());
        for (x, k) in rows.iter_mut().zip(r) {
            x.rank = k;
        }
    };
    // Step 11: budget
    if let Some(b) = cfg.budget {
        rows.retain(|x| b.abs() > x.investment.abs());
        rerank(&mut rows);
    }
    // Step 13: holdout size
    if let Some((lo, hi)) = cfg.holdout {
        rows.retain(|x| lo <= x.holdout && hi >= x.holdout);
        rerank(&mut rows);
    }
    for (k, x) in rows.iter_mut().enumerate() {
        x.id = k + 1;
        if cfg.correlations {
            x.correlation = Some(group_correlation(m, &x.locations));
        }
    }
    for r in curves.iter_mut() {
        if r.effect_size < 0.0 {
            r.investment = -r.investment;
        }
    }
    Ok(MarketSelection {
        best_markets: rows,
        power_curves: curves,
        n: sizes,
        n_simulations,
    })
}

/// GeoLift's `CorrelationCoefficient`: correlation of the test group's total with
/// every other location's total.
pub fn group_correlation(m: &Markets, locations: &[usize]) -> f64 {
    let mut test = vec![0.0; m.t];
    let mut ctrl = vec![0.0; m.t];
    for i in 0..m.n {
        let dst = if locations.contains(&i) {
            &mut test
        } else {
            &mut ctrl
        };
        for (d, v) in dst.iter_mut().zip(m.row(i)) {
            *d += v;
        }
    }
    pearson(&ctrl, &test)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn markets(n: usize, t: usize, seed: u64) -> (Vec<f64>, Vec<String>) {
        let mut r = stream(seed, &[3]);
        let lv: Vec<f64> = (0..n).map(|_| 100.0 + 400.0 * r.random::<f64>()).collect();
        let season: Vec<f64> = (0..t)
            .map(|j| 1.0 + 0.2 * (j as f64 * std::f64::consts::TAU / 7.0).sin())
            .collect();
        let y: Vec<f64> = (0..n * t)
            .map(|k| lv[k / t] * season[k % t] * (1.0 + 0.05 * (r.random::<f64>() - 0.5)))
            .collect();
        let names = (0..n).map(|i| format!("geo {:02}", n - i)).collect();
        (y, names)
    }

    #[test]
    fn ranks_put_nan_last_without_panicking() {
        let x = [0.3, f64::NAN, 0.1, 0.3];
        assert_eq!(dense_rank(&x), vec![2, 3, 1, 2]);
        assert_eq!(rank_min(&x), vec![2, 4, 1, 2]);
    }

    #[test]
    fn default_sizes_follow_r_quantiles() {
        // 40 locations: 0.3 * 40 is 12.000000000000002, so type-1 gives 13
        assert_eq!(default_sizes(40), vec![1, 4, 8, 13, 16, 20]);
        // 10: 0.3 * 10 is 3.0000000000000004, above 3 with no fuzz, so 4 (R 4.6.1)
        assert_eq!(default_sizes(10), vec![1, 2, 4, 5]);
    }

    #[test]
    fn similarity_rows_start_with_the_location() {
        let (y, names) = markets(8, 60, 1);
        let m = Markets {
            y: &y,
            n: 8,
            t: 60,
            names: &names,
        };
        let s = similarity_matrix(&m, &[true; 8]);
        assert_eq!(s.len(), 8);
        // sorted by name: "geo 01" is index 7
        assert_eq!(s[0][0], 7);
        for r in &s {
            assert_eq!(r.len(), 8);
            let mut u = r.clone();
            u.sort();
            u.dedup();
            assert_eq!(u.len(), 8);
        }
    }

    #[test]
    fn identical_series_never_repeat_a_location() {
        // every geo is the same series, so each correlates 1 with all the others
        let t = 30;
        let row: Vec<f64> = (0..t).map(|j| 100.0 + (j % 7) as f64).collect();
        let y: Vec<f64> = (0..4).flat_map(|_| row.clone()).collect();
        let names: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
        let m = Markets {
            y: &y,
            n: 4,
            t,
            names: &names,
        };
        let s = similarity_matrix(&m, &[true; 4]);
        for (i, r) in s.iter().enumerate() {
            let mut u = r.clone();
            u.sort();
            u.dedup();
            assert_eq!(u.len(), 4, "row {i}: {r:?}");
        }
        for set in candidate_sets(&s, 2, &names, false, 0).unwrap() {
            assert_ne!(set[0], set[1], "{set:?}");
        }
    }

    #[test]
    fn empty_panels_are_rejected_not_a_panic() {
        assert!(default_sizes(0).is_empty());
        assert_eq!(default_sizes(1), vec![1]);
        let names: Vec<String> = vec![];
        let cfg = MarketSelectionConfig {
            power: PowerConfig {
                treatment_periods: vec![10],
                effect_sizes: vec![0.0, 0.1],
                ..Default::default()
            },
            n: vec![],
            include: vec![],
            exclude: vec![],
            holdout: None,
            budget: None,
            run_stochastic_process: false,
            correlations: false,
        };
        for (n, t) in [(0, 0), (0, 30), (1, 30)] {
            let y = vec![1.0; n * t];
            let nm: Vec<String> = (0..n).map(|i| format!("g{i}")).collect();
            let m = Markets {
                y: &y,
                n,
                t,
                names: if n == 0 { &names } else { &nm },
            };
            assert!(market_selection(&m, &cfg).is_err(), "n {n} t {t}");
        }
    }

    #[test]
    fn market_selection_finds_detectable_tests() {
        let (y, names) = markets(14, 90, 2);
        let m = Markets {
            y: &y,
            n: 14,
            t: 90,
            names: &names,
        };
        let cfg = MarketSelectionConfig {
            power: PowerConfig {
                treatment_periods: vec![10],
                effect_sizes: vec![0.0, 0.05, 0.1, 0.2],
                permutation: Permutation::Block,
                ..Default::default()
            },
            n: vec![2, 3],
            include: vec![],
            exclude: vec![],
            holdout: None,
            budget: None,
            run_stochastic_process: false,
            correlations: true,
        };
        let out = market_selection(&m, &cfg).unwrap();
        assert!(!out.best_markets.is_empty());
        assert_eq!(out.best_markets[0].rank, 1);
        for b in &out.best_markets {
            assert!(b.power > 0.8 && b.effect_size != 0.0);
            assert!(b.correlation.unwrap() > 0.5);
        }
        // deterministic with block permutations
        let again = market_selection(&m, &cfg).unwrap();
        assert_eq!(out, again);
    }
}

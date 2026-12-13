// Copyright 2026 The Meridian GeoX Authors (meridian-geox 1.0.1, Apache-2.0).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Design search (`design.run_design` in meridian-geox 1.0.1), on dense
//! arrays. The service does the data-frame work (excluded geos and dates,
//! pivoting, data-quality exclusions) and hands over the design panel.
//!
//! The panel's dates split into three windows of the experiment's length at
//! the end: T0 (training, everything before T1), T1 (validation) and T2
//! (estimation). Candidates are generated on T0, screened by out-of-sample
//! R² (fit on T0, score on T1), and the best `n_ranked_candidates` get an MDE
//! (fit on T0 + T1, read on T2). Designs that fail the minimum R² or the A/A
//! test (a pre-test "effect" with p < alpha) are dropped, and the rest are
//! ranked by their largest MDE across cells (smaller is better).

use serde::{Deserialize, Serialize};

use crate::candidates::{CandidateConfig, SlopeFilter, random_assignment, stratified_sampling};
use crate::cluster::cluster_geos;
use crate::error::{GeoError, Result};
use crate::panel::{Masks, Panel};
use crate::rng::{Stream, stream};
use crate::special::norm_ppf;
use crate::stats::{argsort_desc_like_jax, cmp_nan_last};
use crate::tbr::{ExperimentType, TestType, mde, r2_scores};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "snake_case")]
pub enum AssignmentRule {
    Random,
    StratifiedSampling,
}

/// One treatment cell. Cell ids are 1-based positions in `DesignConfig::cells`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellConfig {
    pub experiment_type: ExperimentType,
    /// Holdback cells: cost of one incremental conversion, used to size the
    /// budget (`budget = MDE x treated volume x cpic`). Must be > 0.
    #[serde(default)]
    pub cost_per_incremental_conversion: Option<f64>,
    /// Holdback cells: the budget available (only used to warn).
    #[serde(default)]
    pub budget: Option<f64>,
    /// Go-dark and heavy-up cells: spend change as a fraction of the treated
    /// geos' business-as-usual spend (default -1 for go-dark, 1 for heavy-up).
    #[serde(default)]
    pub budget_pct: Option<f64>,
}

/// `api.DesignConfig` plus the constraints the engine needs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignConfig {
    /// Experiment length in dates (days for daily data).
    pub experiment_duration: usize,
    pub cells: Vec<CellConfig>,
    pub assignment: AssignmentRule,
    pub alpha: f64,
    pub power: f64,
    pub test_type: TestType,
    pub design_output_count: usize,
    pub n_candidates: usize,
    pub n_ranked_candidates: usize,
    pub max_candidate_generation_retries: usize,
    pub seed: u64,
    pub slope_tolerance: f64,
    pub min_r2: f64,
    pub num_strata: usize,
    pub k_means_iterations: usize,
    pub max_conversions_percent: f64,
}

impl Default for DesignConfig {
    /// meridian-geox defaults: one holdback cell, alpha 0.1, power 0.8,
    /// two-sided, 100,000 candidates, 100 scored, stratified sampling.
    fn default() -> Self {
        Self {
            experiment_duration: 28,
            cells: vec![CellConfig {
                experiment_type: ExperimentType::Holdback,
                cost_per_incremental_conversion: Some(1.0),
                budget: None,
                budget_pct: None,
            }],
            assignment: AssignmentRule::StratifiedSampling,
            alpha: 0.1,
            power: 0.8,
            test_type: TestType::TwoSided,
            design_output_count: 10,
            n_candidates: 100_000,
            n_ranked_candidates: 100,
            max_candidate_generation_retries: 10,
            seed: 42,
            slope_tolerance: 0.2,
            min_r2: 0.8,
            num_strata: 4,
            k_means_iterations: 10,
            max_conversions_percent: 0.3,
        }
    }
}

impl DesignConfig {
    pub fn cell_ids(&self) -> Vec<u32> {
        (1..=self.cells.len() as u32).collect()
    }

    /// `z_alpha + z_power`.
    pub fn z_score_sum(&self) -> f64 {
        let z_alpha = match self.test_type {
            TestType::TwoSided => norm_ppf(1.0 - self.alpha / 2.0),
            TestType::OneSided => norm_ppf(1.0 - self.alpha),
        };
        z_alpha + norm_ppf(self.power)
    }

    /// The reference's `validate_design_input` rules on the config.
    pub fn validate(&self, n_dates: usize, n_geos: usize) -> Result<()> {
        let mut errors = Vec::new();
        if self.cells.is_empty() {
            errors.push("at least one cell is needed".to_string());
        }
        if self.experiment_duration == 0 {
            errors.push("experiment_duration must be positive".into());
        }
        if n_dates < 3 * self.experiment_duration {
            errors.push(format!(
                "Data has {n_dates} dates, but experiment duration is {}. Need at least 3 * \
                 experiment duration dates during design phase.",
                self.experiment_duration
            ));
        }
        if n_geos < 2 * (self.cells.len() + 1) {
            errors.push(
                "Not enough geos left after excluding excluded geos. Need at least 2 geos in each \
                 group."
                    .into(),
            );
        }
        for (name, v) in [
            ("Alpha", self.alpha),
            ("Power", self.power),
            ("min_r2", self.min_r2),
        ] {
            if v <= 0.0 || v >= 1.0 {
                errors.push(format!("{name} must be between 0 and 1."));
            }
        }
        if self.max_conversions_percent >= 0.5 {
            errors.push("Max conversions percent must be less than 0.5.".into());
        }
        if self.n_candidates == 0 || self.n_ranked_candidates == 0 || self.design_output_count == 0
        {
            errors.push("candidate and output counts must be positive".into());
        }
        for (i, c) in self.cells.iter().enumerate() {
            let cell = i + 1;
            match c.experiment_type {
                ExperimentType::Holdback => {
                    if c.cost_per_incremental_conversion.unwrap_or(0.0) <= 0.0 {
                        errors.push(format!(
                            "Cost per incremental conversion must be set and larger than 0 for \
                             cell cell_{cell} as it is a HOLDBACK experiment."
                        ));
                    }
                }
                ExperimentType::GoDark => {
                    if c.budget_pct.is_some_and(|p| p > 0.0) {
                        errors.push(format!(
                            "Cell cell_{cell} is GO_DARK but has positive budget_pct. Expected a \
                             negative value."
                        ));
                    }
                }
                ExperimentType::HeavyUp => {
                    if c.budget_pct.is_some_and(|p| p < 0.0) {
                        errors.push(format!(
                            "Cell cell_{cell} is HEAVY_UP but has negative budget_pct. Expected a \
                             positive value."
                        ));
                    }
                }
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(GeoError::Invalid(errors.join(" ")))
        }
    }
}

/// The design panel after exclusions.
pub struct DesignData<'a> {
    /// Response (conversions or revenue), every design date x geo.
    pub conversions: &'a Panel,
    /// Spend per cell (same shape), needed for go-dark and heavy-up cells.
    pub spend: Vec<Option<&'a Panel>>,
    /// Geos that must stay in control.
    pub forced_control: &'a [bool],
}

/// The three windows of [`DesignData`].
pub struct Windows {
    pub selection_train: Panel,
    pub selection_eval: Panel,
    pub estimation_train: Panel,
    pub estimation_eval: Panel,
    pub selection_train_spend: Vec<Option<Panel>>,
    pub estimation_eval_spend: Vec<Option<Panel>>,
}

/// `design.prepare_data`'s split.
pub fn windows(data: &DesignData<'_>, duration: usize) -> Result<Windows> {
    let n = data.conversions.n_time();
    if n < 2 * duration + 1 {
        return Err(GeoError::Invalid(format!(
            "{n} dates is too few for two windows of {duration} plus training data"
        )));
    }
    let t2 = n - duration;
    let t1 = t2 - duration;
    let c = data.conversions;
    let sp = |f: &dyn Fn(&Panel) -> Panel| -> Vec<Option<Panel>> {
        data.spend.iter().map(|s| s.map(f)).collect()
    };
    Ok(Windows {
        selection_train: c.time_slice(0, t1),
        selection_eval: c.time_slice(t1, t2),
        estimation_train: c.time_slice(0, t2),
        estimation_eval: c.time_slice(t2, n),
        selection_train_spend: sp(&|p: &Panel| p.time_slice(0, t1)),
        estimation_eval_spend: sp(&|p: &Panel| p.time_slice(t2, n)),
    })
}

/// One cell of a scored design (`api.PerCellDesign` plus its metrics row).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellDesign {
    pub cell: u32,
    /// Minimum detectable effect relative to the treated geos' response.
    pub mde: f64,
    /// The same in response units over the test (`mde x treated volume`).
    pub mde_abs: f64,
    pub p_value_aa: f64,
    pub r2: f64,
    pub budget: f64,
    pub design_implied_cpic: f64,
    pub treatment_conversions_pct: f64,
    pub treatment_geo_count: usize,
    /// Treated total, observed, over T0 + T1 + T2 (for plots).
    pub observed: Vec<f64>,
    pub counterfactual: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoredDesign {
    pub mask: Vec<u32>,
    pub cells: Vec<CellDesign>,
    /// Ranking key: the largest MDE across cells.
    pub max_mde: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignResult {
    /// Best first, at most `design_output_count`.
    pub designs: Vec<ScoredDesign>,
    /// Stratum of every geo (stratified sampling only).
    pub geo_strata: Option<Vec<u32>>,
    pub n_candidates: usize,
    pub n_scored: usize,
    pub n_passed_r2: usize,
    pub n_passed_aa: usize,
    pub warnings: Vec<String>,
}

fn slope_filters<'a>(cfg: &DesignConfig, spend: &'a [Option<Panel>]) -> Vec<SlopeFilter<'a>> {
    cfg.cells
        .iter()
        .enumerate()
        .filter(|(i, c)| c.experiment_type.is_go_dark_or_heavy_up() && spend[*i].is_some())
        .map(|(i, _)| SlopeFilter {
            cell: i as u32 + 1,
            spend: spend[i].as_ref().unwrap(),
            tolerance: cfg.slope_tolerance,
        })
        .collect()
}

/// Generate the candidates and the geo strata (when stratified).
pub fn generate_candidates(
    data: &DesignData<'_>,
    cfg: &DesignConfig,
) -> Result<(Masks, Option<Vec<u32>>)> {
    let w = windows(data, cfg.experiment_duration)?;
    let cand_cfg = CandidateConfig {
        n_candidates: cfg.n_candidates,
        cell_count: cfg.cells.len() as u32,
        max_conversions_percent: cfg.max_conversions_percent,
        max_retries: cfg.max_candidate_generation_retries,
    };
    let filters = slope_filters(cfg, &w.selection_train_spend);
    match cfg.assignment {
        AssignmentRule::StratifiedSampling => {
            let mut rng = stream(cfg.seed, &[Stream::Clustering as u64]);
            let strata = cluster_geos(
                &mut rng,
                &w.selection_train,
                cfg.num_strata,
                cfg.k_means_iterations,
            );
            let masks = stratified_sampling(
                cfg.seed,
                Stream::DesignCandidates,
                &w.selection_train,
                data.forced_control,
                &strata,
                &cand_cfg,
                &filters,
            )?;
            Ok((masks, Some(strata)))
        }
        AssignmentRule::Random => {
            let volume = data.conversions.geo_totals();
            let masks = random_assignment(
                cfg.seed,
                Stream::DesignCandidates,
                &w.selection_train,
                &volume,
                data.forced_control,
                &cand_cfg,
                &filters,
            )?;
            Ok((masks, None))
        }
    }
}

/// Score a given candidate set: R² screen, MDE of the top candidates, the
/// R² and A/A filters, budgets, ranking. Given the same candidates this
/// reproduces the reference's MDEs and ranking.
pub fn score_candidates(
    data: &DesignData<'_>,
    cfg: &DesignConfig,
    candidates: &Masks,
) -> Result<DesignResult> {
    let w = windows(data, cfg.experiment_duration)?;
    let cells = cfg.cell_ids();
    let k = cells.len();
    let mut warnings = Vec::new();

    let r2 = r2_scores(&w.selection_train, &w.selection_eval, candidates, &cells)?;
    let r2_min: Vec<f64> = (0..candidates.len())
        .map(|i| {
            r2[i * k..(i + 1) * k]
                .iter()
                .copied()
                .fold(f64::INFINITY, |a, b| {
                    if b.is_nan() || a.is_nan() {
                        f64::NAN
                    } else {
                        a.min(b)
                    }
                })
        })
        .collect();
    let order = argsort_desc_like_jax(&r2_min);
    let n_top = cfg.n_ranked_candidates.min(candidates.len());
    let top_idx: Vec<usize> = order[..n_top].to_vec();
    let top = candidates.select(&top_idx);

    let m = mde(
        &w.estimation_train,
        &w.estimation_eval,
        &top,
        cfg.z_score_sum(),
        &cells,
        cfg.test_type,
    )?;

    // Minimum R² (every cell), then the A/A test.
    let passes_r2: Vec<bool> = top_idx
        .iter()
        .map(|&i| r2[i * k..(i + 1) * k].iter().all(|&v| v >= cfg.min_r2))
        .collect();
    let n_passed_r2 = passes_r2.iter().filter(|&&b| b).count();
    if n_passed_r2 == 0 {
        return Err(GeoError::NoValidCandidates(format!(
            "No designs passed the min R2 check (r2 >= {}).",
            cfg.min_r2
        )));
    }
    if n_passed_r2 < cfg.design_output_count {
        warnings.push(format!(
            "Only {n_passed_r2} designs passed the min R2 check. Returning all of them."
        ));
    }
    let keep: Vec<usize> = (0..n_top)
        .filter(|&j| passes_r2[j])
        .filter(|&j| {
            // jnp.min propagates NaN, and NaN >= alpha is false.
            let pmin = m.p_value[j * k..(j + 1) * k]
                .iter()
                .copied()
                .fold(f64::INFINITY, |a, b| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.min(b)
                    }
                });
            pmin >= cfg.alpha
        })
        .collect();
    let n_passed_aa = keep.len();
    if n_passed_aa == 0 {
        return Err(GeoError::NoValidCandidates(
            "No designs passed the A/A test (p >= alpha).".into(),
        ));
    }
    if n_passed_aa < cfg.design_output_count {
        warnings.push(format!(
            "Only {n_passed_aa} designs passed the A/A test. Returning all of them."
        ));
    }

    // Per-design summaries.
    let eval = &w.estimation_eval;
    let total_volume: f64 = eval.geo_totals().iter().sum();
    let geo_eval_volume = eval.geo_totals();
    let tt = m.n_time;
    let mut designs: Vec<ScoredDesign> = keep
        .iter()
        .map(|&j| {
            let mask = top.row(j).to_vec();
            let cells_out: Vec<CellDesign> = (0..k)
                .map(|c| {
                    let cell = c as u32 + 1;
                    let treated: Vec<usize> =
                        (0..mask.len()).filter(|&g| mask[g] == cell).collect();
                    let volume: f64 = treated.iter().map(|&g| geo_eval_volume[g]).sum();
                    let mde_pct = m.mde_pct[j * k + c];
                    let total_mde_abs = mde_pct * volume;
                    let cc = &cfg.cells[c];
                    let budget = if cc.experiment_type.is_go_dark_or_heavy_up() {
                        let pct = cc.budget_pct.unwrap_or(
                            if cc.experiment_type == ExperimentType::GoDark {
                                -1.0
                            } else {
                                1.0
                            },
                        );
                        let cost: f64 = match w.estimation_eval_spend[c].as_ref() {
                            Some(s) => treated.iter().map(|&g| s.geo(g).iter().sum::<f64>()).sum(),
                            None => f64::NAN,
                        };
                        cost * pct
                    } else {
                        total_mde_abs * cc.cost_per_incremental_conversion.unwrap_or(f64::NAN)
                    };
                    let implied = if total_mde_abs > 0.0 {
                        (budget / total_mde_abs).abs()
                    } else {
                        0.0
                    };
                    let base = (j * k + c) * tt;
                    CellDesign {
                        cell,
                        mde: mde_pct,
                        mde_abs: total_mde_abs,
                        p_value_aa: m.p_value[j * k + c],
                        r2: r2[top_idx[j] * k + c],
                        budget,
                        design_implied_cpic: implied,
                        treatment_conversions_pct: if total_volume > 0.0 {
                            volume / total_volume * 100.0
                        } else {
                            0.0
                        },
                        treatment_geo_count: treated.len(),
                        observed: m.observed[base..base + tt].to_vec(),
                        counterfactual: m.counterfactual[base..base + tt].to_vec(),
                    }
                })
                .collect();
            let max_mde = cells_out
                .iter()
                .map(|c| c.mde)
                .fold(
                    f64::NEG_INFINITY,
                    |a, b| if b.is_nan() { a } else { a.max(b) },
                );
            let max_mde = if cells_out.iter().all(|c| c.mde.is_nan()) {
                f64::NAN
            } else {
                max_mde
            };
            ScoredDesign {
                mask,
                cells: cells_out,
                max_mde,
            }
        })
        .collect();
    designs.sort_by(|a, b| cmp_nan_last(a.max_mde, b.max_mde));
    designs.truncate(cfg.design_output_count);

    for d in &designs {
        for (c, cell) in d.cells.iter().enumerate() {
            let cc = &cfg.cells[c];
            if cc.experiment_type == ExperimentType::Holdback
                && let Some(b) = cc.budget
                && cell.budget > b
            {
                warnings.push(format!(
                    "cell_{} required budget ({:.2}) exceeds provided budget ({b:.2}).",
                    cell.cell, cell.budget
                ));
            }
        }
    }

    Ok(DesignResult {
        designs,
        geo_strata: None,
        n_candidates: candidates.len(),
        n_scored: n_top,
        n_passed_r2,
        n_passed_aa,
        warnings,
    })
}

/// The whole design search: candidates, then [`score_candidates`].
pub fn run_design(data: &DesignData<'_>, cfg: &DesignConfig) -> Result<DesignResult> {
    cfg.validate(data.conversions.n_time(), data.conversions.n_geo())?;
    for (i, c) in cfg.cells.iter().enumerate() {
        if c.experiment_type.is_go_dark_or_heavy_up()
            && data.spend.get(i).copied().flatten().is_none()
        {
            return Err(GeoError::Invalid(format!(
                "Spend column must be set for {:?} experiments in cell cell_{}.",
                c.experiment_type,
                i + 1
            )));
        }
    }
    let (candidates, strata) = generate_candidates(data, cfg)?;
    let mut out = score_candidates(data, cfg, &candidates)?;
    out.geo_strata = strata;
    Ok(out)
}

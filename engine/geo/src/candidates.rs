// Copyright 2026 The Meridian GeoX Authors (meridian-geox 1.0.1, Apache-2.0).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Candidate designs (`generate_candidates.py` in meridian-geox 1.0.1).
//!
//! **Stratified sampling.** For each candidate:
//! 1. a low-discrepancy sequence of strata from a scrambled Sobol' sequence
//!    at a random offset, so every prefix has about the right share of each
//!    stratum;
//! 2. a random permutation of the geos;
//! 3. the permuted geos rearranged to follow the stratum sequence;
//! 4. a greedy pass that adds geos in that order to the treatment cell while
//!    the cell's training-period response stays under its cap (multi-cell
//!    designs split the sequence into one stretch per cell).
//!
//! **Random.** A fixed number of random geos per cell, kept if the treated
//! share of the response is under the cap.
//!
//! Both drop candidates with fewer than 2 geos in control or any cell, and
//! (for go-dark and heavy-up cells with spend data) candidates whose
//! response and spend slopes disagree. Random draws come from ChaCha8
//! streams ([`crate::rng`]), so results are reproducible from the seed and
//! the same with any number of threads, but differ from the reference's JAX
//! draws; every deterministic step is the reference's.

use rand::Rng;
use rand::seq::SliceRandom;
use rayon::prelude::*;

use crate::error::{GeoError, Result};
use crate::panel::{Masks, Panel};
use crate::rng::{Stream, stream};
use crate::sobol::{BITS, Sobol1d};
use crate::tbr::slope_ok;

/// A slope-similarity filter for one go-dark or heavy-up cell: the
/// training-period spend of that cell's media.
pub struct SlopeFilter<'a> {
    pub cell: u32,
    pub spend: &'a Panel,
    pub tolerance: f64,
}

#[derive(Clone, Debug)]
pub struct CandidateConfig {
    pub n_candidates: usize,
    pub cell_count: u32,
    /// Cap on the treated share of the response (all cells together).
    pub max_conversions_percent: f64,
    pub max_retries: usize,
}

/// `_get_intervals` then `_float_to_label` for the `seq_length` values of
/// `sobol` starting at `offset`: positions into the sorted strata.
pub fn stratum_sequence(
    offset: usize,
    stratum_counts: &[usize],
    sobol: &[f64],
    seq_length: usize,
) -> Vec<u32> {
    let total: usize = stratum_counts.iter().sum();
    let mut intervals = Vec::with_capacity(stratum_counts.len());
    let mut acc = 0.0;
    for &c in stratum_counts {
        acc += c as f64 / total as f64;
        intervals.push(acc);
    }
    sobol[offset..offset + seq_length]
        .iter()
        .map(|&f| intervals.iter().position(|&iv| f < iv).unwrap_or(0) as u32)
        .collect()
}

/// `get_stratified_geo_sequence`: the permutation `geos` rearranged so the
/// k-th smallest entry of `stratum_seq` (ties by position) receives the k-th
/// geo when the permuted geos are sorted by stratum (ties by permutation
/// order). `geo_strata[g]` is geo `g`'s stratum.
pub fn stratified_geo_sequence(
    stratum_seq: &[u32],
    geos: &[usize],
    geo_strata: &[u32],
) -> Vec<usize> {
    let n = stratum_seq.len();
    let mut by_stratum: Vec<usize> = geos.to_vec();
    by_stratum.sort_by_key(|&g| geo_strata[g]); // stable
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&p| stratum_seq[p]); // stable
    let mut out = vec![0usize; n];
    for (rank, &p) in order.iter().enumerate() {
        out[p] = by_stratum[rank];
    }
    out
}

/// `get_treatment_geos_for_one_cell_greedy`.
pub fn greedy_one_cell(
    geos: &[usize],
    strata: &[u32],
    geo_conversions: &[f64],
    max_conversions: f64,
) -> Vec<usize> {
    let mut out = Vec::new();
    let (mut ci, mut vi) = (0usize, 0usize);
    let mut total = 0.0;
    while ci < strata.len() && vi < geos.len() {
        let required = strata[ci];
        let added = geo_conversions[geos[vi]];
        if strata[vi] == required && total + added <= max_conversions {
            out.push(geos[vi]);
            total += added;
            ci += 1;
        }
        vi += 1;
    }
    out
}

/// `compute_mask_maximizing_conversions`: one greedy stretch per cell.
pub fn mask_maximizing_conversions(
    geos: &[usize],
    strata: &[u32],
    geo_conversions: &[f64],
    max_conversions_per_cell: f64,
    num_cells: u32,
) -> Vec<u32> {
    let n = geos.len();
    let k = num_cells as usize;
    let mut mask = vec![0u32; n];
    for i in 1..=k {
        let (lb, ub) = ((i - 1) * n / k, i * n / k);
        for g in greedy_one_cell(
            &geos[lb..ub],
            &strata[lb..ub],
            geo_conversions,
            max_conversions_per_cell,
        ) {
            mask[g] = i as u32;
        }
    }
    mask
}

fn min_geos_ok(mask: &[u32], cells: u32) -> bool {
    let n_control = mask.iter().filter(|&&c| c == 0).count();
    n_control >= 2 && (1..=cells).all(|c| mask.iter().filter(|&&m| m == c).count() >= 2)
}

/// `get_stratified_sampling_candidates`. `train` is the selection-training
/// response of every design geo; `forced_control[g]` keeps geo `g` in
/// control; `geo_strata[g]` is its stratum.
pub fn stratified_sampling(
    seed: u64,
    stream_tag: Stream,
    train: &Panel,
    forced_control: &[bool],
    geo_strata: &[u32],
    cfg: &CandidateConfig,
    slope_filters: &[SlopeFilter<'_>],
) -> Result<Masks> {
    let n_geo = train.n_geo();
    if forced_control.len() != n_geo || geo_strata.len() != n_geo {
        return Err(GeoError::Shape("geo flags don't match the panel".into()));
    }
    let geo_conversions = train.geo_totals();
    let total: f64 = geo_conversions.iter().sum();
    let filtered: Vec<usize> = (0..n_geo).filter(|&g| !forced_control[g]).collect();
    let nf = filtered.len();
    let f_strata: Vec<u32> = filtered.iter().map(|&g| geo_strata[g]).collect();
    let f_conv: Vec<f64> = filtered.iter().map(|&g| geo_conversions[g]).collect();
    let mut strata_values = f_strata.clone();
    strata_values.sort_unstable();
    strata_values.dedup();
    let counts: Vec<usize> = strata_values
        .iter()
        .map(|s| f_strata.iter().filter(|&&x| x == *s).count())
        .collect();
    let max_per_cell = cfg.max_conversions_percent * total / cfg.cell_count as f64;
    let pad_length = 10_000usize.max(cfg.n_candidates);

    let mut out = Masks::empty(n_geo);
    for retry in 0..cfg.max_retries {
        if out.len() >= cfg.n_candidates {
            break;
        }
        let mut srng = stream(seed, &[stream_tag as u64, retry as u64, 0]);
        let sobol = Sobol1d::scrambled(&mut srng, BITS).first(nf + pad_length);
        let batch: Vec<Option<Vec<u32>>> = (0..cfg.n_candidates)
            .into_par_iter()
            .map(|i| {
                let mut rng = stream(seed, &[stream_tag as u64, retry as u64, 1 + i as u64]);
                let offset = rng.random_range(0..pad_length - 1);
                let seq = stratum_sequence(offset, &counts, &sobol, nf);
                let mut perm: Vec<usize> = (0..nf).collect();
                perm.shuffle(&mut rng);
                let geos = stratified_geo_sequence(&seq, &perm, &f_strata);
                let strata: Vec<u32> = geos.iter().map(|&g| f_strata[g]).collect();
                let reduced = mask_maximizing_conversions(
                    &geos,
                    &strata,
                    &f_conv,
                    max_per_cell,
                    cfg.cell_count,
                );
                let mut mask = vec![0u32; n_geo];
                for (j, &g) in filtered.iter().enumerate() {
                    mask[g] = reduced[j];
                }
                let ok = min_geos_ok(&mask, cfg.cell_count)
                    && slope_filters
                        .iter()
                        .all(|f| slope_ok(&mask, train, f.spend, f.tolerance, f.cell));
                ok.then_some(mask)
            })
            .collect();
        for m in batch.into_iter().flatten() {
            out.push(&m);
        }
    }
    finish(out, cfg.n_candidates)
}

/// `get_random_candidates`. `geo_volume[g]` is geo `g`'s response over the
/// whole design data (the reference sums every date here, not only the
/// training period). `train` is used by the slope filters.
pub fn random_assignment(
    seed: u64,
    stream_tag: Stream,
    train: &Panel,
    geo_volume: &[f64],
    forced_control: &[bool],
    cfg: &CandidateConfig,
    slope_filters: &[SlopeFilter<'_>],
) -> Result<Masks> {
    let n_geo = train.n_geo();
    let mut n_treated = (n_geo as f64 * cfg.max_conversions_percent) as usize;
    let n_available = forced_control.iter().filter(|&&f| !f).count();
    if n_treated > n_available {
        n_treated = n_available;
    }
    let cells = cfg.cell_count;
    if 2 * cells as usize > n_treated {
        return Err(GeoError::NoValidCandidates(
            "Not enough geos to satisfy minimum treatment geos per cell constraint.".into(),
        ));
    }
    if n_geo - n_treated < 2 {
        return Err(GeoError::NoValidCandidates("Not enough geos.".into()));
    }
    let total_volume: f64 = geo_volume.iter().sum();
    let mut cell_ranks = Vec::with_capacity(cells as usize);
    let mut acc = 0.0;
    for _ in 0..cells {
        acc += n_treated as f64 / cells as f64;
        cell_ranks.push(acc);
    }
    let last = *cell_ranks.last().unwrap();
    let mut out = Masks::empty(n_geo);
    for retry in 0..cfg.max_retries {
        if out.len() >= cfg.n_candidates {
            break;
        }
        let batch: Vec<Option<Vec<u32>>> = (0..cfg.n_candidates)
            .into_par_iter()
            .map(|i| {
                let mut rng = stream(seed, &[stream_tag as u64, retry as u64, 1 + i as u64]);
                let scores: Vec<f64> = (0..n_geo)
                    .map(|g| {
                        let u: f64 = rng.random();
                        if forced_control[g] { 2.0 } else { u }
                    })
                    .collect();
                let mut order: Vec<usize> = (0..n_geo).collect();
                order.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap());
                let mut mask = vec![0u32; n_geo];
                for (rank, &g) in order.iter().enumerate() {
                    let r = rank as f64;
                    mask[g] = if r >= last {
                        0
                    } else {
                        cell_ranks.iter().position(|&c| r < c).unwrap() as u32 + 1
                    };
                }
                let treated: f64 = (0..n_geo)
                    .filter(|&g| mask[g] > 0)
                    .map(|g| geo_volume[g])
                    .sum();
                let ok = treated / total_volume <= cfg.max_conversions_percent
                    && slope_filters
                        .iter()
                        .all(|f| slope_ok(&mask, train, f.spend, f.tolerance, f.cell));
                ok.then_some(mask)
            })
            .collect();
        for m in batch.into_iter().flatten() {
            out.push(&m);
        }
    }
    finish(out, cfg.n_candidates)
}

fn finish(mut out: Masks, n: usize) -> Result<Masks> {
    if out.is_empty() {
        return Err(GeoError::NoValidCandidates(
            "Could not find enough valid candidates satisfying design constraints and/or slope \
             similarity criteria. Consider relaxing constraints."
                .into(),
        ));
    }
    out.truncate(n);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexsort_example_from_reference() {
        // get_stratified_geo_sequence docstring: stratum_seq [2, 2, 1, 0, 3, 2]
        // sorts to [3, 2, 0, 1, 5, 4]; identity geos with strata = their own
        // labels of the sorted sequence reproduce the ordering.
        let seq = [2, 2, 1, 0, 3, 2];
        let geos: Vec<usize> = (0..6).collect();
        let strata = [0, 1, 2, 2, 2, 3];
        let out = stratified_geo_sequence(&seq, &geos, &strata);
        let got: Vec<u32> = out.iter().map(|&g| strata[g]).collect();
        assert_eq!(got.to_vec(), seq.to_vec());
    }

    #[test]
    fn greedy_respects_cap_and_strata() {
        let geos = [0, 1, 2, 3, 4];
        let strata = [0, 1, 0, 1, 0];
        let conv = [5.0, 5.0, 100.0, 5.0, 5.0];
        let picked = greedy_one_cell(&geos, &strata, &conv, 16.0);
        assert_eq!(picked, vec![0, 1, 4]);
    }

    #[test]
    fn stratum_sequence_matches_intervals() {
        // [50, 25, 50, 75] -> intervals [0.25, 0.375, 0.625, 1.0]
        let s = stratum_sequence(0, &[50, 25, 50, 75], &[0.1, 0.3, 0.5, 0.99, 1.0], 5);
        assert_eq!(s, vec![0, 1, 2, 3, 0]);
    }
}

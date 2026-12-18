//! Input data and Meridian's pre-modelling transformations.
//!
//! Ported from google/meridian (Apache-2.0): `meridian/model/transformers.py`
//! (`KpiTransformer`, `MediaTransformer`, `CenteringAndScalingTransformer`),
//! `meridian/model/knots.py` (`l1_distance_weights`) and `meridian/model/media.py`
//! (ROI prior denominator). Every statistic is computed the way Meridian
//! computes it: population standard deviations (ddof = 0), medians of the
//! non-zero population-scaled media, and `divide_no_nan` for constant controls.

use serde::{Deserialize, Serialize};

use crate::config::{Knots, Likelihood, ModelConfig};
use crate::error::CoreError;

/// Dense model inputs. Arrays are row-major (C order), as numpy hands them over.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MmmInput {
    pub n_geos: usize,
    pub n_times: usize,
    pub n_channels: usize,
    pub n_controls: usize,
    /// (G, T) KPI. For a revenue KPI this is revenue.
    pub kpi: Vec<f64>,
    /// (G,) population.
    pub population: Vec<f64>,
    /// (G, T, M) media execution (impressions, or spend when there is no exposure data).
    pub media: Vec<f64>,
    /// (G, T, M) spend.
    pub spend: Vec<f64>,
    /// (G, T, C) controls.
    pub controls: Vec<f64>,
    /// (G, T) revenue per KPI unit. `None` for a revenue KPI (Meridian then uses ones).
    pub revenue_per_kpi: Option<Vec<f64>>,
    /// (G, T) true where an observation is held out of the likelihood.
    /// Held-out cells are known values set aside for evaluation: like
    /// Meridian's `holdout_id`, they still enter the KPI scaling.
    pub holdout: Option<Vec<bool>>,
    /// (G, T) false where the KPI was never observed (a dropout, not a zero).
    /// Unobserved cells leave the likelihood *and* the KPI scaling, and their
    /// KPI values are ignored (they may be NaN). Media and controls still
    /// flow through them, so adstock carries across. This is a deliberate
    /// departure from Meridian 2.1, which has no such mask (D127).
    #[serde(default)]
    pub kpi_observed: Option<Vec<bool>>,
}

/// Time-effect knots: `mu_t = sum_k weight[k, t] * knot_values[k]`, with at
/// most two non-zero weights per period.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnotInfo {
    pub n_knots: usize,
    pub locations: Vec<usize>,
    /// Per period: (left knot, weight, right knot, weight).
    pub per_time: Vec<(usize, f64, usize, f64)>,
}

impl KnotInfo {
    /// Meridian's `get_knot_info` for a geo model.
    pub fn new(n_times: usize, knots: Option<&Knots>) -> Result<Self, CoreError> {
        let locations: Vec<usize> = match knots {
            None => (0..n_times).collect(),
            Some(Knots::Count(k)) => {
                let k = *k;
                if k < 1 || k > n_times {
                    return Err(CoreError::Invalid(format!(
                        "knots must be between 1 and n_times ({n_times}), got {k}"
                    )));
                }
                // np.linspace(0, n_times - 1, k, dtype=int): truncation toward zero.
                if k == 1 {
                    vec![0]
                } else {
                    // numpy: y = arange(k) * (delta / div); y[-1] = stop; astype(int).
                    let step = (n_times - 1) as f64 / (k - 1) as f64;
                    (0..k)
                        .map(|i| {
                            if i == k - 1 {
                                n_times - 1
                            } else {
                                (i as f64 * step) as usize
                            }
                        })
                        .collect()
                }
            }
            Some(Knots::Locations(locs)) => {
                let mut l = locs.clone();
                l.sort_unstable();
                l.dedup();
                if l.is_empty() || l.iter().any(|&x| x >= n_times) {
                    return Err(CoreError::Invalid(
                        "knot locations must be non-empty and < n_times".into(),
                    ));
                }
                l
            }
        };
        let n_knots = locations.len();
        let per_time = if n_knots == 1 {
            vec![(0, 1.0, 0, 0.0); n_times]
        } else {
            l1_distance_weights(n_times, &locations)?
        };
        Ok(KnotInfo {
            n_knots,
            locations,
            per_time,
        })
    }

    /// Dense (K, T) weight matrix, for the Stan twin and tests.
    pub fn dense_weights(&self) -> Vec<f64> {
        let t = self.per_time.len();
        let mut w = vec![0.0; self.n_knots * t];
        for (ti, &(k0, w0, k1, w1)) in self.per_time.iter().enumerate() {
            w[k0 * t + ti] += w0;
            if w1 != 0.0 {
                w[k1 * t + ti] += w1;
            }
        }
        w
    }
}

/// Meridian's `knots.l1_distance_weights`.
fn l1_distance_weights(
    n_times: usize,
    locs: &[usize],
) -> Result<Vec<(usize, f64, usize, f64)>, CoreError> {
    if locs.len() <= 1 {
        return Err(CoreError::Invalid("need more than one knot".into()));
    }
    let mut out = Vec::with_capacity(n_times);
    for t in 0..n_times {
        if let Some(k) = locs.iter().position(|&l| l == t) {
            out.push((k, 1.0, k, 0.0));
        } else if t < locs[0] {
            out.push((0, 1.0, 0, 0.0));
        } else if t > locs[locs.len() - 1] {
            let k = locs.len() - 1;
            out.push((k, 1.0, k, 0.0));
        } else {
            // Left knot: last location below t.
            let left = locs.iter().rposition(|&l| l < t).expect("inside range");
            let ld = (t - locs[left]) as f64;
            let rd = (locs[left + 1] - t) as f64;
            let tot = ld + rd;
            out.push((left, rd / tot, left + 1, ld / tot));
        }
    }
    Ok(out)
}

/// Data after Meridian's transformations, laid out for the density kernels.
/// Media and controls are stored geo-major with time contiguous:
/// `media_scaled[(g * M + m) * T + t]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prepared {
    pub n_geos: usize,
    pub n_times: usize,
    pub n_channels: usize,
    pub n_controls: usize,
    /// (G, T) KPI after `KpiTransformer.forward`.
    pub kpi_scaled: Vec<f64>,
    /// (G, T) the KPI as counts, for count likelihoods (0 where unobserved);
    /// empty for the Normal likelihood.
    pub kpi_count: Vec<f64>,
    /// (G, T) ln Γ(y + 1) of `kpi_count` (the count pmf's constant).
    pub lgamma_count1: Vec<f64>,
    /// Mean and standard deviation of population-scaled KPI.
    pub kpi_pop_mean: f64,
    pub kpi_pop_std: f64,
    pub population: Vec<f64>,
    /// `population[g] * kpi_pop_std`: one unit of the scaled KPI in KPI units.
    pub outcome_scale: Vec<f64>,
    /// (G, M, T) media after `MediaTransformer.forward`.
    pub media_scaled: Vec<f64>,
    /// (M,) median of non-zero population-scaled media.
    pub media_median: Vec<f64>,
    /// (G, C, T) controls after `CenteringAndScalingTransformer.forward`.
    pub controls_scaled: Vec<f64>,
    pub controls_mean: Vec<f64>,
    pub controls_std: Vec<f64>,
    /// (G, T) revenue per KPI unit (ones for a revenue KPI).
    pub revenue_per_kpi: Vec<f64>,
    /// (M,) total spend per channel (what reported ROI is measured against).
    pub spend_total: Vec<f64>,
    /// (M,) the ROI prior's denominator: spend in the calibration period
    /// (`spend_total` when there is none; Meridian's `prior_denominator`).
    pub roi_denominator: Vec<f64>,
    /// (M,) true where the channel's calibration period leaves some periods out,
    /// so the prior's numerator needs the counterfactual media below.
    pub calibrated: Vec<bool>,
    /// (G, M, T) `media_scaled` with calibration-period media set to zero
    /// (Meridian's `prior_media_scaled_counterfactual`); empty when no channel is
    /// `calibrated`.
    pub media_scaled_cf: Vec<f64>,
    /// Total outcome (KPI × revenue per KPI), summed over geos and times with a known KPI.
    pub total_outcome: f64,
    /// (G, T) true where the observation enters the likelihood
    /// (not held out and KPI observed).
    pub observed: Vec<bool>,
    /// (G, T) false where the KPI is unobserved (excluded from scaling too).
    pub kpi_known: Vec<bool>,
    pub n_observed: usize,
    pub knots: KnotInfo,
    pub baseline_geo: usize,
    /// Adstock window: `min(max_lag + 1, n_times)`.
    pub window: usize,
    /// Region-specific seasonality's basis columns, P (0 without it; D626).
    pub n_season: usize,
    /// (T, P) row-major, each column centred over the periods.
    pub season_basis: Vec<f64>,
    /// Channel changepoints: number of intervals per channel (1 = static).
    pub cp_n_intervals: Vec<usize>,
    /// (M, T) row-major: interval index in `0..cp_n_intervals[m]` for each (channel, period).
    pub cp_interval: Vec<usize>,
    /// Channel indices `m` that have `cp_n_intervals[m] > 1` (in ascending order).
    pub cp_channels: Vec<usize>,
    /// Length M: starting offset into `cp_dev` for channel `m` (unused when static).
    pub cp_dev_offset: Vec<usize>,
    /// Total number of `cp_dev` parameters (`sum_{m in cp_channels} cp_n_intervals[m]`).
    pub cp_total_devs: usize,
}

fn mean_std(xs: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = xs.clone().count() as f64;
    let mean = xs.clone().sum::<f64>() / n;
    let var = xs.map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// numpy's median: the middle value, or the mean of the two middle values.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn check_len(name: &str, v: &[f64], n: usize) -> Result<(), CoreError> {
    if v.len() != n {
        return Err(CoreError::Invalid(format!(
            "{name} has {} values, expected {n}",
            v.len()
        )));
    }
    if let Some(x) = v.iter().find(|x| !x.is_finite()) {
        return Err(CoreError::Invalid(format!(
            "{name} contains a non-finite value ({x})"
        )));
    }
    Ok(())
}

impl Prepared {
    pub fn new(input: &MmmInput, cfg: &ModelConfig) -> Result<Self, CoreError> {
        let (g_n, t_n, m_n, c_n) = (
            input.n_geos,
            input.n_times,
            input.n_channels,
            input.n_controls,
        );
        if g_n < 2 {
            return Err(CoreError::Unsupported(
                "national models (one geo) are not supported yet".into(),
            ));
        }
        if t_n < 2 || m_n < 1 {
            return Err(CoreError::Invalid(
                "need at least two periods and one media channel".into(),
            ));
        }
        let known: Vec<bool> = match &input.kpi_observed {
            Some(k) => {
                if k.len() != g_n * t_n {
                    return Err(CoreError::Invalid("kpi_observed must be (G, T)".into()));
                }
                k.clone()
            }
            None => vec![true; g_n * t_n],
        };
        if input.kpi.len() != g_n * t_n {
            return Err(CoreError::Invalid(format!(
                "kpi has {} values, expected {}",
                input.kpi.len(),
                g_n * t_n
            )));
        }
        if let Some(i) = (0..g_n * t_n).find(|&i| known[i] && !input.kpi[i].is_finite()) {
            return Err(CoreError::Invalid(format!(
                "kpi contains a non-finite value ({}) in an observed cell",
                input.kpi[i]
            )));
        }
        check_len("population", &input.population, g_n)?;
        check_len("media", &input.media, g_n * t_n * m_n)?;
        check_len("spend", &input.spend, g_n * t_n * m_n)?;
        check_len("controls", &input.controls, g_n * t_n * c_n)?;
        if input.population.iter().any(|&p| p <= 0.0) {
            return Err(CoreError::Invalid("population must be positive".into()));
        }
        if input.media.iter().chain(&input.spend).any(|&x| x < 0.0) {
            return Err(CoreError::Invalid(
                "media and spend must be non-negative".into(),
            ));
        }
        let rpk = match &input.revenue_per_kpi {
            Some(r) => {
                check_len("revenue_per_kpi", r, g_n * t_n)?;
                r.clone()
            }
            None => vec![1.0; g_n * t_n],
        };
        let observed: Vec<bool> = match &input.holdout {
            Some(h) => {
                if h.len() != g_n * t_n {
                    return Err(CoreError::Invalid("holdout must be (G, T)".into()));
                }
                h.iter().map(|&x| !x).collect()
            }
            None => vec![true; g_n * t_n],
        };
        let observed: Vec<bool> = observed.iter().zip(&known).map(|(&o, &k)| o && k).collect();
        let n_observed = observed.iter().filter(|&&o| o).count();
        if n_observed == 0 {
            return Err(CoreError::Invalid(
                "every observation is held out or unobserved".into(),
            ));
        }

        // KpiTransformer: population scaling, then centre and scale by the
        // mean and (population) standard deviation over all geos and times
        // with a known KPI (every cell when nothing is unobserved, as in Meridian).
        let pop = &input.population;
        let pop_kpi: Vec<f64> = (0..g_n * t_n)
            .map(|i| {
                if known[i] {
                    input.kpi[i] / pop[i / t_n]
                } else {
                    0.0
                }
            })
            .collect();
        let known_kpi: Vec<f64> = (0..g_n * t_n)
            .filter(|&i| known[i])
            .map(|i| pop_kpi[i])
            .collect();
        let (kpi_pop_mean, kpi_pop_std) = mean_std(known_kpi.iter().copied());
        if kpi_pop_std <= 0.0 {
            return Err(CoreError::Invalid("KPI has no variation".into()));
        }
        // Unobserved cells get 0 on the scaled axis; they never enter the likelihood.
        let kpi_scaled: Vec<f64> = (0..g_n * t_n)
            .map(|i| {
                if known[i] {
                    (pop_kpi[i] - kpi_pop_mean) / kpi_pop_std
                } else {
                    0.0
                }
            })
            .collect();
        let outcome_scale: Vec<f64> = pop.iter().map(|&p| p * kpi_pop_std).collect();
        let (kpi_count, lgamma_count1) = if cfg.likelihood == Likelihood::Normal {
            (Vec::new(), Vec::new())
        } else {
            if let Some(i) = (0..g_n * t_n)
                .find(|&i| known[i] && !(input.kpi[i] >= 0.0 && input.kpi[i].fract() == 0.0))
            {
                return Err(CoreError::Invalid(format!(
                    "a count likelihood needs whole, non-negative KPI values; cell {i} is {}",
                    input.kpi[i]
                )));
            }
            let y: Vec<f64> = (0..g_n * t_n)
                .map(|i| if known[i] { input.kpi[i] } else { 0.0 })
                .collect();
            let lg = y.iter().map(|&v| crate::special::lgamma(v + 1.0)).collect();
            (y, lg)
        };

        // MediaTransformer: divide by population, then by the channel's median
        // non-zero population-scaled value.
        let mut media_median = vec![0.0; m_n];
        for (m, med) in media_median.iter_mut().enumerate() {
            let nz: Vec<f64> = (0..g_n * t_n)
                .map(|i| input.media[i * m_n + m] / pop[i / t_n])
                .filter(|&x| x != 0.0)
                .collect();
            if nz.is_empty() {
                return Err(CoreError::Invalid(format!(
                    "media channel {m} is all zeros"
                )));
            }
            *med = median(nz);
        }
        let mut media_scaled = vec![0.0; g_n * m_n * t_n];
        for g in 0..g_n {
            for t in 0..t_n {
                for m in 0..m_n {
                    let raw = input.media[(g * t_n + t) * m_n + m];
                    media_scaled[(g * m_n + m) * t_n + t] = raw / (pop[g] * media_median[m]);
                }
            }
        }

        // CenteringAndScalingTransformer for controls (no population scaling).
        let mut controls_mean = vec![0.0; c_n];
        let mut controls_std = vec![0.0; c_n];
        let mut controls_scaled = vec![0.0; g_n * c_n * t_n];
        for c in 0..c_n {
            let col = (0..g_n * t_n).map(|i| input.controls[i * c_n + c]);
            let (mu, sd) = mean_std(col);
            controls_mean[c] = mu;
            controls_std[c] = sd;
            for g in 0..g_n {
                for t in 0..t_n {
                    let raw = input.controls[(g * t_n + t) * c_n + c];
                    // divide_no_nan: a constant control becomes zero.
                    controls_scaled[(g * c_n + c) * t_n + t] =
                        if sd != 0.0 { (raw - mu) / sd } else { 0.0 };
                }
            }
        }

        let mut spend_total = vec![0.0; m_n];
        for i in 0..g_n * t_n {
            for (m, s) in spend_total.iter_mut().enumerate() {
                *s += input.spend[i * m_n + m];
            }
        }
        if let Some(m) = spend_total.iter().position(|&s| s <= 0.0) {
            return Err(CoreError::Invalid(format!(
                "media channel {m} has no spend; ROI priors need spend"
            )));
        }
        // ROI calibration periods (Meridian's `roi_calibration_period`).
        let (roi_denominator, calibrated, media_scaled_cf) = match &cfg.roi_calibration_period {
            None => (spend_total.clone(), vec![false; m_n], Vec::new()),
            Some(period) => {
                if period.len() != t_n * m_n {
                    return Err(CoreError::Invalid(format!(
                        "roi_calibration_period has {} values, expected (T, M) = {}",
                        period.len(),
                        t_n * m_n
                    )));
                }
                let mut den = vec![0.0; m_n];
                for g in 0..g_n {
                    for t in 0..t_n {
                        for m in 0..m_n {
                            if period[t * m_n + m] {
                                den[m] += input.spend[(g * t_n + t) * m_n + m];
                            }
                        }
                    }
                }
                if let Some(m) = den.iter().position(|&s| s <= 0.0) {
                    return Err(CoreError::Invalid(format!(
                        "media channel {m} has no spend in its ROI calibration period"
                    )));
                }
                let calibrated: Vec<bool> = (0..m_n)
                    .map(|m| (0..t_n).any(|t| !period[t * m_n + m]))
                    .collect();
                let mut cf = Vec::new();
                if calibrated.iter().any(|&c| c) {
                    cf = media_scaled.clone();
                    for g in 0..g_n {
                        for m in 0..m_n {
                            for t in 0..t_n {
                                if period[t * m_n + m] {
                                    cf[(g * m_n + m) * t_n + t] = 0.0;
                                }
                            }
                        }
                    }
                }
                (den, calibrated, cf)
            }
        };
        let total_outcome = (0..g_n * t_n)
            .filter(|&i| known[i])
            .map(|i| input.kpi[i] * rpk[i])
            .sum();

        let knots = KnotInfo::new(t_n, cfg.knots.as_ref())?;
        if knots.n_knots == t_n && cfg.knots.is_some() && g_n == 1 {
            return Err(CoreError::Invalid(
                "a national model needs fewer knots than periods".into(),
            ));
        }
        let baseline_geo = match cfg.baseline_geo {
            Some(b) if b < g_n => b,
            Some(b) => return Err(CoreError::Invalid(format!("baseline geo {b} out of range"))),
            // backend.argmax(population): the first maximum.
            None => {
                let mut best = 0;
                for (g, &p) in pop.iter().enumerate() {
                    if p > pop[best] {
                        best = g;
                    }
                }
                best
            }
        };

        let (n_season, season_basis) = match &cfg.geo_seasonality {
            None => (0, Vec::new()),
            Some(gs) => {
                let p = gs.n_terms;
                if p == 0 {
                    return Err(CoreError::Invalid(
                        "geo_seasonality needs at least one basis column".into(),
                    ));
                }
                check_len("geo_seasonality.basis", &gs.basis, t_n * p)?;
                let mut b = gs.basis.clone();
                for j in 0..p {
                    let mean = (0..t_n).map(|t| b[t * p + j]).sum::<f64>() / t_n as f64;
                    (0..t_n).for_each(|t| b[t * p + j] -= mean);
                    if b.iter().skip(j).step_by(p).all(|&v| v.abs() < 1e-12) {
                        return Err(CoreError::Invalid(format!(
                            "geo_seasonality.basis column {j} is constant over the periods"
                        )));
                    }
                }
                (p, b)
            }
        };

        let mut cp_n_intervals = vec![1usize; m_n];
        let mut cp_interval = vec![0usize; m_n * t_n];
        let mut cp_channels = Vec::new();
        let mut cp_dev_offset = vec![0usize; m_n];
        let mut cp_total_devs = 0usize;
        if let Some(cp_cfg) = &cfg.changepoints {
            if cp_cfg.per_channel.len() != m_n {
                return Err(CoreError::Invalid(format!(
                    "changepoints.per_channel has {} entries, expected {m_n}",
                    cp_cfg.per_channel.len()
                )));
            }
            for (m, raw_cps) in cp_cfg.per_channel.iter().enumerate() {
                if raw_cps.is_empty() {
                    continue;
                }
                let mut cps = raw_cps.clone();
                cps.sort_unstable();
                cps.dedup();
                if cps.iter().any(|&c| c == 0 || c >= t_n) {
                    return Err(CoreError::Invalid(format!(
                        "changepoints for channel {m} must lie strictly inside 1..{t_n}, got {cps:?}"
                    )));
                }
                let n_iv = cps.len() + 1;
                cp_n_intervals[m] = n_iv;
                cp_channels.push(m);
                cp_dev_offset[m] = cp_total_devs;
                cp_total_devs += n_iv;
                let mut iv = 0usize;
                for t in 0..t_n {
                    while iv < cps.len() && t >= cps[iv] {
                        iv += 1;
                    }
                    cp_interval[m * t_n + t] = iv;
                }
            }
        }

        Ok(Prepared {
            n_geos: g_n,
            n_times: t_n,
            n_channels: m_n,
            n_controls: c_n,
            kpi_scaled,
            kpi_count,
            lgamma_count1,
            kpi_pop_mean,
            kpi_pop_std,
            population: pop.clone(),
            outcome_scale,
            media_scaled,
            media_median,
            controls_scaled,
            controls_mean,
            controls_std,
            revenue_per_kpi: rpk,
            spend_total,
            roi_denominator,
            calibrated,
            media_scaled_cf,
            total_outcome,
            observed,
            kpi_known: known,
            n_observed,
            knots,
            baseline_geo,
            window: (cfg.max_lag + 1).min(t_n),
            n_season,
            season_basis,
            cp_n_intervals,
            cp_interval,
            cp_channels,
            cp_dev_offset,
            cp_total_devs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knot_weights_match_meridian() {
        // meridian knots_test: n_times=10, knots at [0, 4, 9].
        let w = l1_distance_weights(10, &[0, 4, 9]).unwrap();
        assert_eq!(w[0], (0, 1.0, 0, 0.0));
        assert_eq!(w[2], (0, 0.5, 1, 0.5));
        assert_eq!(w[4], (1, 1.0, 1, 0.0));
        let (k0, w0, k1, w1) = w[6];
        assert_eq!((k0, k1), (1, 2));
        assert!((w0 - 0.6).abs() < 1e-15 && (w1 - 0.4).abs() < 1e-15);
        // linspace(0, 9, 4, dtype=int) = [0, 3, 6, 9]
        let k = KnotInfo::new(10, Some(&Knots::Count(4))).unwrap();
        assert_eq!(k.locations, vec![0, 3, 6, 9]);
        // linspace(0, 103, 5, dtype=int) = [0, 25, 51, 77, 103]
        let k = KnotInfo::new(104, Some(&Knots::Count(5))).unwrap();
        assert_eq!(k.locations, vec![0, 25, 51, 77, 103]);
    }

    #[test]
    fn median_matches_numpy() {
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0, 2.0, 3.0]), 2.5);
    }
}

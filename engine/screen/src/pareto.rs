//! Robyn's model selection after the search (`robyn_pareto`, `R/pareto.R`;
//! `errors_scores` and `robyn_clusters`, `R/clusters.R`).
//!
//! 1. **Candidates**: models with MAPE.LIFT at or below its
//!    `calibration_constraint` quantile (0.1), NRMSE and DECOMP.RSSD at or
//!    below their 90% quantiles (R type-7 quantiles, NA removed).
//! 2. **Fronts**: on (NRMSE, DECOMP.RSSD) only, even with calibration (as
//!    Robyn): sort by both, peel off the points where the running minimum of
//!    DECOMP.RSSD improves, repeat. Models with identical objectives share
//!    the lower front.
//! 3. **Selection** ("auto"): the fewest fronts that hold at least
//!    `min_candidates` (100) models. Robyn stops with an error when the
//!    candidates are 100 or fewer and the search is uncalibrated; here that
//!    is a warning and every front is kept.
//! 4. **Error score**: min-max normalised NRMSE (test with time-series
//!    validation, else train), DECOMP.RSSD and MAPE.LIFT, weighted and
//!    combined as a Euclidean distance to zero. Robyn replaces an infinite
//!    error with `max(is.finite(x))`, which is 1 (TRUE), not the largest
//!    finite value; this keeps that.
//! 5. **Clustering** (Robyn's default `cluster_by = "hyperparameters"`): the
//!    selected models' hyperparameters, each min-max normalised (a constant
//!    column becomes 1, as `lares::normalize`), k-means for k = 1..min(n - 1,
//!    30); k is the largest whose drop in WSS share exceeds 0.06, clamped to
//!    [3, 10]; the top model of each cluster has the lowest error score
//!    within the clustered set. Robyn calls R's `kmeans` (Hartigan-Wong,
//!    one random start); this uses Lloyd's algorithm from random rows (one
//!    start, 10 iterations while choosing k, `limit` for the final fit),
//!    so clusters are comparable, not identical. Robyn's bootstrapped
//!    in-cluster ROI intervals are not ported.

use crate::rmath;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// The scores selection needs from each model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scores {
    #[serde(with = "crate::nf::f")]
    pub nrmse: f64,
    #[serde(with = "crate::nf::f")]
    pub nrmse_train: f64,
    #[serde(with = "crate::nf::f")]
    pub nrmse_test: f64,
    #[serde(with = "crate::nf::f")]
    pub decomp_rssd: f64,
    #[serde(with = "crate::nf::f")]
    pub mape: f64,
}

fn default_min_candidates() -> usize {
    100
}

fn default_constraint() -> f64 {
    0.1
}

fn default_balance() -> Vec<f64> {
    vec![1.0, 1.0, 1.0]
}

/// Selection settings (Robyn's `robyn_outputs` defaults).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParetoConfig {
    /// None: "auto".
    #[serde(default)]
    pub fronts: Option<usize>,
    #[serde(default = "default_min_candidates")]
    pub min_candidates: usize,
    #[serde(default = "default_constraint")]
    pub calibration_constraint: f64,
    #[serde(default)]
    pub ts_validation: bool,
    #[serde(default)]
    pub calibrated: bool,
    /// Error-score weights (NRMSE, DECOMP.RSSD, MAPE.LIFT).
    #[serde(default = "default_balance")]
    pub balance: Vec<f64>,
}

impl Default for ParetoConfig {
    fn default() -> Self {
        ParetoConfig {
            fronts: None,
            min_candidates: 100,
            calibration_constraint: 0.1,
            ts_validation: false,
            calibrated: false,
            balance: default_balance(),
        }
    }
}

/// What selection returns, per model and overall.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    /// Passed the quantile filter.
    pub candidate: Vec<bool>,
    /// Front rank (1 = best), None for non-candidates (or beyond a fixed
    /// number of fronts).
    pub front: Vec<Option<usize>>,
    /// Fronts kept.
    pub fronts: usize,
    /// Model indices in the kept fronts.
    pub selected: Vec<usize>,
    #[serde(with = "crate::nf::vec")]
    pub error_score: Vec<f64>,
    pub warnings: Vec<String>,
}

/// Robyn's `pareto_front(x, y, fronts)`: ranks for each point.
pub fn pareto_fronts(x: &[f64], y: &[f64], max_fronts: usize) -> Vec<Option<usize>> {
    let n = x.len();
    let mut order: Vec<usize> = (0..n).collect();
    // R's order() puts NA last; treat NaN as larger than everything.
    let key = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
    order.sort_by(|&a, &b| {
        key(x[a])
            .total_cmp(&key(x[b]))
            .then(key(y[a]).total_cmp(&key(y[b])))
    });
    let mut rank: Vec<Option<usize>> = vec![None; n];
    let mut left = order;
    let mut front = 1;
    while !left.is_empty() && front <= max_fronts {
        let mut cm = f64::INFINITY;
        let mut seen_first = false;
        let mut these = Vec::new();
        let mut rest = Vec::new();
        for &i in &left {
            // !duplicated(cummin(y)): the first point, then every point where
            // the running minimum changes.
            let v = key(y[i]);
            let new_min = v.min(cm);
            if !seen_first || new_min != cm {
                these.push(i);
                seen_first = true;
            } else {
                rest.push(i);
            }
            cm = new_min;
        }
        for &i in &these {
            rank[i] = Some(front);
        }
        left = rest;
        front += 1;
    }
    // merge(by = c(x, y)) then the lowest front per model: identical
    // objectives share the best front among them.
    let bits = |v: f64| if v == 0.0 { 0u64 } else { v.to_bits() };
    let mut best: std::collections::HashMap<(u64, u64), usize> = std::collections::HashMap::new();
    for i in 0..n {
        if let Some(r) = rank[i] {
            let e = best.entry((bits(x[i]), bits(y[i]))).or_insert(r);
            *e = (*e).min(r);
        }
    }
    (0..n)
        .map(|i| best.get(&(bits(x[i]), bits(y[i]))).copied())
        .collect()
}

/// R's `.min_max_norm` as `errors_scores` uses it (after infinities are
/// replaced): NaN becomes 1; a single value is returned as is.
fn min_max(x: &[f64]) -> Vec<f64> {
    let v: Vec<f64> = x
        .iter()
        .map(|&a| if a.is_nan() { 1.0 } else { a })
        .collect();
    if v.len() <= 1 {
        return v;
    }
    let a = v.iter().copied().fold(f64::INFINITY, f64::min);
    let b = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    v.iter()
        .map(|&t| {
            let r = (t - a) / (b - a);
            if r.is_nan() { 0.0 } else { r }
        })
        .collect()
}

/// Robyn's `errors_scores`.
pub fn error_scores(s: &[Scores], balance: &[f64], ts_validation: bool) -> Vec<f64> {
    let bsum: f64 = balance.iter().sum();
    let w: Vec<f64> = balance.iter().map(|b| b / bsum).collect();
    let col = |f: &dyn Fn(&Scores) -> f64| -> Vec<f64> {
        let raw: Vec<f64> = s.iter().map(f).collect();
        let any_finite = raw.iter().any(|v| v.is_finite());
        let fill = if any_finite { 1.0 } else { 0.0 };
        let fixed: Vec<f64> = raw
            .iter()
            .map(|&v| if v.is_infinite() { fill } else { v })
            .collect();
        min_max(&fixed)
    };
    let nr = col(&|m: &Scores| {
        if ts_validation {
            m.nrmse_test
        } else {
            m.nrmse_train
        }
    });
    let rs = col(&|m: &Scores| m.decomp_rssd);
    let mp = col(&|m: &Scores| m.mape);
    (0..s.len())
        .map(|i| ((w[0] * nr[i]).powi(2) + (w[1] * rs[i]).powi(2) + (w[2] * mp[i]).powi(2)).sqrt())
        .collect()
}

/// Steps 1 to 4 of the module docs.
pub fn select(s: &[Scores], cfg: &ParetoConfig) -> Selection {
    let n = s.len();
    let mut warnings = Vec::new();
    let mapes: Vec<f64> = s.iter().map(|m| m.mape).collect();
    let nrmses: Vec<f64> = s.iter().map(|m| m.nrmse).collect();
    let rssds: Vec<f64> = s.iter().map(|m| m.decomp_rssd).collect();
    let q_mape = rmath::quantile(&mapes, cfg.calibration_constraint);
    let q_nrmse = rmath::quantile(&nrmses, 0.9);
    let q_rssd = rmath::quantile(&rssds, 0.9);
    let candidate: Vec<bool> = s
        .iter()
        .map(|m| m.mape <= q_mape && m.nrmse <= q_nrmse && m.decomp_rssd <= q_rssd)
        .collect();
    let idx: Vec<usize> = (0..n).filter(|&i| candidate[i]).collect();
    let xs: Vec<f64> = idx.iter().map(|&i| s[i].nrmse).collect();
    let ys: Vec<f64> = idx.iter().map(|&i| s[i].decomp_rssd).collect();
    let ranks = pareto_fronts(&xs, &ys, cfg.fronts.unwrap_or(usize::MAX));
    let mut front = vec![None; n];
    for (k, &i) in idx.iter().enumerate() {
        front[i] = ranks[k];
    }
    let max_front = front.iter().flatten().copied().max().unwrap_or(0);
    let fronts = match cfg.fronts {
        Some(f) => f,
        None => {
            let ranked = front.iter().filter(|f| f.is_some()).count();
            if n > 1 && ranked <= cfg.min_candidates && !cfg.calibrated {
                warnings.push(format!(
                    "only {ranked} candidate models (Robyn stops below {} + 1): every front kept; \
                     run more iterations for a meaningful selection",
                    cfg.min_candidates
                ));
                max_front
            } else {
                let mut cum = 0usize;
                let mut pick = max_front;
                for f in 1..=max_front {
                    cum += front.iter().filter(|r| **r == Some(f)).count();
                    if cum >= cfg.min_candidates {
                        pick = f;
                        break;
                    }
                }
                pick
            }
        }
    };
    let selected: Vec<usize> = (0..n)
        .filter(|&i| front[i].is_some_and(|f| f <= fronts))
        .collect();
    let error_score = error_scores(s, &cfg.balance, cfg.ts_validation);
    Selection {
        candidate,
        front,
        fronts,
        selected,
        error_score,
        warnings,
    }
}

/// Clustering result over the selected models.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Clusters {
    pub k: usize,
    /// Cluster (1-based) of each clustered model, in the order given.
    pub cluster: Vec<usize>,
    /// Within-cluster sums of squares for k = 1..limit.
    pub wss: Vec<f64>,
    /// Positions (in the given order) of each cluster's top model.
    pub top: Vec<usize>,
}

fn normalise(cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    cols.iter()
        .map(|c| {
            let a = c.iter().copied().fold(f64::INFINITY, f64::min);
            let b = c.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if a == b {
                vec![1.0; c.len()]
            } else {
                c.iter().map(|v| (v - a) / (b - a)).collect()
            }
        })
        .collect()
}

fn kmeans(rows: &[Vec<f64>], k: usize, iters: usize, rng: &mut ChaCha8Rng) -> (Vec<usize>, f64) {
    let n = rows.len();
    let d = rows[0].len();
    // k distinct random rows as centres (R's default start).
    let mut pick: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = rng.random_range(i..n);
        pick.swap(i, j);
    }
    let mut centres: Vec<Vec<f64>> = pick[..k].iter().map(|&i| rows[i].clone()).collect();
    let dist =
        |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
    let mut assign = vec![usize::MAX; n];
    for _ in 0..iters.max(1) {
        let mut changed = false;
        for i in 0..n {
            let best = (0..k)
                .min_by(|&a, &b| {
                    dist(&rows[i], &centres[a]).total_cmp(&dist(&rows[i], &centres[b]))
                })
                .unwrap_or(0);
            if assign[i] != best {
                assign[i] = best;
                changed = true;
            }
        }
        for (c, centre) in centres.iter_mut().enumerate() {
            let members: Vec<usize> = (0..n).filter(|&i| assign[i] == c).collect();
            if members.is_empty() {
                continue;
            }
            for (t, v) in centre.iter_mut().enumerate().take(d) {
                *v = members.iter().map(|&i| rows[i][t]).sum::<f64>() / members.len() as f64;
            }
        }
        if !changed {
            break;
        }
    }
    let wss = (0..n).map(|i| dist(&rows[i], &centres[assign[i]])).sum();
    (assign, wss)
}

/// Step 5 of the module docs: `features` are columns (one per
/// hyperparameter), `scores` the clustered models' scores.
pub fn cluster(
    features: &[Vec<f64>],
    scores: &[Scores],
    cfg: &ParetoConfig,
    rng: &mut ChaCha8Rng,
) -> Option<Clusters> {
    let n = scores.len();
    if n < 4 || features.is_empty() {
        return None;
    }
    let cols = normalise(features);
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| cols.iter().map(|c| c[i]).collect())
        .collect();
    let limit = (n - 1).min(30);
    let total: f64 = cols
        .iter()
        .map(|c| {
            let m = rmath::mean(c);
            c.iter().map(|v| (v - m) * (v - m)).sum::<f64>()
        })
        .sum();
    let mut wss = vec![total];
    for k in 2..=limit {
        wss.push(kmeans(&rows, k, 10, rng).1);
    }
    let mut k = 0usize;
    for i in 1..wss.len() {
        let dif = wss[i - 1] / wss[0] - wss[i] / wss[0];
        if dif > 0.06 {
            k = k.max(i + 1);
        }
    }
    let k = k.clamp(3, 10).min(n);
    let (assign, _) = kmeans(&rows, k, limit, rng);
    let err = error_scores(scores, &cfg.balance, cfg.ts_validation);
    let mut top = Vec::new();
    for c in 0..k {
        if let Some(best) = (0..n)
            .filter(|&i| assign[i] == c)
            .min_by(|&a, &b| err[a].total_cmp(&err[b]))
        {
            top.push(best);
        }
    }
    Some(Clusters {
        k,
        cluster: assign.iter().map(|c| c + 1).collect(),
        wss,
        top,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn fronts_peel_like_robyn() {
        let x = [0.1, 0.2, 0.3, 0.15, 0.25, 0.1];
        let y = [0.5, 0.3, 0.1, 0.6, 0.4, 0.5];
        let r = pareto_fronts(&x, &y, usize::MAX);
        // front 1: (0.1, 0.5) [both copies], (0.2, 0.3), (0.3, 0.1)
        assert_eq!(r[0], Some(1));
        assert_eq!(r[5], Some(1));
        assert_eq!(r[1], Some(1));
        assert_eq!(r[2], Some(1));
        // the duplicate (0.1, 0.5) is peeled once, so its twin still sits in
        // the second pass, ahead of (0.15, 0.6)
        assert_eq!(r[4], Some(2));
        assert_eq!(r[3], Some(3));
    }

    #[test]
    fn error_score_uses_robyns_infinite_rule() {
        let mk = |n: f64, r: f64| Scores {
            nrmse: n,
            nrmse_train: n,
            nrmse_test: n,
            decomp_rssd: r,
            mape: 0.0,
        };
        let s = vec![mk(0.1, 0.2), mk(0.3, f64::INFINITY), mk(0.2, 0.6)];
        let e = error_scores(&s, &[1.0, 1.0, 1.0], false);
        // rssd: Inf -> 1, so min-max over (0.2, 1, 0.6) -> (0, 1, 0.5)
        let want = [
            0.0f64,
            ((1.0f64 / 3.0).powi(2) * 2.0).sqrt(),
            ((0.5f64 / 3.0).powi(2) * 2.0).sqrt(),
        ];
        for (a, b) in e.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{e:?}");
        }
    }

    #[test]
    fn clusters_find_separated_groups() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut f = vec![Vec::new(), Vec::new()];
        let mut sc = Vec::new();
        for g in 0..3 {
            for i in 0..20 {
                f[0].push(g as f64 * 10.0 + (i as f64 * 0.37).sin());
                f[1].push(g as f64 * -5.0 + (i as f64 * 0.91).cos());
                let v = 0.1 + 0.01 * i as f64;
                sc.push(Scores {
                    nrmse: v,
                    nrmse_train: v,
                    nrmse_test: v,
                    decomp_rssd: v,
                    mape: 0.0,
                });
            }
        }
        let c = cluster(&f, &sc, &ParetoConfig::default(), &mut rng).unwrap();
        assert!(c.k >= 3);
        assert_eq!(c.top.len(), c.k);
        // The three groups never share a cluster.
        for g in 0..3 {
            for h in g + 1..3 {
                assert_ne!(c.cluster[g * 20], c.cluster[h * 20]);
            }
        }
    }
}

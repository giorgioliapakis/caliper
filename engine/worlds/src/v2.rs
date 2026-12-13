//! World version 2 on top of the version 1 generator (see [`crate::funnel`]
//! for the funnel model). Version 1 worlds never reach this module, so their
//! numbers are unchanged.
//!
//! **Order of a run.** Media responses come from the version 1 code, with
//! halo targets' delivery first moved by the queries their sources create.
//! Then the first-stage inflow per geo and day is split into components
//! (baseline and each channel): for a marketplace by Aumann-Shapley
//! attribution of `demand * g(supply)`, otherwise the baseline and responses
//! as they are. Each component runs through the (linear) funnel, so the
//! components add up to the stage means exactly; observation noise comes
//! last. Truth totals run each channel's national inflow through the funnel
//! for `n_days + long_run_days` days, so lagged conversions after the last
//! day and cohort revenue are counted in the long-run truth.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeSet;

use crate::WorldError;
use crate::config::{
    ChannelTruth, HaloTruth, LongRunTruth, LoopChannelTruth, LoopTruth, Observation, Side,
    StageKind, StageTruth, StageUnit, WorldConfig,
};
use crate::funnel::{CountNoise, FunnelPlan, WARM_UP_DAYS, poisson_quantile};
use crate::rng::{Purpose, stream, uniform};
use crate::sim::{
    ContributionTable, KpiTable, NATIONAL_GEO_ID, PlatformTable, StageTable, V2_POLICY_KEYS, World,
};

/// Gauss-Legendre nodes and weights on [0, 1] (8 points).
const GL_NODES: [f64; 8] = [
    0.019_855_071_751_231_856,
    0.101_666_761_293_186_63,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_825,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_2,
];
const GL_WEIGHTS: [f64; 8] = [
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_24,
    0.156_853_322_938_943_64,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_64,
    0.111_190_517_226_687_24,
    0.050_614_268_145_188_13,
];

pub(crate) fn uses_v2(cfg: &WorldConfig) -> bool {
    cfg.uses_v2()
        || cfg.channels.iter().any(|c| {
            c.spend_policy
                .params
                .keys()
                .any(|k| V2_POLICY_KEYS.contains(&k.as_str()))
        })
}

/// The funnel a world runs: its own, or one stage named after the KPI.
pub(crate) fn funnel_plan(cfg: &WorldConfig) -> Result<FunnelPlan, WorldError> {
    match &cfg.funnel {
        Some(f) => FunnelPlan::from_config(f),
        None => Ok(FunnelPlan::single(&cfg.kpi_name, cfg.kpi_is_revenue)),
    }
}

pub(crate) fn validate(cfg: &WorldConfig) -> Result<(), WorldError> {
    let bad = |m: String| Err(WorldError::Invalid(m));
    if uses_v2(cfg) && cfg.world_version != "2" {
        return bad("funnels, halos, marketplaces, stage effects, platform reporting, KPI gaps, local flights and normalized geo multipliers need world_version \"2\"".into());
    }
    if cfg.world_version != "2" {
        return Ok(());
    }
    let funnel = funnel_plan(cfg)?;
    let Some(primary) = funnel.index(&cfg.kpi_name) else {
        return bad(format!(
            "kpi_name {:?} must be a funnel stage",
            cfg.kpi_name
        ));
    };
    if funnel.stages[primary].is_currency != cfg.kpi_is_revenue {
        return bad(format!(
            "kpi_is_revenue must match stage {:?}'s unit",
            cfg.kpi_name
        ));
    }
    let channels: BTreeSet<&str> = cfg.channels.iter().map(|c| c.channel_id.as_str()).collect();
    let geos: BTreeSet<&str> = cfg.geos.iter().map(|g| g.geo_id.as_str()).collect();
    for c in &cfg.channels {
        for (stage, roi) in &c.stage_roi {
            let Some(s) = funnel.index(stage) else {
                return bad(format!(
                    "channel {:?}: stage_roi names unknown stage {stage:?}",
                    c.channel_id
                ));
            };
            if s == 0 || funnel.stages[s].kind != StageKind::Conversion {
                return bad(format!(
                    "channel {:?}: stage_roi is for conversion stages after the first",
                    c.channel_id
                ));
            }
            if !(*roi >= 0.0 && roi.is_finite()) || c.true_roi <= 0.0 {
                return bad(format!(
                    "channel {:?}: stage_roi must be >= 0 and needs true_roi > 0",
                    c.channel_id
                ));
            }
        }
        if let Some(ids) = &c.geo_ids
            && (!c.has_geo || ids.is_empty() || ids.iter().any(|g| !geos.contains(g.as_str())))
        {
            return bad(format!(
                "channel {:?}: geo_ids needs a geo channel and known geos",
                c.channel_id
            ));
        }
        if c.side == Side::Supply && cfg.marketplace.is_none() {
            return bad(format!(
                "channel {:?} is supply-side but the world has no marketplace",
                c.channel_id
            ));
        }
        if let Some(r) = &c.reporting {
            if !c.has_geo {
                return bad(format!(
                    "channel {:?}: platform reporting needs a geo channel",
                    c.channel_id
                ));
            }
            for (name, v) in [
                ("coverage", r.coverage),
                ("organic_credit", r.organic_credit),
                ("threshold", r.threshold),
            ] {
                if !(v >= 0.0 && v.is_finite()) {
                    return bad(format!("channel {:?}: {name} must be >= 0", c.channel_id));
                }
            }
        }
    }
    if let Some(m) = &cfg.marketplace {
        let supply = cfg
            .channels
            .iter()
            .filter(|c| c.side == Side::Supply)
            .count();
        if supply == 0 || supply == cfg.channels.len() {
            return bad("a marketplace needs supply and demand channels".into());
        }
        if !((0.0..=2.0).contains(&m.supply_elasticity)
            && m.supply_media_share > 0.0
            && m.supply_media_share < 1.0)
        {
            return bad(
                "marketplace: supply_elasticity in [0, 2], supply_media_share in (0, 1)".into(),
            );
        }
    }
    let sources: BTreeSet<&str> = cfg.halos.iter().map(|h| h.source.as_str()).collect();
    for h in &cfg.halos {
        if !channels.contains(h.source.as_str()) || !channels.contains(h.target.as_str()) {
            return bad(format!(
                "halo {:?} -> {:?} names unknown channels",
                h.source, h.target
            ));
        }
        if h.source == h.target || sources.contains(h.target.as_str()) {
            return bad(format!(
                "halo target {:?} can't be its own or another halo's source",
                h.target
            ));
        }
        if !(h.strength >= 0.0 && h.strength.is_finite()) {
            return bad("halo strength must be >= 0".into());
        }
    }
    for gap in &cfg.kpi_gaps {
        if gap.days == 0 {
            return bad("kpi gap needs days >= 1".into());
        }
        for g in gap.geo_ids.iter().flatten() {
            if !geos.contains(g.as_str()) {
                return bad(format!("kpi gap references unknown geo {g:?}"));
            }
        }
        for s in gap.stages.iter().flatten() {
            if funnel.index(s).is_none() {
                return bad(format!("kpi gap references unknown stage {s:?}"));
            }
        }
    }
    Ok(())
}

fn sum2(x: &[Vec<f64>]) -> f64 {
    x.iter().flatten().sum()
}

/// Move halo targets' delivery with the queries their sources create, and
/// return what each source induced.
pub(crate) fn apply_halos(w: &World<'_>, delivered: &mut [Vec<Vec<f64>>]) -> Vec<HaloTruth> {
    let cfg = w.cfg;
    let idx = |id: &str| {
        cfg.channels
            .iter()
            .position(|c| c.channel_id == id)
            .expect("validated")
    };
    let mut out = Vec::new();
    for (ti, ch) in cfg.channels.iter().enumerate() {
        let halos: Vec<_> = cfg
            .halos
            .iter()
            .filter(|h| h.target == ch.channel_id)
            .collect();
        if halos.is_empty() {
            continue;
        }
        let plan = &w.channels[ti];
        let h_plan = plan.halo_plan.as_ref().expect("built for halo targets");
        let rels: Vec<Vec<Vec<f64>>> = halos
            .iter()
            .map(|h| {
                let si = idx(&h.source);
                w.channels[si].exposure_rel(&delivered[si])
            })
            .collect();
        let ng = h_plan.len();
        let n = w.n;
        let mut h_act = vec![vec![1.0; n]; ng];
        for (halo, rel) in halos.iter().zip(&rels) {
            for g in 0..ng {
                for t in 0..n {
                    h_act[g][t] += halo.strength * rel[g][t];
                }
            }
        }
        for g in 0..ng {
            for t in 0..n {
                delivered[ti][g][t] *= h_act[g][t] / h_plan[g][t];
            }
        }
        let resp = sum2(&plan.response(&delivered[ti], 1.0));
        let spend = sum2(&delivered[ti]);
        for (halo, rel) in halos.iter().zip(&rels) {
            let without: Vec<Vec<f64>> = (0..ng)
                .map(|g| {
                    (0..n)
                        .map(|t| {
                            let h = h_act[g][t];
                            delivered[ti][g][t] * (h - halo.strength * rel[g][t]) / h
                        })
                        .collect()
                })
                .collect();
            out.push(HaloTruth {
                source: halo.source.clone(),
                target: halo.target.clone(),
                induced_spend: spend - sum2(&without),
                induced_contribution: resp - sum2(&plan.response(&without, 1.0)),
            });
        }
    }
    out
}

/// What +1% of each halo source's delivery does to its targets' response, with
/// every calibrated scale held fixed: the target's multiplier `H` gains
/// `0.01 * strength * rel_src`, so its delivery scales by `H' / H`. Indexed by
/// source: `(target, change in the target's response)`. Targets are never
/// sources (validated), so first order is exact.
pub(crate) fn halo_marginals(
    w: &World<'_>,
    delivered: &[Vec<Vec<f64>>],
) -> Vec<Vec<(usize, Grid)>> {
    let cfg = w.cfg;
    let nc = cfg.channels.len();
    let idx = |id: &str| {
        cfg.channels
            .iter()
            .position(|c| c.channel_id == id)
            .expect("validated")
    };
    let mut out: Vec<Vec<(usize, Grid)>> = vec![Vec::new(); nc];
    if cfg.halos.is_empty() {
        return out;
    }
    let rels: Vec<Option<Grid>> = (0..nc)
        .map(|c| {
            cfg.halos
                .iter()
                .any(|h| h.source == cfg.channels[c].channel_id)
                .then(|| w.channels[c].exposure_rel(&delivered[c]))
        })
        .collect();
    for (ti, ch) in cfg.channels.iter().enumerate() {
        let halos: Vec<_> = cfg
            .halos
            .iter()
            .filter(|h| h.target == ch.channel_id)
            .collect();
        if halos.is_empty() {
            continue;
        }
        let plan = &w.channels[ti];
        let ng = delivered[ti].len();
        let n = w.n;
        let mut h_act = vec![vec![1.0; n]; ng];
        for h in &halos {
            let rel = rels[idx(&h.source)].as_ref().expect("source");
            for g in 0..ng {
                for t in 0..n {
                    h_act[g][t] += h.strength * rel[g][t];
                }
            }
        }
        let base = plan.response(&delivered[ti], 1.0);
        // One perturbation per source: duplicate source-target halos add their
        // strengths before saturation, as they do in `H`.
        let mut by_source: Vec<(usize, f64)> = Vec::new();
        for h in &halos {
            let si = idx(&h.source);
            match by_source.iter_mut().find(|(s, _)| *s == si) {
                Some((_, k)) => *k += h.strength,
                None => by_source.push((si, h.strength)),
            }
        }
        for (si, strength) in by_source {
            let rel = rels[si].as_ref().expect("source");
            let up: Grid = (0..ng)
                .map(|g| {
                    (0..n)
                        .map(|t| {
                            let hh = h_act[g][t];
                            delivered[ti][g][t] * (hh + 0.01 * strength * rel[g][t]) / hh
                        })
                        .collect()
                })
                .collect();
            let d: Grid = plan
                .response(&up, 1.0)
                .iter()
                .zip(&base)
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect())
                .collect();
            out[si].push((ti, d));
        }
    }
    out
}

pub(crate) struct V2Out {
    pub kpi: KpiTable,
    pub contributions: ContributionTable,
    pub stages: StageTable,
    pub stage_names: Vec<String>,
    pub platform: PlatformTable,
    pub truth_channels: Vec<ChannelTruth>,
    pub baseline_total: f64,
    pub kpi_total: f64,
    pub stage_truth: Vec<StageTruth>,
    pub long_run: Option<LongRunTruth>,
    pub halo_truth: Option<Vec<HaloTruth>>,
}

type Grid = Vec<Vec<f64>>;

/// First-stage inflow components: (baseline, per channel, per-channel change at +1% spend).
/// `perts[c]` is what +1% of channel `c` changes: `(channel, change in its response)`
/// for `c` itself and any halo targets it moves.
fn inflow_components(
    w: &World<'_>,
    responses: &[(Grid, Grid)],
    perts: &[Vec<(usize, &Grid)>],
) -> (Grid, Vec<Grid>, Vec<Grid>) {
    let cfg = w.cfg;
    let n = w.n;
    let ng = cfg.geos.len();
    let Some(m) = &cfg.marketplace else {
        let comps = responses.iter().map(|(r, _)| r.clone()).collect();
        let deltas = perts
            .iter()
            .map(|list| {
                let mut d = vec![vec![0.0; n]; ng];
                for (_, grid) in list {
                    for g in 0..ng {
                        for t in 0..n {
                            d[g][t] += grid[g][t];
                        }
                    }
                }
                d
            })
            .collect();
        return (w.baseline.clone(), comps, deltas);
    };
    let e = m.supply_elasticity;
    let share = m.supply_media_share;
    let supply: Vec<usize> = (0..cfg.channels.len())
        .filter(|&c| cfg.channels[c].side == Side::Supply)
        .collect();
    // Supply baseline per geo from the plan: media are `share` of planned supply.
    let mut s0 = vec![1.0; ng];
    let mut sbar = vec![1.0; ng];
    let mut planned_ms = vec![0.0; ng];
    for &c in &supply {
        let plan = &w.channels[c];
        for (g, row) in plan.response(&plan.planned, 1.0).iter().enumerate() {
            planned_ms[g] += row.iter().sum::<f64>() / n as f64;
        }
    }
    for g in 0..ng {
        if planned_ms[g] > 0.0 {
            s0[g] = (1.0 - share) / share * planned_ms[g];
            sbar[g] = s0[g] + planned_ms[g];
        }
    }
    let gf = |s: f64, g: usize| (s / sbar[g]).max(0.0).powf(e);
    let gp = |s: f64, g: usize| e / sbar[g] * (s / sbar[g]).max(1e-300).powf(e - 1.0);
    let mut base = vec![vec![0.0; n]; ng];
    let mut comps = vec![vec![vec![0.0; n]; ng]; cfg.channels.len()];
    let mut deltas = vec![vec![vec![0.0; n]; ng]; cfg.channels.len()];
    for g in 0..ng {
        for t in 0..n {
            let b = w.baseline[g][t];
            let (mut md, mut ms) = (0.0, 0.0);
            for (c, (r, _)) in responses.iter().enumerate() {
                if cfg.channels[c].side == Side::Supply {
                    ms += r[g][t];
                } else {
                    md += r[g][t];
                }
            }
            let s = s0[g] + ms;
            let total = (b + md) * gf(s, g);
            base[g][t] = b * gf(s0[g], g);
            let (mut i_d, mut i_s) = (0.0, 0.0);
            for (x, wt) in GL_NODES.iter().zip(GL_WEIGHTS) {
                let sl = s0[g] + x * ms;
                i_d += wt * gf(sl, g);
                i_s += wt * (b + x * md) * gp(sl, g);
            }
            let raw = md * i_d + ms * i_s;
            let fix = if raw > 0.0 {
                (total - base[g][t]) / raw
            } else {
                1.0
            };
            for (c, (r, _)) in responses.iter().enumerate() {
                comps[c][g][t] = if cfg.channels[c].side == Side::Supply {
                    r[g][t] * i_s * fix
                } else {
                    r[g][t] * i_d * fix
                };
                // +1% of `c` with every scale fixed: bookings move with the
                // demand and supply it (and the halo targets it moves) add.
                let (mut dd, mut ds) = (0.0, 0.0);
                for (j, grid) in &perts[c] {
                    if cfg.channels[*j].side == Side::Supply {
                        ds += grid[g][t];
                    } else {
                        dd += grid[g][t];
                    }
                }
                deltas[c][g][t] = (b + md + dd) * gf(s + ds, g) - total;
            }
        }
    }
    (base, comps, deltas)
}

pub(crate) fn finish(
    w: &World<'_>,
    delivered: &[Vec<Vec<f64>>],
    responses: Vec<(Grid, Grid)>,
    v1_truth: Vec<ChannelTruth>,
    halos: Vec<HaloTruth>,
    induced: &[Vec<(usize, Grid)>],
) -> Result<V2Out, WorldError> {
    let cfg = w.cfg;
    let n = w.n;
    let ng = cfg.geos.len();
    let nc = cfg.channels.len();
    let funnel = funnel_plan(cfg)?;
    let ns = funnel.stages.len();
    let primary = funnel.index(&cfg.kpi_name).expect("validated");
    let trivial = cfg.funnel.is_none() && cfg.marketplace.is_none();
    let spends: Vec<f64> = delivered.iter().map(|d| sum2(d)).collect();

    let own: Vec<Grid> = responses
        .iter()
        .map(|(r, up)| {
            r.iter()
                .zip(up)
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| b - a).collect())
                .collect()
        })
        .collect();
    let perts: Vec<Vec<(usize, &Grid)>> = (0..nc)
        .map(|c| {
            std::iter::once((c, &own[c]))
                .chain(induced[c].iter().map(|(t, d)| (*t, d)))
                .collect()
        })
        .collect();
    let (base_in, comps, deltas) = inflow_components(w, &responses, &perts);
    // Direct effects on later stages: a fixed multiple of the channel's response.
    let scales: Vec<Vec<f64>> = cfg
        .channels
        .iter()
        .map(|c| {
            funnel
                .stages
                .iter()
                .map(|s| c.stage_roi.get(&s.name).map_or(0.0, |r| r / c.true_roi))
                .collect()
        })
        .collect();
    let has_direct = scales.iter().flatten().any(|k| *k != 0.0);
    let direct_of = |x: &[f64], scale: &[f64]| -> Vec<Vec<f64>> {
        if !has_direct {
            return Vec::new();
        }
        scale
            .iter()
            .map(|k| {
                if *k == 0.0 {
                    Vec::new()
                } else {
                    x.iter().map(|v| k * v).collect()
                }
            })
            .collect()
    };

    // Expected values per geo: the world as run, and the baseline alone.
    let mut mu = vec![vec![Vec::new(); ng]; ns];
    let mut base_mu = vec![vec![Vec::new(); ng]; ns];
    let mut warm_cohorts: Vec<Vec<[f64; 2]>> = Vec::with_capacity(ng);
    for g in 0..ng {
        let mut contrib = vec![0.0; n];
        for comp in &comps {
            for t in 0..n {
                contrib[t] += comp[g][t];
            }
        }
        let inflow: Vec<f64> = (0..n).map(|t| base_in[g][t] + contrib[t]).collect();
        let mut direct = vec![Vec::new(); ns];
        if has_direct {
            for c in 0..nc {
                for s in 0..ns {
                    if scales[c][s] != 0.0 {
                        let d = &mut direct[s];
                        if d.is_empty() {
                            *d = vec![0.0; n];
                        }
                        for t in 0..n {
                            d[t] += scales[c][s] * responses[c].0[g][t];
                        }
                    }
                }
            }
        }
        // Warm start (funnel.rs): both runs share it, so contributions are unchanged.
        let (warm, level) = if cfg.funnel.is_some() {
            let k = n.min(28);
            (WARM_UP_DAYS, base_in[g][..k].iter().sum::<f64>() / k as f64)
        } else {
            (0, 0.0)
        };
        let (run, day0) = funnel.run_warm_with_cohorts(&inflow, &direct, n, warm, level);
        warm_cohorts.push(day0);
        let brun = funnel.run_warm(&base_in[g], &[], n, warm, level);
        for s in 0..ns {
            mu[s][g] = run[s].clone();
            base_mu[s][g] = brun[s].clone();
        }
    }

    // Per-channel contributions at the KPI stage, per geo.
    let simple = primary == 0 && funnel.organic.is_none();
    let mut contributions = ContributionTable::default();
    for c in 0..nc {
        for g in 0..ng {
            let row: Vec<f64> = if simple {
                comps[c][g].clone()
            } else {
                let d = direct_of(&responses[c].0[g], &scales[c]);
                funnel.run(&comps[c][g], &d, n).swap_remove(primary)
            };
            for (t, v) in row.iter().enumerate() {
                contributions.day.push(t as i32);
                contributions.geo.push(g as u32);
                contributions.channel.push(c as u32);
                contributions.value.push(*v);
            }
        }
    }

    // Observation, with common random numbers.
    let mut reported = vec![vec![Vec::new(); ng]; ns];
    let mut realised: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); ng]; ns];
    for s in 0..ns {
        let st = &funnel.stages[s];
        for (g, geo) in cfg.geos.iter().enumerate() {
            let m = &mu[s][g];
            let (real, rep): (Vec<f64>, Vec<f64>) = if st.kind == StageKind::Revenue {
                let real = funnel.revenue_of(s, &realised[s - 1][g], warm_cohorts[g][s]);
                let rep = real.iter().zip(&w.tracking).map(|(v, k)| v * k).collect();
                (real, rep)
            } else {
                match st.observation {
                    Observation::None => (
                        m.clone(),
                        m.iter().zip(&w.tracking).map(|(v, k)| v * k).collect(),
                    ),
                    Observation::Poisson | Observation::NegativeBinomial => {
                        let noise = CountNoise::new(cfg.seed, st, &geo.geo_id, n);
                        let real: Vec<f64> = (0..n).map(|t| noise.count(t, m[t])).collect();
                        let rep = (0..n)
                            .map(|t| {
                                if w.tracking[t] == 1.0 {
                                    real[t]
                                } else {
                                    noise.count(t, m[t] * w.tracking[t])
                                }
                            })
                            .collect();
                        (real, rep)
                    }
                }
            };
            realised[s][g] = real;
            reported[s][g] = rep;
        }
    }

    // What is observed: settled days, outside tracking gaps.
    let observed = |s: usize, g: usize, t: usize| -> bool {
        let st = &funnel.stages[s];
        if t + st.report_lag_days >= n && st.report_lag_days > 0 {
            return false;
        }
        !cfg.kpi_gaps.iter().any(|gap| {
            t >= gap.start_day
                && t < gap.start_day + gap.days
                && gap
                    .geo_ids
                    .as_ref()
                    .is_none_or(|ids| ids.contains(&cfg.geos[g].geo_id))
                && gap.stages.as_ref().is_none_or(|ss| ss.contains(&st.name))
        })
    };

    let mut stages = StageTable::default();
    for s in 0..ns {
        for g in 0..ng {
            for t in 0..n {
                stages.day.push(t as i32);
                stages.geo.push(g as u32);
                stages.stage.push(s as u32);
                stages.value.push(reported[s][g][t]);
                stages.true_value.push(mu[s][g][t]);
                stages.baseline.push(base_mu[s][g][t]);
                stages.observed.push(observed(s, g, t));
            }
        }
    }

    let mut kpi = KpiTable::default();
    let (mut baseline_total, mut kpi_total) = (0.0, 0.0);
    for g in 0..ng {
        for t in 0..n {
            let b = base_mu[primary][g][t];
            let tv = mu[primary][g][t];
            kpi.day.push(t as i32);
            kpi.geo.push(g as u32);
            kpi.baseline.push(b);
            kpi.true_value.push(tv);
            kpi.value.push(reported[primary][g][t]);
            baseline_total += b;
            kpi_total += tv;
        }
    }

    // Truth: each channel's national inflow through the funnel, past the last day.
    let horizon = if cfg.funnel.is_some() {
        funnel.long_run_days
    } else {
        0
    };
    let national = |grid: &Grid| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for row in grid {
            for t in 0..n {
                out[t] += row[t];
            }
        }
        out
    };
    // Long run is for the revenue stage, else the last count stage, else the first.
    let revenue_last = funnel.stages[ns - 1].kind == StageKind::Revenue;
    let long_stage = if revenue_last {
        ns - 1
    } else {
        (0..ns)
            .rev()
            .find(|&s| !funnel.stages[s].is_currency)
            .unwrap_or(0)
    };
    let mut stage_channels: Vec<Vec<ChannelTruth>> = vec![Vec::with_capacity(nc); ns];
    let mut long_channels = Vec::with_capacity(nc);
    let direct_funnel = funnel.organic.map(|_| FunnelPlan {
        organic: None,
        ..funnel.clone()
    });
    let mut loop_channels = Vec::new();
    for c in 0..nc {
        let id = cfg.channels[c].channel_id.clone();
        let spend = spends[c];
        // `resps`: (channel, response) pairs whose direct stage effects apply.
        let run_nat =
            |funnel: &FunnelPlan, inflow: &Grid, resps: &[(usize, &Grid)]| -> (Vec<f64>, f64) {
                let x = national(inflow);
                let mut d: Vec<Vec<f64>> = Vec::new();
                for (j, resp) in resps {
                    for (s, v) in direct_of(&national(resp), &scales[*j])
                        .into_iter()
                        .enumerate()
                    {
                        if v.is_empty() {
                            continue;
                        }
                        if d.len() <= s {
                            d.resize(s + 1, Vec::new());
                        }
                        if d[s].is_empty() {
                            d[s] = v;
                        } else {
                            d[s].iter_mut().zip(&v).for_each(|(a, b)| *a += b);
                        }
                    }
                }
                let out = funnel.run(&x, &d, n + horizon);
                let window: Vec<f64> = out.iter().map(|s| s[..n].iter().sum()).collect();
                let long = if revenue_last {
                    let paid: f64 = out[ns - 2].iter().sum();
                    paid * funnel.stages[ns - 1].value_per_unit(horizon.max(1))
                } else {
                    out[long_stage].iter().sum()
                };
                (window, long)
            };
        let (win, long) = run_nat(&funnel, &comps[c], &[(c, &responses[c].0)]);
        // +1% of `c`, scales fixed: its own response and the halo targets it moves.
        let (dwin, dlong) = run_nat(&funnel, &deltas[c], &perts[c]);
        let per = |x: f64| if spend > 0.0 { x / spend } else { 0.0 };
        let marg = |x: f64| if spend > 0.0 { x / (0.01 * spend) } else { 0.0 };
        // The growth loop's share (D230): the same runs with the loop switched off
        // for this channel's own units (linear, so the rest is what the loop adds).
        if let Some(df) = &direct_funnel {
            let (win_d, long_d) = run_nat(df, &comps[c], &[(c, &responses[c].0)]);
            let (_, dlong_d) = run_nat(df, &deltas[c], &perts[c]);
            loop_channels.push(LoopChannelTruth {
                channel_id: cfg.channels[c].channel_id.clone(),
                spend,
                direct: long_d,
                looped: long - long_d,
                direct_roi: per(long_d),
                direct_mroi: marg(dlong_d),
                multiplier: if long_d > 0.0 { long / long_d } else { 1.0 },
                kpi_direct: win_d[primary],
                kpi_looped: win[primary] - win_d[primary],
            });
        }
        for s in 0..ns {
            stage_channels[s].push(ChannelTruth {
                channel_id: id.clone(),
                roi: per(win[s]),
                mroi: marg(dwin[s]),
                contribution: win[s],
                spend,
            });
        }
        long_channels.push(ChannelTruth {
            channel_id: id,
            roi: per(long),
            mroi: marg(dlong),
            contribution: long,
            spend,
        });
    }
    let stage_truth: Vec<StageTruth> = (0..ns)
        .map(|s| StageTruth {
            stage: funnel.stages[s].name.clone(),
            unit: if funnel.stages[s].is_currency {
                StageUnit::Currency
            } else {
                StageUnit::Count
            },
            channels: stage_channels[s].clone(),
            baseline_total: base_mu[s].iter().flatten().sum(),
            kpi_total: mu[s].iter().flatten().sum(),
        })
        .collect();
    let truth_channels = if trivial {
        v1_truth
    } else {
        stage_channels[primary].clone()
    };
    let growth_loop = funnel.organic.map(|(src, strength, q)| {
        let gain = strength
            * funnel.stages[1..=src]
                .iter()
                .map(|s| s.rate)
                .product::<f64>();
        LoopTruth {
            source_stage: funnel.stages[src].name.clone(),
            gain,
            mean_lag_days: 1.0 / (1.0 - q),
            multiplier: 1.0 / (1.0 - gain),
            channels: loop_channels,
        }
    });
    let long_run = cfg.funnel.as_ref().map(|_| LongRunTruth {
        stage: funnel.stages[long_stage].name.clone(),
        unit: if funnel.stages[long_stage].is_currency {
            StageUnit::Currency
        } else {
            StageUnit::Count
        },
        horizon_days: horizon,
        channels: long_channels,
        growth_loop,
    });

    // Platform-reported first-stage conversions.
    let mut platform = PlatformTable::default();
    for (c, ch) in cfg.channels.iter().enumerate() {
        let Some(r) = &ch.reporting else { continue };
        let plan = &w.channels[c];
        let rel = plan.exposure_rel(&delivered[c]);
        for (g, geo) in cfg.geos.iter().enumerate() {
            let mut rng = stream(cfg.seed, Purpose::Reporting, &geo.geo_id, &ch.channel_id);
            for t in 0..n {
                let u = uniform(&mut rng);
                if t < plan.launch {
                    continue;
                }
                let truth = comps[c][g][t];
                let claimed = r.organic_credit * base_in[g][t] * rel[g][t].min(1.0);
                let mut k = poisson_quantile(u, r.coverage * (truth + claimed));
                if k < r.threshold {
                    k = 0.0;
                }
                platform.day.push(t as i32);
                platform.geo.push(g as u32);
                platform.channel.push(c as u32);
                platform.reported.push(k);
                platform.true_incremental.push(truth);
            }
        }
    }

    debug_assert!(cfg.geos.iter().all(|g| g.geo_id != NATIONAL_GEO_ID));
    Ok(V2Out {
        kpi,
        contributions,
        stages,
        stage_names: funnel.stages.iter().map(|s| s.name.clone()).collect(),
        platform,
        truth_channels,
        baseline_total,
        kpi_total,
        stage_truth,
        long_run,
        halo_truth: if halos.is_empty() { None } else { Some(halos) },
    })
}

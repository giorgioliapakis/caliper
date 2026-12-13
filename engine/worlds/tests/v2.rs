//! World version 2: funnels, counts, lags, cohorts, word of mouth, halos,
//! marketplaces, platform reporting, gaps and local flights.

use caliper_worlds::{Intervention, WorldConfig, WorldOutput, simulate};
use proptest::prelude::*;

fn world(extra: serde_json::Value) -> WorldConfig {
    let mut base = serde_json::json!({
        "world_version": "2",
        "world_id": "v2",
        "seed": 11,
        "start_date": "2024-01-01",
        "n_days": 240,
        "kpi_name": "signups",
        "kpi_is_revenue": false,
        "geos": (0..6).map(|i| serde_json::json!({
            "geo_id": format!("G{i}"), "name": format!("Geo {i}"), "population": 100_000 * (i + 1)
        })).collect::<Vec<_>>(),
        "channels": [
            {"channel_id": "tv", "platform": "offline", "has_geo": false, "mean_daily_spend": 4000.0,
             "true_roi": 0.05, "spend_policy": {"kind": "random_flights", "params": {}}},
            {"channel_id": "brand_search", "platform": "google", "mean_daily_spend": 800.0,
             "true_roi": 0.01, "spend_policy": {"kind": "demand_following", "params": {}}},
            {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 2500.0, "true_roi": 0.04,
             "stage_roi": {"paid": 0.002},
             "reporting": {"coverage": 0.4, "organic_credit": 0.1, "threshold": 2.0}}
        ],
        "halos": [{"source": "tv", "target": "brand_search", "strength": 0.5}],
        "baseline": {"level_per_capita": 0.0004},
        "funnel": {
            "stages": [
                {"name": "signups", "observation": "negative_binomial", "dispersion": 15.0},
                {"name": "paid", "rate": 0.06, "lag": {"family": "erlang", "mean_days": 14.0, "shape": 2},
                 "observation": "poisson", "report_lag_days": 7},
                {"name": "revenue", "kind": "revenue", "unit": "currency", "value": 40.0,
                 "retention": {"early_churn": 0.3, "monthly_churn": 0.04}}
            ],
            "organic": {"source_stage": "paid", "strength": 3.0, "mean_lag_days": 20.0},
            "long_run_days": 730
        },
        "kpi_gaps": [{"start_day": 100, "days": 5, "geo_ids": ["G1"]}]
    });
    let (b, e) = (base.as_object_mut().unwrap(), extra.as_object().unwrap());
    for (k, v) in e {
        b.insert(k.clone(), v.clone());
    }
    serde_json::from_value(base).unwrap()
}

fn holdout(ch: &str, geos: &[&str], start: usize, end: usize) -> Intervention {
    Intervention {
        channel_id: ch.into(),
        geo_ids: geos.iter().map(|g| g.to_string()).collect(),
        start_day: start,
        end_day: end,
        spend_multiplier: 0.0,
        leak_fraction: 0.0,
        label: None,
    }
}

/// Baseline + contributions = true value, per KPI row.
fn assert_additive(w: &WorldOutput) {
    let n = w.kpi.day.len();
    let mut sum = w.kpi.baseline.clone();
    let days = *w.kpi.day.iter().max().unwrap() as usize + 1;
    for i in 0..w.contributions.day.len() {
        let row = w.contributions.geo[i] as usize * days + w.contributions.day[i] as usize;
        sum[row] += w.contributions.value[i];
    }
    assert_eq!(sum.len(), n);
    for (i, (s, tv)) in sum.iter().zip(&w.kpi.true_value).enumerate() {
        assert!((s - tv).abs() <= 1e-9 * tv.abs().max(1.0), "row {i}");
    }
}

#[test]
fn version_1_config_marked_version_2_generates_the_same_numbers() {
    let mut cfg: WorldConfig = world(serde_json::json!({}));
    cfg.funnel = None;
    cfg.halos.clear();
    cfg.kpi_gaps.clear();
    cfg.kpi_name = "revenue".into();
    cfg.kpi_is_revenue = true;
    for c in &mut cfg.channels {
        c.stage_roi.clear();
        c.reporting = None;
    }
    let mut v1 = cfg.clone();
    v1.world_version = "1".into();
    let a = simulate(&v1, &[]).unwrap();
    let b = simulate(&cfg, &[]).unwrap();
    assert_eq!(a.media, b.media);
    assert_eq!(a.kpi, b.kpi);
    assert_eq!(a.contributions, b.contributions);
    assert_eq!(a.truth.channels, b.truth.channels);
    assert_eq!(a.truth.kpi_total, b.truth.kpi_total);
    assert_eq!(b.stage_names, vec!["revenue".to_string()]);
    assert_eq!(b.stages.value, b.kpi.value);
}

#[test]
fn version_2_features_need_version_2() {
    let mut cfg = world(serde_json::json!({}));
    cfg.world_version = "1".into();
    assert!(simulate(&cfg, &[]).is_err());
}

#[test]
fn normalized_geo_multipliers_make_the_level_national() {
    let flat = |het: f64, norm: bool| {
        let mut cfg = world(serde_json::json!({
            "funnel": null, "halos": [], "kpi_gaps": [],
            "baseline": {"level_per_capita": 0.0004, "trend_per_year": 0.0, "weekly_amplitude": 0.0,
                         "yearly_amplitude": 0.0, "noise_sd": 0.0, "geo_heterogeneity": het,
                         "normalize_geo_multipliers": norm}
        }));
        cfg.kpi_is_revenue = true;
        for c in &mut cfg.channels {
            c.stage_roi.clear();
            c.reporting = None;
        }
        simulate(&cfg, &[]).unwrap().truth.baseline_total
    };
    let level = flat(0.0, false);
    let raw = flat(0.8, false);
    let normalized = flat(0.8, true);
    assert!(
        (normalized / level - 1.0).abs() < 1e-12,
        "{normalized} vs {level}"
    );
    assert!(
        (raw / level - 1.0).abs() > 0.01,
        "six geos at sd 0.8 should miss the level"
    );
    let mut v1 = world(
        serde_json::json!({"funnel": null, "halos": [], "kpi_gaps": [],
        "baseline": {"level_per_capita": 0.0004, "normalize_geo_multipliers": true}}),
    );
    v1.world_version = "1".into();
    for c in &mut v1.channels {
        c.stage_roi.clear();
        c.reporting = None;
    }
    assert!(
        simulate(&v1, &[]).is_err(),
        "normalizing needs world version 2"
    );
}

#[test]
fn counts_are_integers_and_truth_is_additive() {
    let w = simulate(&world(serde_json::json!({})), &[]).unwrap();
    assert!(w.kpi.value.iter().all(|v| *v >= 0.0 && v.fract() == 0.0));
    assert_additive(&w);
    let stages = w.truth.stages.as_ref().unwrap();
    assert_eq!(stages.len(), 3);
    // KPI truth is the first stage's.
    assert_eq!(w.truth.channels, stages[0].channels);
    // Word of mouth: channels bring more signups than their planned direct ROI.
    let tv = &w.truth.channels[0];
    assert!(tv.roi > 0.05, "tv roi {}", tv.roi);
    // Long run includes revenue after the window: above the in-window revenue.
    let long = w.truth.long_run.as_ref().unwrap();
    assert_eq!(long.stage, "revenue");
    for (l, s) in long.channels.iter().zip(&stages[2].channels) {
        assert!(l.contribution > 2.0 * s.contribution, "{}", l.channel_id);
    }
}

#[test]
fn report_lag_and_gaps_are_unobserved() {
    let w = simulate(&world(serde_json::json!({})), &[]).unwrap();
    let n = 240;
    for i in 0..w.stages.day.len() {
        let (s, g, t) = (w.stages.stage[i], w.stages.geo[i], w.stages.day[i] as usize);
        let lagged = s == 1 && t >= n - 7;
        let gap = g == 1 && (100..105).contains(&t);
        assert_eq!(
            w.stages.observed[i],
            !(lagged || gap),
            "stage {s} geo {g} day {t}"
        );
    }
}

#[test]
fn tv_creates_brand_search_spend_but_not_its_credit() {
    let cfg = world(serde_json::json!({}));
    let base = simulate(&cfg, &[]).unwrap();
    let off = simulate(&cfg, &[holdout("tv", &["NATIONAL"], 120, 150)]).unwrap();
    let bs = |w: &WorldOutput, lo: i32, hi: i32| -> f64 {
        (0..w.media.day.len())
            .filter(|&i| w.media.channel[i] == 1 && (lo..hi).contains(&w.media.day[i]))
            .map(|i| w.media.spend[i])
            .sum()
    };
    assert!(bs(&off, 125, 150) < 0.8 * bs(&base, 125, 150));
    assert_eq!(bs(&off, 0, 120), bs(&base, 0, 120));
    let halo = &base.truth.halos.as_ref().unwrap()[0];
    assert!(halo.induced_spend > 0.0 && halo.induced_contribution > 0.0);
    // Brand search's own truth stays its (small) causal effect.
    let bs_roi = base.truth.stages.as_ref().unwrap()[0].channels[1].roi;
    assert!(bs_roi < 0.02, "{bs_roi}");
}

#[test]
fn platform_reports_differ_from_truth_and_respect_the_threshold() {
    let w = simulate(&world(serde_json::json!({})), &[]).unwrap();
    let p = &w.platform;
    assert!(!p.day.is_empty());
    assert!(p.reported.iter().all(|r| *r == 0.0 || *r >= 2.0));
    let rep: f64 = p.reported.iter().sum();
    let tru: f64 = p.true_incremental.iter().sum();
    assert!(rep > 0.0 && (rep / tru - 1.0).abs() > 0.02, "{rep} {tru}");
}

#[test]
fn marketplace_contributions_add_up_and_supply_matters() {
    let cfg = world(serde_json::json!({
        "kpi_name": "bookings",
        "halos": [],
        "kpi_gaps": [],
        "marketplace": {"supply_elasticity": 0.5, "supply_media_share": 0.3},
        "channels": [
            {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 3000.0, "true_roi": 0.05},
            {"channel_id": "search", "platform": "google", "mean_daily_spend": 2000.0, "true_roi": 0.06},
            {"channel_id": "driver_ads", "platform": "meta", "mean_daily_spend": 1500.0,
             "true_roi": 0.02, "side": "supply"}
        ],
        "funnel": {"stages": [
            {"name": "bookings", "observation": "poisson"},
            {"name": "revenue", "kind": "revenue", "unit": "currency", "value": 12.0}
        ]}
    }));
    let w = simulate(&cfg, &[]).unwrap();
    assert_additive(&w);
    let supply = &w.truth.channels[2];
    assert!(supply.contribution > 0.0 && supply.mroi > 0.0);
    // Cutting supply ads lowers bookings too.
    let off = simulate(&cfg, &[holdout("driver_ads", &["NATIONAL"], 60, 200)]).unwrap();
    let total = |w: &WorldOutput| w.kpi.true_value.iter().sum::<f64>();
    assert!(total(&off) < total(&w));
    assert_eq!(off.kpi.baseline, w.kpi.baseline);
}

#[test]
fn local_flights_switch_geos_off() {
    let cfg = world(serde_json::json!({
        "halos": [],
        "channels": [
            {"channel_id": "local_radio", "platform": "offline", "mean_daily_spend": 3000.0, "true_roi": 0.05,
             "spend_policy": {"kind": "calendar", "params": {"geo_on_prob": 0.5, "geo_flight_days": 14.0}}},
            {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 2500.0, "true_roi": 0.04}
        ]
    }));
    let w = simulate(&cfg, &[]).unwrap();
    let zeros = (0..w.media.day.len())
        .filter(|&i| w.media.channel[i] == 0 && w.media.spend[i] == 0.0)
        .count();
    let rows = (0..w.media.day.len())
        .filter(|&i| w.media.channel[i] == 0)
        .count();
    let share = zeros as f64 / rows as f64;
    assert!((0.25..0.75).contains(&share), "{share}");
    let spend: f64 = (0..w.media.day.len())
        .filter(|&i| w.media.channel[i] == 0)
        .map(|i| w.media.spend[i])
        .sum();
    assert!((spend / 240.0 - 3000.0).abs() < 1e-6);
}

/// D231: a channel bought in one geo only, in one flight that ends.
#[test]
fn a_city_flight_runs_in_its_geo_and_window_only() {
    let cfg = world(serde_json::json!({
        "halos": [],
        "channels": [
            {"channel_id": "billboards", "platform": "offline", "mean_daily_spend": 900.0,
             "true_roi": 0.05, "launch_day": 60, "geo_ids": ["G3"],
             "spend_policy": {"kind": "random_flights",
                              "params": {"on_prob": 1.0, "flight_days": 3650.0, "level_sd": 0.0,
                                         "end_day": 150.0}}},
            {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 2500.0, "true_roi": 0.04}
        ]
    }));
    let w = simulate(&cfg, &[]).unwrap();
    let g3 = w.geo_ids.iter().position(|g| g == "G3").unwrap() as u32;
    let mut on = 0.0;
    for i in 0..w.media.day.len() {
        if w.media.channel[i] != 0 {
            continue;
        }
        let (d, s) = (w.media.day[i] as usize, w.media.spend[i]);
        if w.media.geo[i] != g3 || !(60..150).contains(&d) {
            assert_eq!(s, 0.0, "day {d} geo {}", w.media.geo[i]);
        } else {
            assert!(
                (s - 900.0).abs() < 1e-6 * 900.0 * 3.0,
                "constant level, jitter only: {s}"
            );
            on += s;
        }
    }
    assert!((on / 90.0 - 900.0).abs() < 1e-6, "mean over the flight");
    for i in 0..w.contributions.day.len() {
        if w.contributions.channel[i] == 0 && w.contributions.geo[i] != g3 {
            assert_eq!(w.contributions.value[i], 0.0);
        }
    }
    assert_additive(&w);
    let bad = world(serde_json::json!({"channels": [
        {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 10.0, "true_roi": 0.04,
         "geo_ids": ["NOPE"]}]}));
    assert!(simulate(&bad, &[]).is_err());
}

/// D231: `growth_per_year` compounds the planned spend; the mean is kept.
#[test]
fn growing_spend_compounds_and_keeps_its_mean() {
    let cfg = world(serde_json::json!({
        "n_days": 730,
        "halos": [],
        "channels": [
            {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 2000.0, "true_roi": 0.04,
             "spend_policy": {"kind": "calendar",
                              "params": {"burst": 0.0, "noise_sd": 0.0, "growth_per_year": 1.0}}}
        ]
    }));
    let w = simulate(&cfg, &[]).unwrap();
    let mut by_day = vec![0.0; 730];
    for i in 0..w.media.day.len() {
        by_day[w.media.day[i] as usize] += w.media.spend[i];
    }
    let mean = by_day.iter().sum::<f64>() / 730.0;
    assert!((mean - 2000.0).abs() < 1e-6);
    let first: f64 = by_day[..28].iter().sum();
    let year2: f64 = by_day[365..393].iter().sum();
    let want = 2f64.powf(365.0 / 365.25); // 365 days of a 365.25-day year
    assert!((year2 / first - want).abs() < 1e-9, "{}", year2 / first);
}

/// D230: the growth loop's split. Direct + looped = long-run contribution, the
/// realised multiplier is near 1 / (1 - k) when the horizon is long, and with the
/// loop off the long-run truth equals the direct part.
#[test]
fn growth_loop_truth_splits_direct_and_loop_value() {
    let cfg = world(serde_json::json!({}));
    let w = simulate(&cfg, &[]).unwrap();
    let lr = w.truth.long_run.as_ref().unwrap();
    let lp = lr.growth_loop.as_ref().unwrap();
    assert_eq!(lp.source_stage, "paid");
    assert!((lp.gain - 3.0 * 0.06).abs() < 1e-12 && (lp.multiplier - 1.0 / 0.82).abs() < 1e-12);
    for (c, l) in lr.channels.iter().zip(&lp.channels) {
        assert_eq!(c.channel_id, l.channel_id);
        assert!((l.direct + l.looped - c.contribution).abs() <= 1e-9 * c.contribution);
        assert!(l.looped > 0.0 && l.multiplier > 1.0 && l.multiplier <= lp.multiplier + 1e-9);
        assert!(
            l.multiplier > 0.9 * lp.multiplier,
            "{} vs {}",
            l.multiplier,
            lp.multiplier
        );
        assert!(l.direct_mroi > 0.0 && l.direct_mroi < c.mroi);
    }
    let mut off = cfg.clone();
    off.funnel
        .as_mut()
        .unwrap()
        .organic
        .as_mut()
        .unwrap()
        .strength = 0.0;
    let w0 = simulate(&off, &[]).unwrap();
    let lr0 = w0.truth.long_run.as_ref().unwrap();
    for (c0, l) in lr0.channels.iter().zip(&lp.channels) {
        assert!(
            (c0.contribution - l.direct).abs() <= 1e-9 * l.direct,
            "{}",
            c0.channel_id
        );
        assert!((c0.mroi - l.direct_mroi).abs() <= 1e-9 * l.direct_mroi.abs());
    }
    let mut none = cfg.clone();
    none.funnel.as_mut().unwrap().organic = None;
    assert!(
        simulate(&none, &[])
            .unwrap()
            .truth
            .long_run
            .unwrap()
            .growth_loop
            .is_none()
    );
}

#[test]
fn invalid_version_2_configs_are_refused() {
    let gain = world(serde_json::json!({"funnel": {"stages": [
        {"name": "signups"},
        {"name": "paid", "rate": 0.5}
    ], "organic": {"source_stage": "paid", "strength": 2.0}}}));
    assert!(simulate(&gain, &[]).is_err(), "explosive word of mouth");
    let mut kpi = world(serde_json::json!({}));
    kpi.kpi_name = "nope".into();
    assert!(simulate(&kpi, &[]).is_err());
    let mut cyc = world(serde_json::json!({}));
    cyc.halos.push(caliper_worlds::config::Halo {
        source: "brand_search".into(),
        target: "meta".into(),
        strength: 0.1,
    });
    assert!(simulate(&cyc, &[]).is_err(), "halo chains");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// D9 in version 2: an intervention changes only causal parts. Baselines
    /// are identical, and the change in expected KPI equals the change in
    /// contributions at every stage-row.
    #[test]
    fn common_random_numbers_hold_in_version_2(
        seed in 0u64..5_000,
        ch in 0usize..3,
        start in 0usize..200,
        len in 1usize..40,
    ) {
        let mut cfg = world(serde_json::json!({}));
        cfg.seed = seed;
        let id = cfg.channels[ch].channel_id.clone();
        let base = simulate(&cfg, &[]).unwrap();
        let iv = simulate(&cfg, &[holdout(&id, &["G0", "G3"], start, (start + len).min(240))]).unwrap();
        prop_assert_eq!(&base.kpi.baseline, &iv.kpi.baseline);
        prop_assert_eq!(&base.stages.baseline, &iv.stages.baseline);
        assert_additive(&base);
        assert_additive(&iv);
        // Counts move monotonically with the mean under a holdout (fixed uniforms).
        for i in 0..base.kpi.value.len() {
            if iv.kpi.true_value[i] <= base.kpi.true_value[i] {
                prop_assert!(iv.kpi.value[i] <= base.kpi.value[i]);
            }
        }
    }
}

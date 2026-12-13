use caliper_worlds::config::{
    AdstockFamily, Baseline, Break, BreakKind, Control, ControlName, Correlation, Params, Promo,
    SaturationFamily, SpendPolicy, SpendPolicyKind, WorldAdstock, WorldChannel, WorldGeo,
    WorldSaturation,
};
use caliper_worlds::{Intervention, NATIONAL_GEO_ID, WorldConfig, WorldOutput, simulate};
use proptest::prelude::*;

fn params(p: &[(&str, f64)]) -> Params {
    p.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

fn channel(id: &str, roi: f64) -> WorldChannel {
    WorldChannel {
        channel_id: id.into(),
        platform: "meta".into(),
        has_geo: true,
        mean_daily_spend: 1000.0,
        cpm: 10.0,
        ctr: 0.01,
        spend_policy: SpendPolicy::default(),
        adstock: WorldAdstock::default(),
        saturation: WorldSaturation::default(),
        true_roi: roi,
        launch_day: 0,
        effect_noise_sd: 0.0,
        cpm_noise_sd: 0.05,
        ctr_noise_sd: 0.1,
        stage_roi: Default::default(),
        side: Default::default(),
        reporting: None,
        geo_ids: None,
        response_policy: None,
    }
}

fn config(seed: u64) -> WorldConfig {
    let mut tv = channel("tv", 1.2);
    tv.platform = "offline".into();
    tv.has_geo = false;
    tv.adstock = WorldAdstock {
        family: AdstockFamily::WeibullPdf,
        params: params(&[("shape", 2.0), ("scale", 4.0)]),
        max_lag: 21,
    };
    tv.saturation = WorldSaturation {
        family: SaturationFamily::Tanh,
        params: params(&[("scale", 1.5)]),
    };
    let mut search = channel("search", 3.0);
    search.platform = "google".into();
    search.spend_policy = SpendPolicy {
        kind: SpendPolicyKind::DemandFollowing,
        params: params(&[("elasticity", 1.5)]),
    };
    search.launch_day = 20;
    let mut tiktok = channel("tiktok", 0.8);
    tiktok.effect_noise_sd = 0.3;
    tiktok.spend_policy = SpendPolicy {
        kind: SpendPolicyKind::RandomFlights,
        params: Params::new(),
    };
    tiktok.adstock = WorldAdstock {
        family: AdstockFamily::Delayed,
        params: params(&[("decay", 0.5), ("peak", 2.0)]),
        max_lag: 10,
    };
    let mut pmax = channel("pmax", 2.0);
    pmax.spend_policy = SpendPolicy {
        kind: SpendPolicyKind::BudgetCapped,
        params: Params::new(),
    };
    pmax.saturation = WorldSaturation {
        family: SaturationFamily::PiecewiseLinear,
        params: params(&[
            ("k0", 0.5),
            ("k1", 1.5),
            ("s0", 1.0),
            ("s1", 0.4),
            ("s2", 0.1),
        ]),
    };
    WorldConfig {
        world_version: "1".into(),
        world_id: "test".into(),
        seed,
        preset: None,
        start_date: "2024-01-01".into(),
        n_days: 120,
        kpi_name: "revenue".into(),
        kpi_is_revenue: true,
        currency: "USD".into(),
        geos: (0..5)
            .map(|i| WorldGeo {
                geo_id: format!("G{i}"),
                name: format!("Geo {i}"),
                population: 100_000 * (i + 1),
            })
            .collect(),
        channels: vec![channel("meta", 1.5), tv, search, tiktok, pmax],
        correlations: vec![Correlation {
            channels: vec!["meta".into(), "tiktok".into()],
            rho: 0.8,
        }],
        baseline: Baseline::default(),
        promos: vec![Promo {
            start_day: 30,
            days: 5,
            lift: 0.3,
            geo_ids: Some(vec!["G1".into()]),
        }],
        breaks: vec![
            Break {
                kind: BreakKind::LevelShift,
                day: 60,
                magnitude: 0.1,
                channel_id: None,
                geo_ids: None,
            },
            Break {
                kind: BreakKind::EffectDecay,
                day: 80,
                magnitude: -0.3,
                channel_id: Some("meta".into()),
                geo_ids: None,
            },
            Break {
                kind: BreakKind::TrackingChange,
                day: 90,
                magnitude: -0.2,
                channel_id: None,
                geo_ids: None,
            },
        ],
        controls: vec![
            Control {
                name: ControlName::PriceIndex,
                effect: -0.5,
                observed: true,
            },
            Control {
                name: ControlName::Weather,
                effect: 0.05,
                observed: false,
            },
            Control {
                name: ControlName::Holiday,
                effect: 0.2,
                observed: true,
            },
        ],
        funnel: None,
        halos: vec![],
        marketplace: None,
        kpi_gaps: vec![],
    }
}

fn holdout(ch: &str, geos: &[&str], start: usize, end: usize, m: f64, leak: f64) -> Intervention {
    Intervention {
        channel_id: ch.into(),
        geo_ids: geos.iter().map(|g| g.to_string()).collect(),
        start_day: start,
        end_day: end,
        spend_multiplier: m,
        leak_fraction: leak,
        label: None,
    }
}

fn channel_spend(w: &WorldOutput, ci: u32) -> f64 {
    w.media
        .spend
        .iter()
        .zip(&w.media.channel)
        .filter(|(_, c)| **c == ci)
        .map(|(s, _)| s)
        .sum()
}

#[test]
fn deterministic_and_seed_sensitive() {
    let a = simulate(&config(1), &[]).unwrap();
    let b = simulate(&config(1), &[]).unwrap();
    let c = simulate(&config(2), &[]).unwrap();
    assert_eq!(a, b);
    assert_ne!(a.kpi.true_value, c.kpi.true_value);
    assert_ne!(a.media.spend, c.media.spend);
}

#[test]
fn realised_roi_equals_true_roi_and_mean_spend_is_exact() {
    let cfg = config(7);
    let w = simulate(&cfg, &[]).unwrap();
    for (ci, (ch, t)) in cfg.channels.iter().zip(&w.truth.channels).enumerate() {
        assert!(
            (t.roi - ch.true_roi).abs() < 1e-9 * ch.true_roi.max(1.0),
            "{}",
            ch.channel_id
        );
        let contrib: f64 = w
            .contributions
            .value
            .iter()
            .zip(&w.contributions.channel)
            .filter(|(_, c)| **c == ci as u32)
            .map(|(v, _)| v)
            .sum();
        let spend = channel_spend(&w, ci as u32);
        assert!((contrib / spend - ch.true_roi).abs() < 1e-9);
        let active = (cfg.n_days - ch.launch_day) as f64;
        assert!(
            (spend / active - ch.mean_daily_spend).abs() < 1e-6,
            "{}",
            ch.channel_id
        );
        // Diminishing returns: marginal below average for concave curves.
        assert!(
            t.mroi <= t.roi * (1.0 + 1e-9),
            "{} mroi {} roi {}",
            ch.channel_id,
            t.mroi,
            t.roi
        );
    }
}

#[test]
fn launch_day_and_national_rows() {
    let cfg = config(3);
    let w = simulate(&cfg, &[]).unwrap();
    let search = 2u32;
    let first = w
        .media
        .day
        .iter()
        .zip(&w.media.channel)
        .filter(|(_, c)| **c == search)
        .map(|(d, _)| *d)
        .min()
        .unwrap();
    assert_eq!(first, 20);
    let tv = 1u32;
    let national = w
        .media_geo_ids
        .iter()
        .position(|g| g == NATIONAL_GEO_ID)
        .unwrap() as u32;
    assert!(
        w.media
            .geo
            .iter()
            .zip(&w.media.channel)
            .filter(|(_, c)| **c == tv)
            .all(|(g, _)| *g == national)
    );
    assert_eq!(
        w.media.channel.iter().filter(|c| **c == tv).count(),
        cfg.n_days
    );
    // Impressions follow the CPM up to small noise.
    for i in 0..w.media.spend.len() {
        if w.media.spend[i] > 0.0 {
            let cpm = w.media.spend[i] / w.media.impressions[i] * 1000.0;
            let nominal = cfg.channels[w.media.channel[i] as usize].cpm;
            assert!((cpm / nominal - 1.0).abs() < 0.3);
        }
    }
}

#[test]
fn tracking_change_moves_value_not_truth() {
    let w = simulate(&config(4), &[]).unwrap();
    for i in 0..w.kpi.day.len() {
        let ratio = w.kpi.value[i] / w.kpi.true_value[i];
        let expected = if w.kpi.day[i] >= 90 { 0.8 } else { 1.0 };
        assert!((ratio - expected).abs() < 1e-12);
    }
}

#[test]
fn zero_leak_holdout_without_adstock_zeroes_the_channel_there() {
    let mut cfg = config(5);
    cfg.channels[0].adstock = WorldAdstock {
        family: AdstockFamily::None,
        params: Params::new(),
        max_lag: 0,
    };
    let base = simulate(&cfg, &[]).unwrap();
    let w = simulate(&cfg, &[holdout("meta", &["G2", "G3"], 40, 70, 0.0, 0.0)]).unwrap();
    for i in 0..w.contributions.day.len() {
        let (d, g, c) = (
            w.contributions.day[i],
            w.contributions.geo[i],
            w.contributions.channel[i],
        );
        let inside = c == 0 && (g == 2 || g == 3) && (40..70).contains(&d);
        if inside {
            assert_eq!(w.contributions.value[i], 0.0);
        } else {
            assert_eq!(w.contributions.value[i], base.contributions.value[i]);
        }
    }
    assert_eq!(w.kpi.baseline, base.kpi.baseline);
}

#[test]
fn leak_fraction_keeps_that_share_of_delivery() {
    let cfg = config(6);
    let base = simulate(&cfg, &[]).unwrap();
    let w = simulate(&cfg, &[holdout("meta", &["G1"], 10, 50, 0.0, 0.1)]).unwrap();
    for i in 0..w.media.day.len() {
        let inside =
            w.media.channel[i] == 0 && w.media.geo[i] == 1 && (10..50).contains(&w.media.day[i]);
        let expect = if inside { 0.1 } else { 1.0 };
        assert!((w.media.spend[i] - expect * base.media.spend[i]).abs() < 1e-9);
        assert!((w.media.impressions[i] - expect * base.media.impressions[i]).abs() < 1e-6);
    }
}

#[test]
fn rejects_unknown_references_and_fields() {
    let cfg = config(1);
    assert!(simulate(&cfg, &[holdout("nope", &["G1"], 0, 5, 0.0, 0.0)]).is_err());
    assert!(simulate(&cfg, &[holdout("meta", &["ZZ"], 0, 5, 0.0, 0.0)]).is_err());
    let mut bad = cfg.clone();
    bad.channels[0]
        .spend_policy
        .params
        .insert("wobble".into(), 1.0);
    assert!(simulate(&bad, &[]).is_err());
    let json = serde_json::to_value(&cfg).unwrap();
    let mut extra = json.clone();
    extra["surprise"] = serde_json::json!(1);
    assert!(serde_json::from_value::<WorldConfig>(extra).is_err());
    assert_eq!(serde_json::from_value::<WorldConfig>(json).unwrap(), cfg);
}

#[test]
fn adversarial_correlation_is_high() {
    let mut cfg = config(9);
    cfg.n_days = 365;
    for c in [0usize, 3] {
        cfg.channels[c].spend_policy = SpendPolicy {
            kind: SpendPolicyKind::DemandFollowing,
            params: params(&[("noise_sd", 0.05)]),
        };
        cfg.channels[c].launch_day = 0;
    }
    cfg.correlations = vec![Correlation {
        channels: vec!["meta".into(), "tiktok".into()],
        rho: 0.99,
    }];
    let w = simulate(&cfg, &[]).unwrap();
    let daily = |ci: u32| {
        let mut v = vec![0.0; cfg.n_days];
        for i in 0..w.media.day.len() {
            if w.media.channel[i] == ci {
                v[w.media.day[i] as usize] += w.media.spend[i];
            }
        }
        v
    };
    let (a, b) = (daily(0), daily(3));
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let (ma, mb) = (mean(&a), mean(&b));
    let cov: f64 = a.iter().zip(&b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    let rho = cov / (va * vb).sqrt();
    assert!(rho > 0.97, "rho {rho}");
}

fn crn_holds(seed: u64, ivs: &[Intervention]) {
    let cfg = config(seed);
    let base = simulate(&cfg, &[]).unwrap();
    let w = simulate(&cfg, ivs).unwrap();
    assert_eq!(w.kpi.baseline, base.kpi.baseline);
    let nc = cfg.channels.len();
    let rows = w.kpi.day.len();
    // Contribution rows are (channel, geo, day); KPI rows are (geo, day).
    for r in 0..rows {
        let mut d = 0.0;
        for c in 0..nc {
            let i = c * rows + r;
            d += w.contributions.value[i] - base.contributions.value[i];
        }
        let dk = w.kpi.true_value[r] - base.kpi.true_value[r];
        assert!((dk - d).abs() <= 1e-9, "row {r}: {dk} vs {d}");
    }
    // Interventions on a channel never change any other channel.
    let touched: Vec<usize> = ivs
        .iter()
        .map(|iv| {
            cfg.channels
                .iter()
                .position(|c| c.channel_id == iv.channel_id)
                .unwrap()
        })
        .collect();
    for c in (0..nc).filter(|c| !touched.contains(c)) {
        assert_eq!(
            w.contributions.value[c * rows..(c + 1) * rows],
            base.contributions.value[c * rows..(c + 1) * rows]
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn crn_property(
        seed in 0u64..1000,
        specs in prop::collection::vec(
            (0usize..5, prop::collection::vec(0usize..5, 1..4), 0usize..110, 1usize..40, 0.0f64..2.5, 0.0f64..1.0),
            0..4,
        ),
    ) {
        let ids = ["meta", "tv", "search", "tiktok", "pmax"];
        let ivs: Vec<Intervention> = specs
            .iter()
            .map(|(c, geos, start, len, m, leak)| Intervention {
                channel_id: ids[*c].into(),
                geo_ids: geos.iter().map(|g| format!("G{g}")).collect(),
                start_day: *start,
                end_day: start + len,
                spend_multiplier: *m,
                leak_fraction: *leak,
                label: None,
            })
            .collect();
        crn_holds(seed, &ivs);
    }

    #[test]
    fn roi_calibration_holds_for_any_seed(seed in 0u64..10_000) {
        let cfg = config(seed);
        let w = simulate(&cfg, &[]).unwrap();
        for (ch, t) in cfg.channels.iter().zip(&w.truth.channels) {
            prop_assert!((t.roi - ch.true_roi).abs() < 1e-9);
        }
        let kpi: f64 = w.kpi.true_value.iter().sum();
        prop_assert!((kpi - w.truth.kpi_total).abs() < 1e-6 * kpi.abs());
    }
}

#[test]
fn random_flights_always_plan_some_spend() {
    // Seed 7719 draws every flight "off"; the plan still runs one.
    let w = simulate(&config(7719), &[]).unwrap();
    assert!(w.warnings.is_empty(), "{:?}", w.warnings);
    assert!((w.truth.channels[3].roi - 0.8).abs() < 1e-9);
}

#[test]
fn national_holdout_via_national_id() {
    let cfg = config(11);
    let w = simulate(&cfg, &[holdout("tv", &[NATIONAL_GEO_ID], 0, 120, 0.0, 0.0)]).unwrap();
    assert_eq!(channel_spend(&w, 1), 0.0);
    assert_eq!(w.truth.channels[1].contribution, 0.0);
}

#[test]
fn cpm_and_ctr_noise_follow_the_channel_settings() {
    let mut cfg = config(5);
    cfg.channels[0].cpm_noise_sd = 0.0;
    cfg.channels[0].ctr_noise_sd = 0.0;
    cfg.channels[3].cpm_noise_sd = 0.4;
    let w = simulate(&cfg, &[]).unwrap();
    let cpms = |ci: u32| -> Vec<f64> {
        (0..w.media.spend.len())
            .filter(|&i| w.media.channel[i] == ci && w.media.spend[i] > 0.0)
            .map(|i| w.media.spend[i] / w.media.impressions[i] * 1000.0)
            .collect()
    };
    for (i, cpm) in cpms(0).iter().enumerate() {
        assert!(
            (cpm / cfg.channels[0].cpm - 1.0).abs() < 1e-12,
            "row {i}: {cpm}"
        );
    }
    for i in 0..w.media.spend.len() {
        if w.media.channel[i] == 0 && w.media.impressions[i] > 0.0 {
            let ctr = w.media.clicks[i] / w.media.impressions[i];
            assert!((ctr / cfg.channels[0].ctr - 1.0).abs() < 1e-12);
        }
    }
    let noisy = cpms(3);
    let mean = noisy.iter().sum::<f64>() / noisy.len() as f64;
    let sd = (noisy.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / noisy.len() as f64).sqrt();
    let cv = sd / mean;
    let want = (0.4f64 * 0.4).exp_m1().sqrt();
    assert!((cv / want - 1.0).abs() < 0.15, "cv {cv} vs {want}");
    // Price noise never changes spend.
    let base = simulate(&config(5), &[]).unwrap();
    assert_eq!(base.media.spend, w.media.spend);
    let mut bad = config(5);
    bad.channels[1].cpm_noise_sd = -0.1;
    assert!(simulate(&bad, &[]).is_err());
}

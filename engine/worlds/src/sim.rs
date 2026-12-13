//! The generator: config + interventions -> daily tables and truth.
//!
//! # Generative model (generator version [`GENERATOR_VERSION`])
//!
//! Indices: geo `g`, channel `c`, day `t` (0-based from `start_date`).
//!
//! **Baseline** (KPI with no media):
//! ```text
//! m(t,g)   = max(0, 1 + trend(t) + weekly(t) + yearly(t) + promo(t,g))
//! trend    = trend_per_year * t / 365.25                 (linear)
//! weekly   = weekly_amplitude * cos(2 pi (dow - 6) / 7)  (peaks on Sunday)
//! yearly   = amp(t) * cos(2 pi (doy - peak(t)) / 365.25)
//! amp(t)   = max(0, yearly_amplitude * (1 + yearly_amplitude_change_per_year * t / 365.25))
//! peak(t)  = yearly_peak_day + yearly_peak_drift_per_year * t / 365.25   (both 0: fixed, D701)
//! bbar     = level_per_capita * pop_g * h_g * m * shift(t) * max(0, 1 + sum_k effect_k x_k(t,g))
//! baseline = bbar * exp(noise_sd * z - noise_sd^2 / 2)    (mean-one log-normal noise)
//! ```
//! `h_g` is a mean-one log-normal geo multiplier (sd `geo_heterogeneity`),
//! `shift(t)` multiplies in `(1 + magnitude)` for each `level_shift` break (in its
//! `geo_ids` only, when it names them, D703), and
//! `x_k` are the control drivers (observed or not, see [`ControlName`]).
//!
//! **KPI**: `true_value = baseline + sum_c contribution_c` and
//! `value = true_value * tracking(t)`, where `tracking(t)` multiplies in
//! `(1 + magnitude)` for each `tracking_change` break. Noise multiplies the
//! baseline only, so contributions add exactly and an intervention changes
//! `true_value` by exactly the change in contributions (common random numbers).
//!
//! **Spend plan** (the brand's plan, computed before any intervention): each
//! channel's policy gives a non-negative national shape `u_c(t)`, driven by a
//! latent AR(1) series whose innovations are correlated across channels with a
//! Gaussian copula (the `correlations` blocks). The shape is rescaled so the
//! mean over days from `launch_day` equals `mean_daily_spend` exactly; spend is
//! zero before launch. Geo channels split national spend across geos by
//! population times a mean-one log-normal per-(channel, geo) multiplier and a
//! small daily jitter; national channels (`has_geo = false`) reach each geo in
//! proportion to population.
//!
//! **Delivery**: an intervention multiplies planned spend in its geos and days
//! by `m + leak * max(0, 1 - m)` (several overlapping interventions multiply).
//! Impressions = spend / (cpm * noise) * 1000 and clicks = impressions * ctr /
//! noise, with mean-one log-normal noise (sd `cpm_noise_sd` and `ctr_noise_sd`,
//! default 0.05 and 0.1) from fixed streams; the realised CPM has mean `cpm`.
//!
//! **Effect**: exposure is delivered impressions. Per geo, `a = adstock(imps)`,
//! `xi` = mean planned adstocked exposure over the active days, and
//! `contribution = beta_c * xi * f(a / xi) * decay(t) * eta(t,g)` where `f` is
//! the saturation curve, `decay` multiplies in `(1 + magnitude)` per
//! `effect_decay` break and `eta` is mean-one log-normal response noise (sd
//! `effect_noise_sd`, default 0) from a fixed stream. `xi` and the curve are fixed from the plan, so
//! interventions and the +1% mROI rerun move along the same curve. `beta_c` is
//! solved so the planned world's ROI (total contribution / total spend) equals
//! `true_roi` exactly. With `response_policy` set, `xi`, the curve and `beta_c`
//! are resolved on the plan that policy gives (without halos) and then kept, so
//! the channel's own plan moves along a fixed response curve and its planned ROI
//! is whatever that curve gives.
//!
//! **Tables** (row order: channel, geo, day; kpi: geo, day; controls:
//! control, geo, day). Media rows for a channel start at its `launch_day`.
//! National channels report one media row per day under [`NATIONAL_GEO_ID`];
//! their contributions are still per geo.

// Numeric code indexed by (geo, day) reads clearer with explicit indices.
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use rand_chacha::ChaCha12Rng;
use sha2::{Digest, Sha256};

use crate::WorldError;
use crate::blocks::{Adstock, Curve, Saturation};
use crate::calendar::{civil_from_days, day_of_year, parse_iso_date, weekday};
use crate::config::{
    BreakKind, ChannelTruth, ControlName, Intervention, Params, SpendPolicy, SpendPolicyKind,
    TRUTH_VERSION, WorldChannel, WorldConfig, WorldTruth,
};
use crate::rng::{Purpose, normal, normals, stream, uniform};

/// Bump when the same config would produce different numbers.
pub const GENERATOR_VERSION: &str = "caliper-worlds/1";

/// Geo id used in the media table for national-only channels.
pub const NATIONAL_GEO_ID: &str = "NATIONAL";

#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaTable {
    pub day: Vec<i32>,
    /// Index into [`WorldOutput::media_geo_ids`].
    pub geo: Vec<u32>,
    pub channel: Vec<u32>,
    pub spend: Vec<f64>,
    pub impressions: Vec<f64>,
    pub clicks: Vec<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct KpiTable {
    pub day: Vec<i32>,
    pub geo: Vec<u32>,
    pub value: Vec<f64>,
    pub true_value: Vec<f64>,
    pub baseline: Vec<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContributionTable {
    pub day: Vec<i32>,
    pub geo: Vec<u32>,
    pub channel: Vec<u32>,
    pub value: Vec<f64>,
}

/// World version 2: every funnel stage, rows (stage, geo, day).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageTable {
    pub day: Vec<i32>,
    pub geo: Vec<u32>,
    /// Index into [`WorldOutput::stage_names`].
    pub stage: Vec<u32>,
    /// As reported (counts for count stages).
    pub value: Vec<f64>,
    /// Expected value with the world as run.
    pub true_value: Vec<f64>,
    /// Expected value with no media.
    pub baseline: Vec<f64>,
    /// False on days the stage isn't measured or settled yet (D111).
    pub observed: Vec<bool>,
}

/// World version 2: conversions as an ad platform reports them, rows
/// (channel, geo, day) for channels with `reporting`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlatformTable {
    pub day: Vec<i32>,
    pub geo: Vec<u32>,
    pub channel: Vec<u32>,
    pub reported: Vec<f64>,
    /// The channel's true expected first-stage contribution.
    pub true_incremental: Vec<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ControlTable {
    pub day: Vec<i32>,
    pub geo: Vec<u32>,
    pub control: Vec<u32>,
    pub value: Vec<f64>,
}

/// Columnar output. Days are offsets from `start_epoch_day` (days since
/// 1970-01-01, i.e. Arrow `date32` once added).
#[derive(Debug, Clone, PartialEq)]
pub struct WorldOutput {
    pub start_epoch_day: i64,
    pub geo_ids: Vec<String>,
    /// `geo_ids` followed by [`NATIONAL_GEO_ID`].
    pub media_geo_ids: Vec<String>,
    pub channel_ids: Vec<String>,
    pub control_names: Vec<String>,
    pub media: MediaTable,
    pub kpi: KpiTable,
    pub contributions: ContributionTable,
    pub controls: ControlTable,
    pub stages: StageTable,
    pub stage_names: Vec<String>,
    pub platform: PlatformTable,
    pub truth: WorldTruth,
    pub warnings: Vec<String>,
}

/// sha256 hex of a string. Python passes `WorldConfig.canonical_json()` so the
/// hash matches `WorldConfig.world_hash()`.
pub fn sha256_hex(s: &str) -> String {
    let d = Sha256::digest(s.as_bytes());
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Generate a world. `truth.world_hash` is the sha256 of serde's JSON for the
/// config; use [`simulate_with_hash`] to supply the Python canonical hash.
pub fn simulate(
    config: &WorldConfig,
    interventions: &[Intervention],
) -> Result<WorldOutput, WorldError> {
    let hash = sha256_hex(&serde_json::to_string(config).map_err(WorldError::Json)?);
    simulate_with_hash(config, interventions, hash)
}

pub fn simulate_with_hash(
    config: &WorldConfig,
    interventions: &[Intervention],
    world_hash: String,
) -> Result<WorldOutput, WorldError> {
    World::build(config)?.run(interventions, world_hash)
}

fn validate(cfg: &WorldConfig) -> Result<(), WorldError> {
    let bad = |m: String| Err(WorldError::Invalid(m));
    if cfg.world_version != "1" && cfg.world_version != "2" {
        return bad(format!("unsupported world_version {}", cfg.world_version));
    }
    if cfg.n_days == 0 || cfg.geos.is_empty() || cfg.channels.is_empty() {
        return bad("need at least one day, geo and channel".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    for g in &cfg.geos {
        if g.population == 0 || !seen.insert(g.geo_id.as_str()) || g.geo_id == NATIONAL_GEO_ID {
            return bad(format!(
                "geo {:?} is duplicated, reserved or has no population",
                g.geo_id
            ));
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for c in &cfg.channels {
        if !seen.insert(c.channel_id.as_str()) {
            return bad(format!("duplicate channel {:?}", c.channel_id));
        }
        if !(c.mean_daily_spend > 0.0 && c.cpm > 0.0 && (0.0..=1.0).contains(&c.ctr)) {
            return bad(format!(
                "channel {:?} needs spend > 0, cpm > 0, 0 <= ctr <= 1",
                c.channel_id
            ));
        }
        for (name, sd) in [
            ("effect_noise_sd", c.effect_noise_sd),
            ("cpm_noise_sd", c.cpm_noise_sd),
            ("ctr_noise_sd", c.ctr_noise_sd),
        ] {
            if !(sd >= 0.0 && sd.is_finite()) {
                return bad(format!("channel {:?} {name} must be >= 0", c.channel_id));
            }
        }
        if !(c.true_roi >= 0.0 && c.true_roi.is_finite()) {
            return bad(format!("channel {:?} true_roi must be >= 0", c.channel_id));
        }
    }
    for corr in &cfg.correlations {
        if !(-1.0..=1.0).contains(&corr.rho) || corr.channels.len() < 2 {
            return bad("correlation needs >= 2 channels and rho in [-1, 1]".into());
        }
        for ch in &corr.channels {
            if !seen.contains(ch.as_str()) {
                return bad(format!("correlation references unknown channel {ch:?}"));
            }
        }
    }
    for b in &cfg.breaks {
        if let Some(ch) = &b.channel_id
            && !seen.contains(ch.as_str())
        {
            return bad(format!("break references unknown channel {ch:?}"));
        }
    }
    let geos: std::collections::BTreeSet<&str> =
        cfg.geos.iter().map(|g| g.geo_id.as_str()).collect();
    for b in &cfg.breaks {
        if let Some(ids) = &b.geo_ids {
            if b.kind != BreakKind::LevelShift {
                return bad("break geo_ids apply to level_shift only".to_string());
            }
            if let Some(g) = ids.iter().find(|g| !geos.contains(g.as_str())) {
                return bad(format!("break references unknown geo {g:?}"));
            }
        }
    }
    for p in &cfg.promos {
        for g in p.geo_ids.iter().flatten() {
            if !geos.contains(g.as_str()) {
                return bad(format!("promo references unknown geo {g:?}"));
            }
        }
    }
    let b = &cfg.baseline;
    if !(b.level_per_capita > 0.0 && b.noise_sd >= 0.0 && b.geo_heterogeneity >= 0.0) {
        return bad("baseline level must be > 0, noise_sd and geo_heterogeneity >= 0".into());
    }
    crate::v2::validate(cfg)
}

fn mean_one_lognormal(sd: f64, z: f64) -> f64 {
    (sd * z - 0.5 * sd * sd).exp()
}

/// AR(1) with unit stationary variance from a stream.
fn ar1(rng: &mut ChaCha12Rng, n: usize, phi: f64) -> Vec<f64> {
    let s = (1.0 - phi * phi).max(0.0).sqrt();
    let mut out = Vec::with_capacity(n);
    let mut z = 0.0;
    for t in 0..n {
        let e = normal(rng);
        z = if t == 0 { e } else { phi * z + s * e };
        out.push(z);
    }
    out
}

/// Fixed-date holidays (month, day) plus US Thanksgiving and Black Friday.
fn is_holiday(epoch_day: i64) -> bool {
    let (_, m, d) = civil_from_days(epoch_day);
    if matches!(
        (m, d),
        (1, 1) | (2, 14) | (7, 4) | (12, 24) | (12, 25) | (12, 26) | (12, 31)
    ) {
        return true;
    }
    if m == 11 {
        // Fourth Thursday of November (Thanksgiving) and the Friday after.
        let nth = |dd: u32| (dd - 1) / 7 + 1;
        let wd = weekday(epoch_day); // Monday = 0, Thursday = 3
        return (wd == 3 && nth(d) == 4) || (wd == 4 && d > 1 && nth(d - 1) == 4);
    }
    false
}

/// Draws a national control series: (reported value, KPI driver).
type SeriesFn<'a> = dyn Fn(&mut ChaCha12Rng) -> (Vec<f64>, Vec<f64>) + 'a;

struct ControlSeries {
    name: ControlName,
    observed: bool,
    effect: f64,
    /// Reported value, per geo then day (`[g][t]`).
    value: Vec<Vec<f64>>,
    /// What moves the KPI (per unit of `effect`).
    driver: Vec<Vec<f64>>,
}

fn control_series(cfg: &WorldConfig, epoch: &[i64]) -> Vec<ControlSeries> {
    let n = epoch.len();
    let seed = cfg.seed;
    cfg.controls
        .iter()
        .map(|c| {
            let name = c.name.as_str();
            let national = |f: &SeriesFn<'_>| {
                let (v, d) = f(&mut stream(seed, Purpose::Control, "", name));
                (vec![v; cfg.geos.len()], vec![d; cfg.geos.len()])
            };
            let (value, driver) = match c.name {
                ControlName::PriceIndex => national(&|rng| {
                    let v: Vec<f64> = ar1(rng, n, 0.98).iter().map(|z| 1.0 + 0.05 * z).collect();
                    let d = v.iter().map(|v| v - 1.0).collect();
                    (v, d)
                }),
                ControlName::CompetitorSpend => national(&|rng| {
                    let v: Vec<f64> = ar1(rng, n, 0.95)
                        .iter()
                        .map(|z| mean_one_lognormal(0.3, *z))
                        .collect();
                    let d = v.iter().map(|v| v - 1.0).collect();
                    (v, d)
                }),
                ControlName::Gqv => national(&|rng| {
                    let v: Vec<f64> = ar1(rng, n, 0.9).iter().map(|z| 1.0 + 0.2 * z).collect();
                    let d = v.iter().map(|v| v - 1.0).collect();
                    (v, d)
                }),
                ControlName::Holiday => {
                    let v: Vec<f64> = epoch
                        .iter()
                        .map(|e| f64::from(u8::from(is_holiday(*e))))
                        .collect();
                    (vec![v.clone(); cfg.geos.len()], vec![v; cfg.geos.len()])
                }
                ControlName::Weather => {
                    // Standardised temperature anomaly per geo: shared season plus local noise.
                    let per_geo: Vec<Vec<f64>> = cfg
                        .geos
                        .iter()
                        .map(|g| {
                            let mut rng = stream(seed, Purpose::Control, &g.geo_id, name);
                            ar1(&mut rng, n, 0.8)
                                .iter()
                                .zip(epoch)
                                .map(|(z, e)| {
                                    let doy = day_of_year(*e) as f64;
                                    0.8 * (2.0 * PI * (doy - 200.0) / 365.25).cos() + 0.6 * z
                                })
                                .collect()
                        })
                        .collect();
                    (per_geo.clone(), per_geo)
                }
            };
            ControlSeries {
                name: c.name,
                observed: c.observed,
                effect: c.effect,
                value,
                driver,
            }
        })
        .collect()
}

fn param(p: &Params, key: &str, default: f64) -> f64 {
    p.get(key).copied().unwrap_or(default)
}

/// Spend-policy parameters common to every policy.
const COMMON_POLICY_KEYS: [&str; 7] = [
    "persistence",
    "geo_heterogeneity",
    "geo_jitter",
    "geo_on_prob",
    "geo_flight_days",
    "end_day",
    "growth_per_year",
];

/// Policy parameters that need world version 2: local flighting, a flight that
/// ends (`end_day`, exclusive) and spend that grows (`growth_per_year`, the
/// planned spend's compound growth a year, D231).
pub(crate) const V2_POLICY_KEYS: [&str; 4] = [
    "geo_on_prob",
    "geo_flight_days",
    "end_day",
    "growth_per_year",
];

fn policy_keys(kind: SpendPolicyKind) -> &'static [&'static str] {
    match kind {
        SpendPolicyKind::RandomFlights => &[
            "on_prob",
            "mean_flight_days",
            "flight_days",
            "level_sd",
            "normal_levels",
        ],
        SpendPolicyKind::Calendar => &["burst", "noise_sd"],
        SpendPolicyKind::DemandFollowing => &["elasticity", "noise_sd"],
        SpendPolicyKind::BudgetCapped => &["elasticity", "noise_sd", "cap_multiple"],
    }
}

fn default_persistence(kind: SpendPolicyKind) -> f64 {
    match kind {
        SpendPolicyKind::RandomFlights => 0.5,
        SpendPolicyKind::Calendar => 0.8,
        SpendPolicyKind::DemandFollowing | SpendPolicyKind::BudgetCapped => 0.5,
    }
}

fn check_policy(ch: &WorldChannel) -> Result<(), WorldError> {
    if let Some(rp) = &ch.response_policy {
        let mut reference = ch.clone();
        reference.spend_policy = rp.clone();
        reference.response_policy = None;
        check_policy(&reference)?;
    }
    let kind = ch.spend_policy.kind;
    for k in ch.spend_policy.params.keys() {
        if !COMMON_POLICY_KEYS.contains(&k.as_str()) && !policy_keys(kind).contains(&k.as_str()) {
            return Err(WorldError::Invalid(format!(
                "channel {:?}: spend policy {kind:?} has no parameter {k:?}",
                ch.channel_id
            )));
        }
    }
    let p = &ch.spend_policy.params;
    let phi = param(p, "persistence", default_persistence(kind));
    if !(0.0..1.0).contains(&phi) {
        return Err(WorldError::Invalid(format!(
            "channel {:?}: persistence must be in [0, 1)",
            ch.channel_id
        )));
    }
    let geo_on = param(p, "geo_on_prob", 1.0);
    if !(geo_on > 0.0 && geo_on <= 1.0) || param(p, "geo_flight_days", 14.0) < 1.0 {
        return Err(WorldError::Invalid(format!(
            "channel {:?}: geo_on_prob in (0, 1] and geo_flight_days >= 1",
            ch.channel_id
        )));
    }
    if let Some(end) = p.get("end_day")
        && !(end.is_finite() && *end > ch.launch_day as f64 && end.fract() == 0.0)
    {
        return Err(WorldError::Invalid(format!(
            "channel {:?}: end_day must be a whole day after launch_day",
            ch.channel_id
        )));
    }
    if let Some(g) = p.get("growth_per_year")
        && !(g.is_finite() && *g > -1.0 && *g <= 20.0)
    {
        return Err(WorldError::Invalid(format!(
            "channel {:?}: growth_per_year must be in (-1, 20]",
            ch.channel_id
        )));
    }
    if kind == SpendPolicyKind::RandomFlights {
        let on = param(p, "on_prob", 0.6);
        if !(on > 0.0 && on <= 1.0) || param(p, "mean_flight_days", 14.0) < 1.0 {
            return Err(WorldError::Invalid(format!(
                "channel {:?}: on_prob in (0, 1] and mean_flight_days >= 1",
                ch.channel_id
            )));
        }
    }
    Ok(())
}

/// Cholesky of the channel correlation matrix, shrinking off-diagonals until
/// it is positive definite (conflicting blocks).
fn correlation_cholesky(cfg: &WorldConfig, warnings: &mut Vec<String>) -> Vec<Vec<f64>> {
    let n = cfg.channels.len();
    let idx = |id: &str| {
        cfg.channels
            .iter()
            .position(|c| c.channel_id == id)
            .unwrap()
    };
    let mut r = vec![vec![0.0; n]; n];
    for (i, row) in r.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for corr in &cfg.correlations {
        for a in &corr.channels {
            for b in &corr.channels {
                if a != b {
                    r[idx(a)][idx(b)] = corr.rho;
                }
            }
        }
    }
    let mut shrink = 1.0;
    for _ in 0..200 {
        let m: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { 1.0 } else { r[i][j] * shrink })
                    .collect()
            })
            .collect();
        if let Some(l) = cholesky(&m) {
            if shrink < 1.0 {
                warnings.push(format!(
                    "channel correlations were not jointly possible; off-diagonals shrunk by {shrink:.3}"
                ));
            }
            return l;
        }
        shrink *= 0.97;
    }
    (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect()
}

fn cholesky(m: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = m.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = m[i][i] - s;
                if d <= 1e-10 {
                    return None;
                }
                l[i][j] = d.sqrt();
            } else {
                l[i][j] = (m[i][j] - s) / l[j][j];
            }
        }
    }
    Some(l)
}

/// Everything that doesn't depend on interventions.
pub(crate) struct World<'a> {
    pub(crate) cfg: &'a WorldConfig,
    pub(crate) n: usize,
    start: i64,
    /// `[g][t]`
    pub(crate) baseline: Vec<Vec<f64>>,
    pub(crate) tracking: Vec<f64>,
    controls: Vec<ControlSeries>,
    pub(crate) channels: Vec<ChannelPlan>,
    pub(crate) warnings: Vec<String>,
}

pub(crate) struct ChannelPlan {
    pub(crate) has_geo: bool,
    pub(crate) launch: usize,
    /// First day after the flight (exclusive); `n` unless `end_day` is set.
    pub(crate) end: usize,
    /// Planned spend `[g][t]`.
    pub(crate) planned: Vec<Vec<f64>>,
    /// Impressions per unit of spend `[g][t]` (1000 / (cpm * noise)).
    pub(crate) imps_per_spend: Vec<Vec<f64>>,
    /// Clicks per impression `[g][t]`.
    pub(crate) clicks_per_imp: Vec<Vec<f64>>,
    pub(crate) adstock: Adstock,
    pub(crate) saturation: Saturation,
    /// Per geo: mean planned adstocked exposure and the resolved curve.
    pub(crate) xi: Vec<f64>,
    pub(crate) curves: Vec<Curve>,
    /// Effect multiplier from `effect_decay` breaks, per day.
    pub(crate) decay: Vec<f64>,
    /// Response noise `[g][t]`, empty when `effect_noise_sd` is 0.
    pub(crate) effect_noise: Vec<Vec<f64>>,
    pub(crate) beta: f64,
    /// World version 2, halo targets: the planned query multiplier `[g][t]`.
    pub(crate) halo_plan: Option<Vec<Vec<f64>>>,
}

impl ChannelPlan {
    /// Contribution per geo and day for a given delivered spend.
    pub(crate) fn response(&self, delivered: &[Vec<f64>], scale: f64) -> Vec<Vec<f64>> {
        let n = self.decay.len();
        let mut x = vec![0.0; n];
        let mut a = vec![0.0; n];
        delivered
            .iter()
            .enumerate()
            .map(|(g, d)| {
                let xi = self.xi[g];
                if xi <= 0.0 || self.beta == 0.0 {
                    return vec![0.0; n];
                }
                for t in 0..n {
                    x[t] = d[t] * scale * self.imps_per_spend[g][t];
                }
                self.adstock.apply(&x, &mut a);
                let curve = &self.curves[g];
                let noise = self.effect_noise.get(g);
                (0..n)
                    .map(|t| {
                        let eta = noise.map_or(1.0, |r| r[t]);
                        self.beta * xi * curve.eval(a[t] / xi) * self.decay[t] * eta
                    })
                    .collect()
            })
            .collect()
    }

    /// Adstocked exposure relative to the geo's planned mean, `a / xi` `[g][t]`.
    pub(crate) fn exposure_rel(&self, delivered: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = self.decay.len();
        let mut x = vec![0.0; n];
        delivered
            .iter()
            .enumerate()
            .map(|(g, d)| {
                let xi = self.xi[g];
                if xi <= 0.0 {
                    return vec![0.0; n];
                }
                for t in 0..n {
                    x[t] = d[t] * self.imps_per_spend[g][t];
                }
                self.adstock.transform(&x).iter().map(|a| a / xi).collect()
            })
            .collect()
    }

    /// Per geo: the mean planned adstocked exposure over active days and the
    /// saturation curve resolved on it.
    fn fit_curves(&mut self) {
        let n = self.decay.len();
        self.xi.clear();
        self.curves.clear();
        for g in 0..self.planned.len() {
            let x: Vec<f64> = (0..n)
                .map(|t| self.planned[g][t] * self.imps_per_spend[g][t])
                .collect();
            let a = self.adstock.transform(&x);
            let act = &a[self.launch..self.end];
            let m = if act.is_empty() {
                0.0
            } else {
                act.iter().sum::<f64>() / act.len() as f64
            };
            let rel: Vec<f64> = if m > 0.0 {
                act.iter().map(|v| v / m).collect()
            } else {
                vec![]
            };
            self.curves.push(self.saturation.resolve(&rel));
            self.xi.push(m);
        }
    }

    /// Solve the effect scale so the planned world's ROI is `true_roi`.
    fn solve_beta(&mut self, ch: &WorldChannel, warnings: &mut Vec<String>) {
        self.beta = 1.0;
        let unit: f64 = self.response(&self.planned, 1.0).iter().flatten().sum();
        let spend: f64 = self.planned.iter().flatten().sum();
        self.beta = if unit > 0.0 && unit.is_finite() {
            ch.true_roi * spend / unit
        } else {
            if ch.true_roi > 0.0 && spend > 0.0 {
                warnings.push(format!(
                    "channel {:?}: response is zero, so true_roi can't be met",
                    ch.channel_id
                ));
            }
            0.0
        };
    }
}

impl<'a> World<'a> {
    fn build(cfg: &'a WorldConfig) -> Result<Self, WorldError> {
        validate(cfg)?;
        for ch in &cfg.channels {
            check_policy(ch)?;
        }
        let n = cfg.n_days;
        let start = parse_iso_date(&cfg.start_date)?;
        let epoch: Vec<i64> = (0..n as i64).map(|t| start + t).collect();
        let seed = cfg.seed;
        let b = &cfg.baseline;
        let mut warnings = Vec::new();

        // Calendar shape shared by all geos.
        let shape: Vec<f64> = epoch
            .iter()
            .enumerate()
            .map(|(t, e)| {
                let trend = b.trend_per_year * t as f64 / 365.25;
                let weekly =
                    b.weekly_amplitude * (2.0 * PI * (weekday(*e) as f64 - 6.0) / 7.0).cos();
                let years = t as f64 / 365.25;
                let amp = (b.yearly_amplitude * (1.0 + b.yearly_amplitude_change_per_year * years))
                    .max(0.0);
                let peak = b.yearly_peak_day + b.yearly_peak_drift_per_year * years;
                let yearly = amp * (2.0 * PI * (day_of_year(*e) as f64 - peak) / 365.25).cos();
                1.0 + trend + weekly + yearly
            })
            .collect();
        let mut shift = vec![1.0; n];
        let mut tracking = vec![1.0; n];
        for br in cfg.breaks.iter().filter(|b| b.geo_ids.is_none()) {
            let target = match br.kind {
                BreakKind::LevelShift => &mut shift,
                BreakKind::TrackingChange => &mut tracking,
                BreakKind::EffectDecay => continue,
            };
            for v in target.iter_mut().skip(br.day) {
                *v *= 1.0 + br.magnitude;
            }
        }

        let controls = control_series(cfg, &epoch);
        let pop_total: f64 = cfg.geos.iter().map(|g| g.population as f64).sum();
        let weights: Vec<f64> = cfg
            .geos
            .iter()
            .map(|g| g.population as f64 / pop_total)
            .collect();

        // Deterministic baseline (no KPI noise) and the noisy baseline.
        let mut bbar = Vec::with_capacity(cfg.geos.len());
        let mut baseline = Vec::with_capacity(cfg.geos.len());
        let mut geo_mult: Vec<f64> = cfg
            .geos
            .iter()
            .map(|g| {
                mean_one_lognormal(
                    b.geo_heterogeneity,
                    normal(&mut stream(seed, Purpose::GeoMultiplier, &g.geo_id, "")),
                )
            })
            .collect();
        if b.normalize_geo_multipliers {
            let mean: f64 = geo_mult.iter().zip(&weights).map(|(h, w)| h * w).sum();
            geo_mult.iter_mut().for_each(|h| *h /= mean);
        }
        for (gi, g) in cfg.geos.iter().enumerate() {
            let h = geo_mult[gi];
            let scale = b.level_per_capita * g.population as f64 * h;
            let mut promo = vec![0.0; n];
            for p in &cfg.promos {
                if p.geo_ids.as_ref().is_none_or(|ids| ids.contains(&g.geo_id)) {
                    for v in promo.iter_mut().skip(p.start_day).take(p.days) {
                        *v += p.lift;
                    }
                }
            }
            // Regional level shifts (D703) on top of the national ones.
            let mut gshift = shift.clone();
            for br in &cfg.breaks {
                if br
                    .geo_ids
                    .as_ref()
                    .is_some_and(|ids| ids.contains(&g.geo_id))
                {
                    for v in gshift.iter_mut().skip(br.day) {
                        *v *= 1.0 + br.magnitude;
                    }
                }
            }
            let row: Vec<f64> = (0..n)
                .map(|t| {
                    let ctrl: f64 = controls.iter().map(|c| c.effect * c.driver[gi][t]).sum();
                    scale * (shape[t] + promo[t]).max(0.0) * gshift[t] * (1.0 + ctrl).max(0.0)
                })
                .collect();
            let mut rng = stream(seed, Purpose::KpiNoise, &g.geo_id, "");
            baseline.push(
                row.iter()
                    .map(|v| v * mean_one_lognormal(b.noise_sd, normal(&mut rng)))
                    .collect::<Vec<f64>>(),
            );
            bbar.push(row);
        }

        // National demand index (mean one), what demand-following spend chases.
        let demand: Vec<f64> = (0..n).map(|t| bbar.iter().map(|r| r[t]).sum()).collect();
        let dmean = demand.iter().sum::<f64>() / n as f64;
        let demand: Vec<f64> = demand
            .iter()
            .map(|d| if dmean > 0.0 { d / dmean } else { 1.0 })
            .collect();

        // Correlated latent innovations across channels.
        let l = correlation_cholesky(cfg, &mut warnings);
        let nc = cfg.channels.len();
        let mut iid: Vec<ChaCha12Rng> = cfg
            .channels
            .iter()
            .map(|c| stream(seed, Purpose::Latent, "", &c.channel_id))
            .collect();
        let mut innov = vec![vec![0.0; n]; nc];
        let mut e = vec![0.0; nc];
        for t in 0..n {
            for (ei, rng) in e.iter_mut().zip(iid.iter_mut()) {
                *ei = normal(rng);
            }
            for c in 0..nc {
                innov[c][t] = (0..=c).map(|k| l[c][k] * e[k]).sum();
            }
        }

        let mut channels = Vec::with_capacity(nc);
        for (ci, ch) in cfg.channels.iter().enumerate() {
            // The plan a spend policy gives (a closure, so a channel's response can be
            // resolved on a reference policy's plan, `response_policy`).
            let plan_for = |pol: &SpendPolicy,
                            warnings: &mut Vec<String>|
             -> (Vec<Vec<f64>>, usize, usize) {
                let p = &pol.params;
                let kind = pol.kind;
                let phi = param(p, "persistence", default_persistence(kind));
                let s = (1.0 - phi * phi).sqrt();
                let mut z = vec![0.0; n];
                for t in 0..n {
                    z[t] = if t == 0 {
                        innov[ci][0]
                    } else {
                        phi * z[t - 1] + s * innov[ci][t]
                    };
                }
                let launch = ch.launch_day.min(n);
                let mut u = policy_shape(ch, kind, p, &z, &demand, &epoch, seed);
                // World version 2: compound growth of the plan, and a flight that ends.
                if let Some(g) = p.get("growth_per_year") {
                    let r = (1.0 + g).ln() / 365.25;
                    for (t, v) in u.iter_mut().enumerate() {
                        *v *= (r * t as f64).exp();
                    }
                }
                let end = p
                    .get("end_day")
                    .map_or(n, |e| (*e as usize).clamp(launch, n));
                let active = &u[launch..end];
                let umean = if active.is_empty() {
                    0.0
                } else {
                    active.iter().sum::<f64>() / active.len() as f64
                };
                let national: Vec<f64> = (0..n)
                    .map(|t| {
                        if t < launch || t >= end || umean <= 0.0 {
                            0.0
                        } else {
                            ch.mean_daily_spend * u[t] / umean
                        }
                    })
                    .collect();
                if umean <= 0.0 && launch < end {
                    warnings.push(format!("channel {:?} has no planned spend", ch.channel_id));
                }

                // Geo split.
                let planned: Vec<Vec<f64>> = if ch.has_geo {
                    let het = param(p, "geo_heterogeneity", b.geo_heterogeneity);
                    let jit = param(p, "geo_jitter", 0.1);
                    let mut statics = Vec::with_capacity(cfg.geos.len());
                    let mut jitter = Vec::with_capacity(cfg.geos.len());
                    for (gi, g) in cfg.geos.iter().enumerate() {
                        let zs = normal(&mut stream(
                            seed,
                            Purpose::GeoAllocation,
                            &g.geo_id,
                            &ch.channel_id,
                        ));
                        // World version 2: a channel bought in some geos only.
                        let here = ch
                            .geo_ids
                            .as_ref()
                            .is_none_or(|ids| ids.contains(&g.geo_id));
                        statics.push(if here {
                            weights[gi] * mean_one_lognormal(het, zs)
                        } else {
                            0.0
                        });
                        let mut rng = stream(seed, Purpose::GeoJitter, &g.geo_id, &ch.channel_id);
                        jitter.push(
                            normals(&mut rng, n)
                                .into_iter()
                                .map(|z| mean_one_lognormal(jit, z))
                                .collect::<Vec<f64>>(),
                        );
                    }
                    let mut planned = vec![vec![0.0; n]; cfg.geos.len()];
                    let geo_on = param(p, "geo_on_prob", 1.0);
                    if geo_on < 1.0 {
                        // World version 2: each geo runs its own flights (local media).
                        let len = param(p, "geo_flight_days", 14.0);
                        let on: Vec<Vec<f64>> = cfg
                            .geos
                            .iter()
                            .map(|g| local_flights(seed, &g.geo_id, &ch.channel_id, n, geo_on, len))
                            .collect();
                        for t in 0..n {
                            let w = |g: usize| statics[g] * jitter[g][t] * on[g][t];
                            let mut tot: f64 = (0..cfg.geos.len()).map(w).sum();
                            let all_off = tot <= 0.0;
                            if all_off {
                                tot = (0..cfg.geos.len()).map(|g| statics[g] * jitter[g][t]).sum();
                            }
                            for g in 0..cfg.geos.len() {
                                let wg = if all_off {
                                    statics[g] * jitter[g][t]
                                } else {
                                    w(g)
                                };
                                planned[g][t] = national[t] * wg / tot;
                            }
                        }
                    } else {
                        for t in 0..n {
                            let tot: f64 =
                                (0..cfg.geos.len()).map(|g| statics[g] * jitter[g][t]).sum();
                            for g in 0..cfg.geos.len() {
                                planned[g][t] = national[t] * statics[g] * jitter[g][t] / tot;
                            }
                        }
                    }
                    planned
                } else {
                    weights
                        .iter()
                        .map(|w| national.iter().map(|s| s * w).collect())
                        .collect()
                };
                (planned, launch, end)
            };
            let (planned, launch, end) = plan_for(&ch.spend_policy, &mut warnings);

            // Delivery noise (fixed per stream, so interventions don't change it).
            let noise_rows = |purpose: Purpose, sd: f64, base: f64| -> Vec<Vec<f64>> {
                if ch.has_geo {
                    cfg.geos
                        .iter()
                        .map(|g| {
                            let mut rng = stream(seed, purpose, &g.geo_id, &ch.channel_id);
                            normals(&mut rng, n)
                                .into_iter()
                                .map(|z| base / mean_one_lognormal(sd, z))
                                .collect()
                        })
                        .collect()
                } else {
                    let mut rng = stream(seed, purpose, NATIONAL_GEO_ID, &ch.channel_id);
                    let row: Vec<f64> = normals(&mut rng, n)
                        .into_iter()
                        .map(|z| base / mean_one_lognormal(sd, z))
                        .collect();
                    vec![row; cfg.geos.len()]
                }
            };
            let imps_per_spend = noise_rows(Purpose::Cpm, ch.cpm_noise_sd, 1000.0 / ch.cpm);
            let clicks_per_imp: Vec<Vec<f64>> = noise_rows(Purpose::Ctr, ch.ctr_noise_sd, 1.0)
                .into_iter()
                .map(|r| r.into_iter().map(|v| ch.ctr / v).collect())
                .collect();

            let adstock = Adstock::from_config(&ch.adstock)
                .map_err(|e| WorldError::Invalid(format!("channel {:?}: {e}", ch.channel_id)))?;
            let saturation = Saturation::from_config(&ch.saturation)
                .map_err(|e| WorldError::Invalid(format!("channel {:?}: {e}", ch.channel_id)))?;
            let mut decay = vec![1.0; n];
            for br in &cfg.breaks {
                if br.kind == BreakKind::EffectDecay
                    && br.channel_id.as_ref().is_none_or(|c| *c == ch.channel_id)
                {
                    for v in decay.iter_mut().skip(br.day) {
                        *v *= 1.0 + br.magnitude;
                    }
                }
            }
            let effect_noise: Vec<Vec<f64>> = if ch.effect_noise_sd > 0.0 {
                cfg.geos
                    .iter()
                    .map(|g| {
                        let mut rng = stream(seed, Purpose::EffectNoise, &g.geo_id, &ch.channel_id);
                        normals(&mut rng, n)
                            .into_iter()
                            .map(|z| mean_one_lognormal(ch.effect_noise_sd, z))
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut plan = ChannelPlan {
                has_geo: ch.has_geo,
                launch,
                end,
                planned,
                imps_per_spend,
                clicks_per_imp,
                adstock,
                saturation,
                xi: Vec::new(),
                curves: Vec::new(),
                decay,
                effect_noise,
                beta: 1.0,
                halo_plan: None,
            };
            if let Some(rp) = &ch.response_policy {
                // Resolve on the reference plan, then deliver the channel's own.
                let (rplanned, _, rend) = plan_for(rp, &mut warnings);
                let own = std::mem::replace(&mut plan.planned, rplanned);
                let own_end = std::mem::replace(&mut plan.end, rend);
                plan.fit_curves();
                plan.solve_beta(ch, &mut warnings);
                plan.planned = own;
                plan.end = own_end;
            } else {
                plan.fit_curves();
                plan.solve_beta(ch, &mut warnings);
            }
            channels.push(plan);
        }

        // World version 2: brand search that other media create (halos).
        for (ti, ch) in cfg.channels.iter().enumerate() {
            let halos: Vec<_> = cfg
                .halos
                .iter()
                .filter(|h| h.target == ch.channel_id)
                .collect();
            if halos.is_empty() {
                continue;
            }
            let mut h = vec![vec![1.0; n]; cfg.geos.len()];
            for halo in halos {
                let si = cfg
                    .channels
                    .iter()
                    .position(|c| c.channel_id == halo.source)
                    .expect("validated");
                let rel = channels[si].exposure_rel(&channels[si].planned);
                for (hg, rg) in h.iter_mut().zip(&rel) {
                    for (hv, rv) in hg.iter_mut().zip(rg) {
                        *hv += halo.strength * rv;
                    }
                }
            }
            let plan = &mut channels[ti];
            let before: f64 = plan.planned.iter().flatten().sum();
            for (pg, hg) in plan.planned.iter_mut().zip(&h) {
                for (pv, hv) in pg.iter_mut().zip(hg) {
                    *pv *= hv;
                }
            }
            let after: f64 = plan.planned.iter().flatten().sum();
            if after > 0.0 {
                let k = before / after;
                plan.planned.iter_mut().flatten().for_each(|v| *v *= k);
            }
            plan.halo_plan = Some(h);
            if ch.response_policy.is_none() {
                plan.fit_curves();
                plan.solve_beta(ch, &mut warnings);
            }
        }

        Ok(World {
            cfg,
            n,
            start,
            baseline,
            tracking,
            controls,
            channels,
            warnings,
        })
    }

    fn run(
        self,
        interventions: &[Intervention],
        world_hash: String,
    ) -> Result<WorldOutput, WorldError> {
        let cfg = self.cfg;
        let n = self.n;
        let ng = cfg.geos.len();
        let geo_index = |id: &str| cfg.geos.iter().position(|g| g.geo_id == id);

        // Delivery multipliers per channel `[g][t]`, allocated lazily.
        let mut factors: Vec<Option<Vec<Vec<f64>>>> = vec![None; cfg.channels.len()];
        for iv in interventions {
            let ci = cfg
                .channels
                .iter()
                .position(|c| c.channel_id == iv.channel_id)
                .ok_or_else(|| {
                    WorldError::Invalid(format!(
                        "intervention on unknown channel {:?}",
                        iv.channel_id
                    ))
                })?;
            if iv.end_day <= iv.start_day
                || !(iv.spend_multiplier >= 0.0 && iv.spend_multiplier.is_finite())
                || !(0.0..=1.0).contains(&iv.leak_fraction)
            {
                return Err(WorldError::Invalid(format!(
                    "intervention {:?}: need end_day > start_day, multiplier >= 0, 0 <= leak <= 1",
                    iv.label
                )));
            }
            let mut geos = Vec::new();
            for id in &iv.geo_ids {
                if id == NATIONAL_GEO_ID {
                    geos.extend(0..ng);
                } else {
                    geos.push(geo_index(id).ok_or_else(|| {
                        WorldError::Invalid(format!("intervention on unknown geo {id:?}"))
                    })?);
                }
            }
            geos.sort_unstable();
            geos.dedup();
            let m = iv.spend_multiplier;
            let f = m + iv.leak_fraction * (1.0 - m).max(0.0);
            let fac = factors[ci].get_or_insert_with(|| vec![vec![1.0; n]; ng]);
            for g in geos {
                for v in fac[g].iter_mut().take(iv.end_day.min(n)).skip(iv.start_day) {
                    *v *= f;
                }
            }
        }

        let mut delivered_all: Vec<Vec<Vec<f64>>> = self
            .channels
            .iter()
            .zip(&factors)
            .map(|(plan, fac)| match fac {
                None => plan.planned.clone(),
                Some(f) => plan
                    .planned
                    .iter()
                    .zip(f)
                    .map(|(p, f)| p.iter().zip(f).map(|(p, f)| p * f).collect())
                    .collect(),
            })
            .collect();
        let halos = if cfg.halos.is_empty() {
            Vec::new()
        } else {
            crate::v2::apply_halos(&self, &mut delivered_all)
        };
        // mROI follows +1% of a source through the halo targets it moves.
        let induced = crate::v2::halo_marginals(&self, &delivered_all);
        let v2 = cfg.world_version == "2";

        let mut media = MediaTable::default();
        let mut contributions = ContributionTable::default();
        let mut contrib_by_geo = vec![vec![0.0; n]; ng];
        let mut truth_channels = Vec::with_capacity(cfg.channels.len());
        let mut responses = Vec::new();

        for (ci, (ch, plan)) in cfg.channels.iter().zip(&self.channels).enumerate() {
            let delivered = &delivered_all[ci];
            let resp = plan.response(delivered, 1.0);
            let resp_up = plan.response(delivered, 1.01);
            let spend: f64 = delivered.iter().flatten().sum();
            let contribution: f64 = resp.iter().flatten().sum();
            let up: f64 = resp_up.iter().flatten().sum::<f64>()
                + induced[ci]
                    .iter()
                    .map(|(_, d)| d.iter().flatten().sum::<f64>())
                    .sum::<f64>();
            truth_channels.push(ChannelTruth {
                channel_id: ch.channel_id.clone(),
                roi: if spend > 0.0 {
                    contribution / spend
                } else {
                    0.0
                },
                mroi: if spend > 0.0 {
                    (up - contribution) / (0.01 * spend)
                } else {
                    0.0
                },
                contribution,
                spend,
            });

            // Media rows.
            let imps: Vec<Vec<f64>> = delivered
                .iter()
                .zip(&plan.imps_per_spend)
                .map(|(d, k)| d.iter().zip(k).map(|(d, k)| d * k).collect())
                .collect();
            let push = |media: &mut MediaTable, t: usize, g: u32, s: f64, i: f64, c: f64| {
                media.day.push(t as i32);
                media.geo.push(g);
                media.channel.push(ci as u32);
                media.spend.push(s);
                media.impressions.push(i);
                media.clicks.push(c);
            };
            if plan.has_geo {
                for g in 0..ng {
                    for t in plan.launch..n {
                        let i = imps[g][t];
                        push(
                            &mut media,
                            t,
                            g as u32,
                            delivered[g][t],
                            i,
                            i * plan.clicks_per_imp[g][t],
                        );
                    }
                }
            } else {
                for t in plan.launch..n {
                    let s: f64 = (0..ng).map(|g| delivered[g][t]).sum();
                    let i: f64 = (0..ng).map(|g| imps[g][t]).sum();
                    // Click noise is national for national channels.
                    push(
                        &mut media,
                        t,
                        ng as u32,
                        s,
                        i,
                        i * plan.clicks_per_imp[0][t],
                    );
                }
            }
            if v2 {
                responses.push((resp, resp_up));
                continue;
            }
            for (g, row) in resp.iter().enumerate() {
                for (t, v) in row.iter().enumerate() {
                    contributions.day.push(t as i32);
                    contributions.geo.push(g as u32);
                    contributions.channel.push(ci as u32);
                    contributions.value.push(*v);
                    contrib_by_geo[g][t] += v;
                }
            }
        }

        let geo_ids: Vec<String> = cfg.geos.iter().map(|g| g.geo_id.clone()).collect();
        let mut media_geo_ids = geo_ids.clone();
        media_geo_ids.push(NATIONAL_GEO_ID.to_string());
        let (controls, control_names) = self.control_table();
        if v2 {
            let out = crate::v2::finish(
                &self,
                &delivered_all,
                responses,
                truth_channels,
                halos,
                &induced,
            )?;
            return Ok(WorldOutput {
                start_epoch_day: self.start,
                geo_ids,
                media_geo_ids,
                channel_ids: cfg.channels.iter().map(|c| c.channel_id.clone()).collect(),
                control_names,
                media,
                kpi: out.kpi,
                contributions: out.contributions,
                controls,
                stages: out.stages,
                stage_names: out.stage_names,
                platform: out.platform,
                truth: WorldTruth {
                    truth_version: TRUTH_VERSION.to_string(),
                    world_id: cfg.world_id.clone(),
                    world_hash,
                    generator_version: GENERATOR_VERSION.to_string(),
                    channels: out.truth_channels,
                    baseline_total: out.baseline_total,
                    kpi_total: out.kpi_total,
                    stages: Some(out.stage_truth),
                    long_run: out.long_run,
                    halos: out.halo_truth,
                },
                warnings: self.warnings,
            });
        }

        let mut kpi = KpiTable::default();
        let mut baseline_total = 0.0;
        let mut kpi_total = 0.0;
        for g in 0..ng {
            for t in 0..n {
                let b = self.baseline[g][t];
                let tv = b + contrib_by_geo[g][t];
                kpi.day.push(t as i32);
                kpi.geo.push(g as u32);
                kpi.baseline.push(b);
                kpi.true_value.push(tv);
                kpi.value.push(tv * self.tracking[t]);
                baseline_total += b;
                kpi_total += tv;
            }
        }

        Ok(WorldOutput {
            start_epoch_day: self.start,
            geo_ids,
            media_geo_ids,
            channel_ids: cfg.channels.iter().map(|c| c.channel_id.clone()).collect(),
            control_names,
            media,
            kpi,
            contributions,
            controls,
            stages: StageTable::default(),
            stage_names: Vec::new(),
            platform: PlatformTable::default(),
            truth: WorldTruth {
                truth_version: TRUTH_VERSION.to_string(),
                world_id: cfg.world_id.clone(),
                world_hash,
                generator_version: GENERATOR_VERSION.to_string(),
                channels: truth_channels,
                baseline_total,
                kpi_total,
                stages: None,
                long_run: None,
                halos: None,
            },
            warnings: self.warnings,
        })
    }

    fn control_table(&self) -> (ControlTable, Vec<String>) {
        let mut controls = ControlTable::default();
        let mut control_names = Vec::new();
        for c in self.controls.iter().filter(|c| c.observed) {
            let k = control_names.len() as u32;
            control_names.push(c.name.as_str().to_string());
            for g in 0..self.cfg.geos.len() {
                for t in 0..self.n {
                    controls.day.push(t as i32);
                    controls.geo.push(g as u32);
                    controls.control.push(k);
                    controls.value.push(c.value[g][t]);
                }
            }
        }
        (controls, control_names)
    }
}

/// On/off flights for one geo (1 or 0 per day), geometric lengths with mean `len`.
fn local_flights(
    seed: u64,
    geo: &str,
    channel: &str,
    n: usize,
    on_prob: f64,
    len: f64,
) -> Vec<f64> {
    let mut rng = stream(seed, Purpose::GeoFlights, geo, channel);
    let mut out = vec![0.0; n];
    let mut t = 0;
    while t < n {
        let l = if len <= 1.0 {
            1
        } else {
            let q = 1.0 - 1.0 / len;
            let u = uniform(&mut rng).max(1e-300);
            1 + (u.ln() / q.ln()).floor() as usize
        };
        let v = if uniform(&mut rng) < on_prob {
            1.0
        } else {
            0.0
        };
        for o in out.iter_mut().skip(t).take(l) {
            *o = v;
        }
        t += l;
    }
    out
}

/// Non-negative national spend shape for one channel.
fn policy_shape(
    ch: &WorldChannel,
    kind: SpendPolicyKind,
    p: &Params,
    z: &[f64],
    demand: &[f64],
    epoch: &[i64],
    seed: u64,
) -> Vec<f64> {
    let n = z.len();
    match kind {
        SpendPolicyKind::Calendar => {
            let burst = param(p, "burst", 0.5);
            let sd = param(p, "noise_sd", 0.15);
            (0..n)
                .map(|t| {
                    let doy = day_of_year(epoch[t]) as f64;
                    let season = (0.5 + 0.5 * (2.0 * PI * (doy - 330.0) / 365.25).cos()).powi(4);
                    (1.0 + burst * season).max(0.0) * mean_one_lognormal(sd, z[t])
                })
                .collect()
        }
        SpendPolicyKind::DemandFollowing | SpendPolicyKind::BudgetCapped => {
            let el = param(p, "elasticity", 1.0);
            let sd = param(
                p,
                "noise_sd",
                if kind == SpendPolicyKind::BudgetCapped {
                    0.3
                } else {
                    0.1
                },
            );
            let desired: Vec<f64> = (0..n)
                .map(|t| demand[t].max(1e-12).powf(el) * mean_one_lognormal(sd, z[t]))
                .collect();
            if kind == SpendPolicyKind::DemandFollowing {
                return desired;
            }
            let launch = ch.launch_day.min(n);
            let act = &desired[launch..];
            let mean = act.iter().sum::<f64>() / act.len().max(1) as f64;
            let cap = param(p, "cap_multiple", 1.3) * mean;
            desired.iter().map(|d| d.min(cap)).collect()
        }
        SpendPolicyKind::RandomFlights => {
            let on_prob = param(p, "on_prob", 0.6);
            let mean_len = param(p, "mean_flight_days", 14.0);
            let fixed = param(p, "flight_days", 0.0).round() as usize;
            let level_sd = param(p, "level_sd", 0.3);
            let normal_levels = param(p, "normal_levels", 0.0) != 0.0;
            let mut rng = stream(seed, Purpose::Flights, "", &ch.channel_id);
            let mut out = vec![0.0; n];
            let level_at = |t: usize| {
                if normal_levels {
                    (1.0 + level_sd * z[t]).max(0.0)
                } else {
                    mean_one_lognormal(level_sd, z[t])
                }
            };
            let launch = ch.launch_day.min(n);
            let mut first_live: Option<(usize, usize)> = None;
            let mut t = 0;
            while t < n {
                let len = if fixed > 0 {
                    fixed
                } else if mean_len <= 1.0 {
                    1
                } else {
                    // 1 + geometric, mean mean_len.
                    let q = 1.0 - 1.0 / mean_len;
                    let u = uniform(&mut rng).max(1e-300);
                    1 + (u.ln() / q.ln()).floor() as usize
                };
                let on = uniform(&mut rng) < on_prob;
                let level = if on { level_at(t) } else { 0.0 };
                for v in out.iter_mut().skip(t).take(len) {
                    *v = level;
                }
                if first_live.is_none() && t + len > launch {
                    first_live = Some((t, len));
                }
                t += len;
            }
            // A plan always has at least one flight after launch: if every
            // draw was "off", run the first flight that reaches past launch.
            if let Some((start, len)) = first_live
                && out[launch..].iter().all(|v| *v == 0.0)
            {
                let level = level_at(start).max(1e-6);
                for v in out.iter_mut().skip(start).take(len) {
                    *v = level;
                }
            }
            out
        }
    }
}

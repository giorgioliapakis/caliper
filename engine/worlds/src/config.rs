//! Serde mirror of `caliper.contracts.world` (Pydantic). Field names, defaults
//! and enum spellings match the Python contract exactly, and unknown fields are
//! rejected so drift between the two shows up as a parse error.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub type Params = BTreeMap<String, f64>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdstockFamily {
    Geometric,
    WeibullCdf,
    WeibullPdf,
    Delayed,
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldAdstock {
    #[serde(default = "default_adstock_family")]
    pub family: AdstockFamily,
    #[serde(default = "default_adstock_params")]
    pub params: Params,
    #[serde(default = "default_max_lag")]
    pub max_lag: usize,
}

fn default_adstock_family() -> AdstockFamily {
    AdstockFamily::Geometric
}
fn default_adstock_params() -> Params {
    Params::from([("decay".into(), 0.6)])
}
fn default_max_lag() -> usize {
    14
}

impl Default for WorldAdstock {
    fn default() -> Self {
        Self {
            family: default_adstock_family(),
            params: default_adstock_params(),
            max_lag: default_max_lag(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SaturationFamily {
    Hill,
    Tanh,
    Logistic,
    MichaelisMenten,
    PiecewiseLinear,
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldSaturation {
    #[serde(default = "default_sat_family")]
    pub family: SaturationFamily,
    #[serde(default = "default_sat_params")]
    pub params: Params,
}

fn default_sat_family() -> SaturationFamily {
    SaturationFamily::Hill
}
fn default_sat_params() -> Params {
    Params::from([("half_sat".into(), 1.0), ("slope".into(), 1.0)])
}

impl Default for WorldSaturation {
    fn default() -> Self {
        Self {
            family: default_sat_family(),
            params: default_sat_params(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpendPolicyKind {
    RandomFlights,
    Calendar,
    DemandFollowing,
    BudgetCapped,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpendPolicy {
    #[serde(default = "default_policy_kind")]
    pub kind: SpendPolicyKind,
    #[serde(default)]
    pub params: Params,
}

fn default_policy_kind() -> SpendPolicyKind {
    SpendPolicyKind::Calendar
}

impl Default for SpendPolicy {
    fn default() -> Self {
        Self {
            kind: default_policy_kind(),
            params: Params::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldChannel {
    pub channel_id: String,
    pub platform: String,
    #[serde(default = "yes")]
    pub has_geo: bool,
    pub mean_daily_spend: f64,
    #[serde(default = "default_cpm")]
    pub cpm: f64,
    #[serde(default = "default_ctr")]
    pub ctr: f64,
    #[serde(default)]
    pub spend_policy: SpendPolicy,
    #[serde(default)]
    pub adstock: WorldAdstock,
    #[serde(default)]
    pub saturation: WorldSaturation,
    pub true_roi: f64,
    #[serde(default)]
    pub launch_day: usize,
    /// Sd of a mean-one log-normal multiplier on the response, per geo and day.
    #[serde(default)]
    pub effect_noise_sd: f64,
    /// Sd of the mean-one log-normal noise on the realised CPM, per geo and day.
    #[serde(default = "default_cpm_noise_sd")]
    pub cpm_noise_sd: f64,
    /// Sd of the mean-one log-normal noise on the realised CTR, per geo and day.
    #[serde(default = "default_ctr_noise_sd")]
    pub ctr_noise_sd: f64,
    /// World version 2: direct effect on later funnel stages, as planned-world
    /// incremental units of that stage per unit of spend (on top of what flows
    /// through from earlier stages).
    #[serde(default)]
    pub stage_roi: BTreeMap<String, f64>,
    /// World version 2: which side of a marketplace the channel moves.
    #[serde(default)]
    pub side: Side,
    /// World version 2: what the ad platform reports as its conversions.
    #[serde(default)]
    pub reporting: Option<PlatformReporting>,
    /// World version 2: a geo channel that delivers only in these geos (one
    /// city's billboards). `None`: every geo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_ids: Option<Vec<String>>,
    /// World version 2: resolve the response (each geo's exposure normalisation, the
    /// saturation curve and the effect scale) on the plan this spend policy gives, without
    /// halos, instead of on the channel's own plan; `true_roi` then holds on that reference
    /// plan. So a study can change how spend is planned while the response curves stay
    /// fixed. `None`: the channel's own plan, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_policy: Option<SpendPolicy>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    #[default]
    Demand,
    Supply,
}

/// Platform-reported conversions for the first funnel stage (privacy-limited
/// attribution): `coverage` of the channel's true incremental conversions plus
/// `organic_credit` of the baseline conversions among the exposed, observed
/// with Poisson noise; geo-day counts below `threshold` are reported as 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlatformReporting {
    pub coverage: f64,
    #[serde(default)]
    pub organic_credit: f64,
    #[serde(default)]
    pub threshold: f64,
}

fn yes() -> bool {
    true
}
fn default_cpm_noise_sd() -> f64 {
    0.05
}
fn default_ctr_noise_sd() -> f64 {
    0.1
}
fn default_cpm() -> f64 {
    10.0
}
fn default_ctr() -> f64 {
    0.01
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldGeo {
    pub geo_id: String,
    pub name: String,
    pub population: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Correlation {
    pub channels: Vec<String>,
    pub rho: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Baseline {
    pub level_per_capita: f64,
    pub trend_per_year: f64,
    pub weekly_amplitude: f64,
    pub yearly_amplitude: f64,
    pub yearly_peak_day: f64,
    pub noise_sd: f64,
    pub geo_heterogeneity: f64,
    /// Rescale the per-geo multipliers so their population-weighted mean is
    /// exactly 1, which makes `level_per_capita` the national level even with few
    /// geos (world version 2, D186).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub normalize_geo_multipliers: bool,
    /// Days per year the yearly peak moves (a season that shifts, D701). 0: fixed.
    #[serde(skip_serializing_if = "is_zero")]
    pub yearly_peak_drift_per_year: f64,
    /// Fractional change per year of the yearly amplitude (a season that grows or
    /// fades, D701), linear in the starting amplitude, floored at zero. 0: fixed.
    #[serde(skip_serializing_if = "is_zero")]
    pub yearly_amplitude_change_per_year: f64,
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

impl Default for Baseline {
    fn default() -> Self {
        Self {
            level_per_capita: 0.002,
            trend_per_year: 0.05,
            weekly_amplitude: 0.1,
            yearly_amplitude: 0.2,
            yearly_peak_day: 335.0,
            noise_sd: 0.05,
            geo_heterogeneity: 0.2,
            normalize_geo_multipliers: false,
            yearly_peak_drift_per_year: 0.0,
            yearly_amplitude_change_per_year: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Promo {
    pub start_day: usize,
    pub days: usize,
    pub lift: f64,
    #[serde(default)]
    pub geo_ids: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakKind {
    LevelShift,
    EffectDecay,
    TrackingChange,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Break {
    pub kind: BreakKind,
    pub day: usize,
    pub magnitude: f64,
    #[serde(default)]
    pub channel_id: Option<String>,
    /// The geos a `level_shift` applies in (a regional demand change, D703); absent:
    /// every geo. Left out of the JSON when absent, so earlier configs hash as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_ids: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlName {
    PriceIndex,
    CompetitorSpend,
    Holiday,
    Weather,
    Gqv,
}

impl ControlName {
    pub fn as_str(self) -> &'static str {
        match self {
            ControlName::PriceIndex => "price_index",
            ControlName::CompetitorSpend => "competitor_spend",
            ControlName::Holiday => "holiday",
            ControlName::Weather => "weather",
            ControlName::Gqv => "gqv",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    pub name: ControlName,
    #[serde(default)]
    pub effect: f64,
    #[serde(default = "yes")]
    pub observed: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageKind {
    #[default]
    Conversion,
    Revenue,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageUnit {
    #[default]
    Count,
    Currency,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Observation {
    /// The value is the latent mean (noise lives in the baseline), as in version 1.
    #[default]
    None,
    Poisson,
    NegativeBinomial,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LagFamily {
    #[default]
    None,
    Geometric,
    Erlang,
}

/// Delay between entering a stage's previous stage and converting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageLag {
    #[serde(default)]
    pub family: LagFamily,
    #[serde(default)]
    pub mean_days: f64,
    #[serde(default = "default_lag_shape")]
    pub shape: u32,
}

fn default_lag_shape() -> u32 {
    2
}

impl Default for StageLag {
    fn default() -> Self {
        Self {
            family: LagFamily::None,
            mean_days: 0.0,
            shape: default_lag_shape(),
        }
    }
}

/// Survival of a paying cohort: a share `early_churn` leaves fast (mean 30
/// days), the rest churn at `monthly_churn` per month.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retention {
    #[serde(default)]
    pub early_churn: f64,
    pub monthly_churn: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FunnelStage {
    pub name: String,
    #[serde(default)]
    pub kind: StageKind,
    #[serde(default)]
    pub unit: StageUnit,
    /// Conversion stages after the first: the share of the previous stage
    /// that eventually converts.
    #[serde(default = "one")]
    pub rate: f64,
    #[serde(default)]
    pub lag: StageLag,
    /// Revenue stages: revenue per previous-stage unit (one-off), or monthly
    /// revenue per active unit when `retention` is set.
    #[serde(default)]
    pub value: f64,
    #[serde(default)]
    pub retention: Option<Retention>,
    #[serde(default)]
    pub observation: Observation,
    /// Negative binomial size (larger is closer to Poisson).
    #[serde(default = "default_dispersion")]
    pub dispersion: f64,
    /// The last this many days aren't settled yet: reported as unobserved.
    #[serde(default)]
    pub report_lag_days: usize,
}

fn one() -> f64 {
    1.0
}
fn default_dispersion() -> f64 {
    10.0
}

/// Word of mouth: each unit of `source_stage` brings `strength` extra
/// first-stage units, arriving with a geometric delay of mean `mean_lag_days`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Organic {
    pub source_stage: String,
    pub strength: f64,
    #[serde(default = "default_wom_lag")]
    pub mean_lag_days: f64,
}

fn default_wom_lag() -> f64 {
    30.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Funnel {
    pub stages: Vec<FunnelStage>,
    #[serde(default)]
    pub organic: Option<Organic>,
    /// Horizon for long-run truth: lagged conversions after the last day and
    /// revenue over each paying unit's first this many days.
    #[serde(default = "default_long_run_days")]
    pub long_run_days: usize,
}

fn default_long_run_days() -> usize {
    1095
}

/// Spend on `target` (e.g. brand search) follows queries that `source`
/// (e.g. TV) creates: target delivery is multiplied by
/// `1 + strength * a_source / xi_source` relative to the plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Halo {
    pub source: String,
    pub target: String,
    pub strength: f64,
}

/// Two-sided market: first-stage units are demand times
/// `(supply / mean planned supply) ^ supply_elasticity`; supply channels move
/// supply, which media make `supply_media_share` of in the plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Marketplace {
    pub supply_elasticity: f64,
    pub supply_media_share: f64,
}

/// A KPI tracking gap: the stage isn't observed on these days and geos.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KpiGap {
    pub start_day: usize,
    pub days: usize,
    #[serde(default)]
    pub geo_ids: Option<Vec<String>>,
    #[serde(default)]
    pub stages: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldConfig {
    #[serde(default = "default_world_version")]
    pub world_version: String,
    pub world_id: String,
    pub seed: u64,
    #[serde(default)]
    pub preset: Option<String>,
    /// ISO date `YYYY-MM-DD`.
    pub start_date: String,
    pub n_days: usize,
    #[serde(default = "default_kpi_name")]
    pub kpi_name: String,
    #[serde(default = "yes")]
    pub kpi_is_revenue: bool,
    #[serde(default = "default_currency")]
    pub currency: String,
    pub geos: Vec<WorldGeo>,
    pub channels: Vec<WorldChannel>,
    #[serde(default)]
    pub correlations: Vec<Correlation>,
    #[serde(default)]
    pub baseline: Baseline,
    #[serde(default)]
    pub promos: Vec<Promo>,
    #[serde(default)]
    pub breaks: Vec<Break>,
    #[serde(default)]
    pub controls: Vec<Control>,
    /// World version 2: funnel stages, count observation, lags and cohorts.
    #[serde(default)]
    pub funnel: Option<Funnel>,
    #[serde(default)]
    pub halos: Vec<Halo>,
    #[serde(default)]
    pub marketplace: Option<Marketplace>,
    #[serde(default)]
    pub kpi_gaps: Vec<KpiGap>,
}

impl WorldConfig {
    /// True if the config uses anything from world version 2.
    pub fn uses_v2(&self) -> bool {
        self.funnel.is_some()
            || self.baseline.normalize_geo_multipliers
            || !self.halos.is_empty()
            || self.marketplace.is_some()
            || !self.kpi_gaps.is_empty()
            || self.channels.iter().any(|c| {
                !c.stage_roi.is_empty()
                    || c.side != Side::Demand
                    || c.reporting.is_some()
                    || c.geo_ids.is_some()
                    || c.response_policy.is_some()
            })
    }
}

fn default_world_version() -> String {
    "1".into()
}
fn default_kpi_name() -> String {
    "revenue".into()
}
fn default_currency() -> String {
    "USD".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Intervention {
    pub channel_id: String,
    pub geo_ids: Vec<String>,
    pub start_day: usize,
    /// Exclusive.
    pub end_day: usize,
    pub spend_multiplier: f64,
    #[serde(default)]
    pub leak_fraction: f64,
    #[serde(default)]
    pub label: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelTruth {
    pub channel_id: String,
    pub roi: f64,
    pub mroi: f64,
    pub contribution: f64,
    pub spend: f64,
}

/// Truth for one funnel stage (world version 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageTruth {
    pub stage: String,
    pub unit: StageUnit,
    pub channels: Vec<ChannelTruth>,
    pub baseline_total: f64,
    pub kpi_total: f64,
}

/// Long-run truth: what in-window spend eventually produces (world version 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LongRunTruth {
    pub stage: String,
    pub unit: StageUnit,
    pub horizon_days: usize,
    pub channels: Vec<ChannelTruth>,
    /// Funnels with word of mouth: each channel's long-run value split into what
    /// its own customers bring (direct) and what the loop adds (D230).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub growth_loop: Option<LoopTruth>,
}

/// A growth loop (word of mouth, referrals, public profiles) and what it adds to
/// each channel. `gain` is the loop's viral coefficient k: first-stage units each
/// first-stage unit eventually brings back in one round; `multiplier` is its
/// steady-state long-run multiplier `1 / (1 - k)`. Per channel, `direct` is the
/// funnel run with the loop switched off for that channel's own units, `looped`
/// the rest, so `direct + looped` is the long-run contribution (D230).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopTruth {
    pub source_stage: String,
    pub gain: f64,
    pub mean_lag_days: f64,
    pub multiplier: f64,
    pub channels: Vec<LoopChannelTruth>,
}

/// One channel's long-run value split by the loop (long-run stage and horizon),
/// with the KPI stage's split over the history window next to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopChannelTruth {
    pub channel_id: String,
    pub spend: f64,
    /// Long-run contribution without the loop, and what the loop adds.
    pub direct: f64,
    pub looped: f64,
    pub direct_roi: f64,
    pub direct_mroi: f64,
    /// `(direct + looped) / direct`: the channel's realised loop multiplier.
    pub multiplier: f64,
    /// The KPI stage over the history: without the loop, and what it adds.
    pub kpi_direct: f64,
    pub kpi_looped: f64,
}

/// Spend and first-stage contribution on `target` caused by `source` (brand
/// search that TV creates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HaloTruth {
    pub source: String,
    pub target: String,
    pub induced_spend: f64,
    pub induced_contribution: f64,
}

pub const TRUTH_VERSION: &str = "2";

fn default_truth_version() -> String {
    "1".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldTruth {
    #[serde(default = "default_truth_version")]
    pub truth_version: String,
    pub world_id: String,
    pub world_hash: String,
    pub generator_version: String,
    pub channels: Vec<ChannelTruth>,
    pub baseline_total: f64,
    pub kpi_total: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stages: Option<Vec<StageTruth>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_run: Option<LongRunTruth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halos: Option<Vec<HaloTruth>>,
}

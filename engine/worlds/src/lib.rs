//! Synthetic marketing worlds with known ground truth (brief section 7.1).
//!
//! A [`WorldConfig`] (mirroring `caliper.contracts.world`) plus a list of
//! [`Intervention`]s determines a world exactly. [`simulate`] returns the
//! media, KPI, contribution and control tables as columns, plus the
//! [`WorldTruth`] engines are scored against. See [`sim`] for the generative
//! model and the common-random-numbers guarantee.

pub mod blocks;
pub mod calendar;
pub mod config;
pub mod funnel;
pub mod rng;
pub mod sim;
mod v2;

pub use config::{Intervention, WorldConfig, WorldTruth};
pub use sim::{
    GENERATOR_VERSION, NATIONAL_GEO_ID, WorldOutput, sha256_hex, simulate, simulate_with_hash,
};

#[derive(Debug, thiserror::Error)]
pub enum WorldError {
    #[error("invalid world: {0}")]
    Invalid(String),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

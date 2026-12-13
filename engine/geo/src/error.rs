//! Errors.

use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum GeoError {
    #[error("shape mismatch: {0}")]
    Shape(String),
    #[error("invalid input: {0}")]
    Invalid(String),
    /// The design search or placebo generation found nothing usable. The
    /// message says what to relax, as meridian-geox does.
    #[error("{0}")]
    NoValidCandidates(String),
}

pub type Result<T> = std::result::Result<T, GeoError>;

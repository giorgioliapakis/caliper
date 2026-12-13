use thiserror::Error;

#[derive(Debug, Error)]
pub enum VoiError {
    #[error("shape: {0}")]
    Shape(String),
    #[error("invalid input: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, VoiError>;

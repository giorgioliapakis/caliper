//! Errors.

/// Why a screen could not run.
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
pub enum ScreenError {
    #[error("invalid input: {0}")]
    Input(String),
    #[error("invalid hyperparameters: {0}")]
    Hyper(String),
    #[error("ridge did not converge within {0} coordinate passes")]
    NoConvergence(usize),
}

pub type Result<T> = std::result::Result<T, ScreenError>;

pub(crate) fn input(msg: impl Into<String>) -> ScreenError {
    ScreenError::Input(msg.into())
}

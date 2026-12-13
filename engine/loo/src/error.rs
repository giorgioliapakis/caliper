/// Errors from malformed inputs. Numerical failures (a tail that can't be
/// fitted) are not errors: they give `k_hat = inf`, as in R loo.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LooError {
    #[error("log_lik has {len} values but the shape is {n_samples} samples x {n_obs} observations")]
    Shape {
        len: usize,
        n_samples: usize,
        n_obs: usize,
    },
    #[error("need at least {min} {what}, got {got}")]
    TooFew {
        what: &'static str,
        min: usize,
        got: usize,
    },
    #[error("{what} must be finite; found {value} at index {index}")]
    NonFinite {
        what: &'static str,
        index: usize,
        value: f64,
    },
    #[error("r_eff must have 1 or {n_obs} values, got {got}")]
    REffLen { n_obs: usize, got: usize },
    #[error("r_eff must be positive and finite, got {0}")]
    REff(f64),
    #[error("{0}")]
    Invalid(String),
}

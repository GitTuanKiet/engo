//! Vector-index-local error and result types.

/// Vector-index-local result type.
pub type VectorResult<T> = std::result::Result<T, VectorError>;

/// Errors returned by turbovec-backed vector indexing and search.
#[derive(Debug, thiserror::Error)]
pub enum VectorError {
    /// Filesystem or shard file I/O failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization/deserialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Turbovec index construction failed.
    #[error("turbovec construction error: {0}")]
    TurbovecConstruct(#[from] turbovec::ConstructError),

    /// Turbovec add operation failed.
    #[error("turbovec add error: {0}")]
    TurbovecAdd(#[from] turbovec::AddError),

    /// User input is invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Shard recovery or lock invariant failed.
    #[error("recovery error: {0}")]
    Recovery(String),
}

impl VectorError {
    /// Build an invalid-input error.
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }

    /// Build a recovery error.
    pub(crate) fn recovery(message: impl Into<String>) -> Self {
        Self::Recovery(message.into())
    }
}

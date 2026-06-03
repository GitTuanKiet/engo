//! Error and result types for embedding backends.

/// Result type returned by embedding backends.
pub type EmbeddingResult<T> = Result<T, EmbeddingError>;

/// Errors returned by embedding providers and validation.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    /// Backend-specific failure from a local model or remote API.
    #[error("embedding provider failed: {0}")]
    Provider(String),

    /// The caller supplied an empty batch.
    #[error("empty input")]
    EmptyInput,

    /// The caller supplied invalid text or configuration.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A produced vector did not match the configured dimension.
    #[error("invalid embedding dimension: expected {expected}, got {actual}")]
    InvalidDimension {
        /// Expected vector dimension.
        expected: usize,
        /// Actual vector dimension.
        actual: usize,
    },

    /// The provider returned a different number of vectors than requested.
    #[error("embedding batch length mismatch: expected {expected}, got {actual}")]
    BatchLengthMismatch {
        /// Expected number of vectors.
        expected: usize,
        /// Actual number of vectors.
        actual: usize,
    },

    /// Recovery or lock invariant failed.
    #[error("recovery error: {0}")]
    Recovery(String),
}

impl EmbeddingError {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

//! Error and result types for reranking backends.

use crate::store::DocumentId;

/// Result type returned by reranking backends.
pub type RerankResult<T> = Result<T, RerankError>;

/// Errors returned by reranking providers and validation.
#[derive(Debug, thiserror::Error)]
pub enum RerankError {
    /// Backend-specific failure from a local model or remote API.
    #[error("reranking provider failed: {0}")]
    Provider(String),

    /// The caller supplied an empty document batch.
    #[error("empty input")]
    EmptyInput,

    /// The caller supplied invalid text or configuration.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// The provider returned a different number of scores than requested.
    #[error("reranking batch length mismatch: expected {expected}, got {actual}")]
    BatchLengthMismatch {
        /// Expected number of scores.
        expected: usize,
        /// Actual number of scores.
        actual: usize,
    },

    /// The provider returned a non-finite score.
    #[error("invalid reranking score for document row {id:?}: {score}")]
    InvalidScore {
        /// Document row associated with the invalid score.
        id: DocumentId,
        /// Invalid score value.
        score: f32,
    },

    /// Recovery or lock invariant failed.
    #[error("recovery error: {0}")]
    Recovery(String),
}

impl RerankError {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

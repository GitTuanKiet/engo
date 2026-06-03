//! Error and result types for the collection layer.

use std::path::PathBuf;
use thiserror::Error;

/// Result type for collection operations.
pub type CollectionResult<T> = std::result::Result<T, CollectionError>;

/// Errors returned by collection operations.
#[derive(Debug, Error)]
pub enum CollectionError {
    /// Filesystem or database I/O failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Store operation failed.
    #[error("store error: {0}")]
    Store(#[from] crate::store::StoreError),

    /// Lexical index operation failed.
    #[error("lexical error: {0}")]
    Lexical(#[from] crate::lexical::LexicalError),

    /// Search operation failed.
    #[error("search error: {0}")]
    Search(#[from] crate::search::SearchError),

    /// Vector index operation failed.
    #[error("vector error: {0}")]
    Vector(#[from] crate::vector::VectorError),

    /// Embedding manager failed.
    #[error("embedding error: {0}")]
    Embedding(#[from] crate::embedding::EmbeddingError),

    /// Reranker manager failed.
    #[error("rerank error: {0}")]
    Rerank(#[from] crate::rerank::RerankError),

    /// User input is invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A requested collection or record is missing.
    #[error("not found: {0}")]
    NotFound(String),

    /// An operation cannot proceed because of a conflict.
    #[error("conflict: {0}")]
    Conflict(String),

    /// Oplog or manifest recovery failed.
    #[error("recovery error: {0}")]
    Recovery(String),

    /// The store files are inconsistent.
    #[error("store at {path} is inconsistent: {reason}")]
    InconsistentStore {
        /// Store path.
        path: PathBuf,
        /// Reason.
        reason: String,
    },
}

impl CollectionError {
    /// Build an invalid-input error.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }

    /// Build a not-found error.
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::NotFound(message.into())
    }

    /// Build a conflict error.
    pub fn conflict(message: impl Into<String>) -> Self {
        Self::Conflict(message.into())
    }
}

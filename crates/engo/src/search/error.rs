//! Search-local error and result types.

use thiserror::Error;

/// Search-local result type.
pub type SearchResult<T> = std::result::Result<T, SearchError>;

/// Errors returned while executing a search snapshot.
#[derive(Debug, Error)]
pub enum SearchError {
    /// Lexical retrieval failed.
    #[error("lexical error: {0}")]
    Lexical(#[from] crate::lexical::LexicalError),

    /// Source-of-truth store hydration failed.
    #[error("store error: {0}")]
    Store(#[from] crate::store::StoreError),

    /// User input is invalid for search.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Snapshot or index recovery invariant failed.
    #[error("recovery error: {0}")]
    Recovery(String),
}

impl SearchError {
    /// Build an invalid-input error.
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

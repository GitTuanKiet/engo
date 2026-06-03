//! Lexical-index-local error and result types.

use thiserror::Error;

/// Lexical-index-local result type.
pub type LexicalResult<T> = std::result::Result<T, LexicalError>;

/// Errors returned by Tantivy-backed lexical indexing and search.
#[derive(Debug, Error)]
pub enum LexicalError {
    /// Filesystem or index-directory I/O failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Tantivy index operation failed.
    #[error("tantivy error: {0}")]
    Tantivy(#[from] tantivy::TantivyError),

    /// Tantivy query parsing failed.
    #[error("tantivy query parser error: {0}")]
    TantivyQuery(#[from] tantivy::query::QueryParserError),

    /// User input or indexed metadata is invalid.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Index recovery or snapshot invariant failed.
    #[error("recovery error: {0}")]
    Recovery(String),
}

impl LexicalError {
    /// Build an invalid-input error.
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }

    /// Build a recovery error.
    pub(crate) fn recovery(message: impl Into<String>) -> Self {
        Self::Recovery(message.into())
    }
}

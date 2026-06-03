//! Error and result types for engo.

use thiserror::Error;

/// Crate-wide result type.
pub type Result<T> = std::result::Result<T, EngoError>;

/// Errors returned by engo operations.
#[derive(Debug, Error)]
pub enum EngoError {
    /// Collection operation failed.
    #[error("collection error: {0}")]
    Collection(#[from] crate::collection::CollectionError),

    /// Source-of-truth store operation failed.
    #[error("store error: {0}")]
    Store(#[from] crate::store::StoreError),

    /// Lexical index operation failed.
    #[error("lexical error: {0}")]
    Lexical(#[from] crate::lexical::LexicalError),

    /// Search operation failed.
    #[error("search error: {0}")]
    Search(#[from] crate::search::SearchError),

    /// Embedding backend failed.
    #[error("embedding error: {0}")]
    Embedding(#[from] crate::embedding::EmbeddingError),

    /// Reranking backend failed.
    #[error("rerank error: {0}")]
    Rerank(#[from] crate::rerank::RerankError),

    /// Vector index operation failed.
    #[error("vector error: {0}")]
    Vector(#[from] crate::vector::VectorError),
}

//! Store-local error and result types.

/// Store-local result type.
pub type StoreResult<T> = std::result::Result<T, StoreError>;

/// Errors returned by source-of-truth store operations.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// Filesystem or database file I/O failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// redb database error.
    #[error("redb error: {0}")]
    Redb(#[from] ::redb::Error),

    /// redb database error.
    #[error("redb database error: {0}")]
    RedbDatabase(#[from] ::redb::DatabaseError),

    /// redb transaction error.
    #[error("redb transaction error: {0}")]
    RedbTransaction(#[from] ::redb::TransactionError),

    /// redb table error.
    #[error("redb table error: {0}")]
    RedbTable(#[from] ::redb::TableError),

    /// redb storage error.
    #[error("redb storage error: {0}")]
    RedbStorage(#[from] ::redb::StorageError),

    /// redb commit error.
    #[error("redb commit error: {0}")]
    RedbCommit(#[from] ::redb::CommitError),

    /// rkyv serialization/deserialization failed.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// JSON serialization/deserialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// User input is invalid for the store.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A requested store record is missing.
    #[error("not found: {0}")]
    NotFound(String),

    /// A write cannot proceed because of current store state.
    #[error("conflict: {0}")]
    Conflict(String),
}

impl StoreError {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }

    pub(crate) fn not_found(message: impl Into<String>) -> Self {
        Self::NotFound(message.into())
    }

    pub(crate) fn conflict(message: impl Into<String>) -> Self {
        Self::Conflict(message.into())
    }
}

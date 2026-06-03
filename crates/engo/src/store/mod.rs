//! redb-backed source-of-truth store and replay-complete oplog.

mod error;
mod id;
mod oplog;
mod records;
mod redb;

pub use error::{StoreError, StoreResult};
pub use id::{CollectionId, DocumentId, OpId, Revision, VectorShardId};
pub use oplog::{OplogState, WriteOperation};
pub use records::{
    ChunkVisibilityStats, DeleteResult, DocumentRecord, MetadataValue, PutResult, StoredDocument, merge_metadata,
};
pub use redb::DocumentStore;

/// Current timestamp in milliseconds since UNIX epoch.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
}

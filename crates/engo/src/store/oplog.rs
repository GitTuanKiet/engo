//! Replay-complete write operation metadata.

use serde::{Deserialize, Serialize};

use crate::collection::PutDocumentRequest;
use crate::store::{CollectionId, OpId, Revision};

/// Oplog state for cross-index write coordination.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OplogState {
    /// Entry allocated.
    Pending,
    /// Canonical payload is in database.
    PayloadWritten,
    /// Lexical changes were submitted to Tantivy writer.
    LexicalIndexed,
    /// Vector changes were submitted to vector writer.
    VectorIndexed,
    /// Tantivy commit succeeded.
    LexicalCommitted,
    /// Vector shard was persisted.
    VectorPersisted,
    /// Collection/shard manifests were published.
    ManifestPublished,
    /// Search snapshot was swapped.
    SnapshotPublished,
    /// Operation is fully committed.
    Committed,
    /// Operation was rolled back.
    RolledBack,
}

/// Replay-complete write operation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WriteOperation {
    /// Operation ID.
    pub op_id: OpId,
    /// Collection ID.
    pub collection_id: CollectionId,
    /// Previous revision.
    pub previous_revision: Revision,
    /// Target revision.
    pub target_revision: Revision,
    /// Caller-visible document ID.
    pub doc_id: String,
    /// Old row IDs, if update/delete.
    pub old_ids: Vec<u64>,
    /// New row IDs, if put/update.
    pub new_ids: Vec<u64>,
    /// Full request payload for replay.
    pub put_payload: Option<PutDocumentRequest>,
    /// Current state.
    pub state: OplogState,
    /// Created timestamp.
    pub created_at_ms: u64,
    /// Updated timestamp.
    pub updated_at_ms: u64,
}

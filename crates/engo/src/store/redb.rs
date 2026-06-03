//! redb implementation of the flattened document store.

use std::fs;
use std::path::{Path, PathBuf};

use ::redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};

use super::error::{StoreError, StoreResult};
use super::oplog::{OplogState, WriteOperation};
use super::records::{
    ChunkVisibilityStats, DeleteResult, DocumentRecord, MetadataValue, PutResult, StoredDocument, merge_metadata,
    stored_documents,
};
use crate::collection::{InputChunk, PutDocumentRequest};
use crate::store::{CollectionId, DocumentId, OpId, Revision};

const TABLE_DOCUMENTS: TableDefinition<u64, &[u8]> = TableDefinition::new("documents");
const TABLE_COUNTERS: TableDefinition<&str, u64> = TableDefinition::new("counters");
const TABLE_OPLOG: TableDefinition<u64, &[u8]> = TableDefinition::new("oplog");

const NEXT_ID: &str = "next_id";
const NEXT_OP_ID: &str = "next_op_id";
const CURRENT_REVISION: &str = "current_revision";

/// redb-backed per-collection document store.
pub struct DocumentStore {
    path: PathBuf,
    db: Database,
}

impl DocumentStore {
    /// Open or create a store.
    pub fn open(path: impl AsRef<Path>) -> StoreResult<Self> {
        let path = path.as_ref().to_path_buf();
        fs::create_dir_all(&path)?;
        let db_path = path.join("store.redb");
        let db = Database::create(db_path)?;
        let wtxn = db.begin_write()?;
        {
            let mut counters = wtxn.open_table(TABLE_COUNTERS)?;
            init_counter(&mut counters, NEXT_ID, 1)?;
            init_counter(&mut counters, NEXT_OP_ID, 1)?;
            init_counter(&mut counters, CURRENT_REVISION, 0)?;
            wtxn.open_table(TABLE_DOCUMENTS)?;
            wtxn.open_table(TABLE_OPLOG)?;
        }
        wtxn.commit()?;
        Ok(Self { path, db })
    }

    /// Return the store path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Current source-of-truth revision.
    pub fn current_revision(&self) -> StoreResult<Revision> {
        let rtxn = self.db.begin_read()?;
        let counters = rtxn.open_table(TABLE_COUNTERS)?;
        Ok(Revision(
            counters.get(CURRENT_REVISION)?.map(|g| g.value()).unwrap_or(0),
        ))
    }

    /// Put/update a logical document atomically in database and create an oplog entry.
    pub fn put_document(
        &self,
        collection_id: CollectionId,
        request: &PutDocumentRequest,
        now_ms: u64,
    ) -> StoreResult<PutResult> {
        if request.chunks.is_empty() {
            return Err(StoreError::invalid("put_document requires at least one chunk"));
        }

        let wtxn = self.db.begin_write()?;
        let (op, chunks, old_chunks) = {
            let mut counters = wtxn.open_table(TABLE_COUNTERS)?;
            let previous = Revision(counters.get(CURRENT_REVISION)?.map(|g| g.value()).unwrap_or(0));
            if let Some(expected) = request.expected_revision {
                if expected != previous {
                    return Err(StoreError::conflict(format!(
                        "expected revision {}, current revision {}",
                        expected.0, previous.0
                    )));
                }
            }

            let target = Revision(previous.0 + 1);
            let op_id = OpId(next_counter(&mut counters, NEXT_OP_ID)?);
            let mut documents = wtxn.open_table(TABLE_DOCUMENTS)?;

            let mut old_chunks = Vec::new();
            let old_ids = live_ids_for_doc(&documents, &request.external_id, previous)?;
            for id in &old_ids {
                let mut record = {
                    let Some(record_guard) = documents.get(*id)? else {
                        continue;
                    };
                    deserialize_document(record_guard.value())?
                };
                record.deleted_revision = Some(target.0);
                record.updated_revision = target.0;
                record.updated_at_ms = now_ms;
                let bytes =
                    rkyv::to_bytes::<rkyv::rancor::Error>(&record).map_err(|e| StoreError::Serialization(e.to_string()))?;
                documents.insert(*id, bytes.as_slice())?;
                old_chunks.push(record);
            }

            let mut chunks = Vec::with_capacity(request.chunks.len());
            for input in &request.chunks {
                validate_input_chunk(input)?;
                let id = next_counter(&mut counters, NEXT_ID)?;
                let metadata = merge_metadata(&request.metadata, &input.metadata);
                let record = DocumentRecord {
                    id,
                    doc_id: request.external_id.clone(),
                    title: request.title.clone(),
                    chunk_no: input.chunk_no,
                    text: input.text.clone(),
                    vector: input.vector.clone(),
                    metadata: MetadataValue::from(metadata),
                    source_path: input.source_path.clone(),
                    created_revision: target.0,
                    updated_revision: target.0,
                    deleted_revision: None,
                    created_at_ms: now_ms,
                    updated_at_ms: now_ms,
                };
                let bytes =
                    rkyv::to_bytes::<rkyv::rancor::Error>(&record).map_err(|e| StoreError::Serialization(e.to_string()))?;
                documents.insert(id, bytes.as_slice())?;
                chunks.push(record);
            }

            let op = WriteOperation {
                op_id,
                collection_id,
                previous_revision: previous,
                target_revision: target,
                doc_id: request.external_id.clone(),
                old_ids,
                new_ids: chunks.iter().map(|chunk| chunk.id).collect(),
                put_payload: Some(request.clone()),
                state: OplogState::PayloadWritten,
                created_at_ms: now_ms,
                updated_at_ms: now_ms,
            };

            let op_bytes = serde_json::to_vec(&op)?;
            let mut oplog = wtxn.open_table(TABLE_OPLOG)?;
            oplog.insert(op_id.0, op_bytes.as_slice())?;
            counters.insert(CURRENT_REVISION, target.0)?;

            (op, chunks, old_chunks)
        };
        wtxn.commit()?;

        Ok(PutResult { op, chunks, old_chunks })
    }

    /// Delete a live logical document by caller-visible document ID.
    pub fn delete_document(&self, collection_id: CollectionId, doc_id: &str, now_ms: u64) -> StoreResult<DeleteResult> {
        let wtxn = self.db.begin_write()?;
        let (op, chunks) = {
            let mut counters = wtxn.open_table(TABLE_COUNTERS)?;
            let previous = Revision(counters.get(CURRENT_REVISION)?.map(|g| g.value()).unwrap_or(0));
            let target = Revision(previous.0 + 1);
            let op_id = OpId(next_counter(&mut counters, NEXT_OP_ID)?);
            let mut documents = wtxn.open_table(TABLE_DOCUMENTS)?;
            let old_ids = live_ids_for_doc(&documents, doc_id, previous)?;
            if old_ids.is_empty() {
                return Err(StoreError::not_found(format!("document {doc_id}")));
            }

            let mut chunks = Vec::with_capacity(old_ids.len());
            for id in &old_ids {
                let mut record = {
                    let Some(record_guard) = documents.get(*id)? else {
                        continue;
                    };
                    deserialize_document(record_guard.value())?
                };
                record.deleted_revision = Some(target.0);
                record.updated_revision = target.0;
                record.updated_at_ms = now_ms;
                let bytes =
                    rkyv::to_bytes::<rkyv::rancor::Error>(&record).map_err(|e| StoreError::Serialization(e.to_string()))?;
                documents.insert(*id, bytes.as_slice())?;
                chunks.push(record);
            }

            let op = WriteOperation {
                op_id,
                collection_id,
                previous_revision: previous,
                target_revision: target,
                doc_id: doc_id.to_owned(),
                old_ids,
                new_ids: Vec::new(),
                put_payload: None,
                state: OplogState::PayloadWritten,
                created_at_ms: now_ms,
                updated_at_ms: now_ms,
            };

            let op_bytes = serde_json::to_vec(&op)?;
            let mut oplog = wtxn.open_table(TABLE_OPLOG)?;
            oplog.insert(op_id.0, op_bytes.as_slice())?;
            counters.insert(CURRENT_REVISION, target.0)?;

            (op, chunks)
        };
        wtxn.commit()?;
        Ok(DeleteResult { op, chunks })
    }

    /// Update an operation state.
    pub fn set_op_state(&self, op_id: OpId, state: OplogState, now_ms: u64) -> StoreResult<()> {
        let wtxn = self.db.begin_write()?;
        {
            let mut oplog = wtxn.open_table(TABLE_OPLOG)?;
            let op = {
                let Some(op_guard) = oplog.get(op_id.0)? else {
                    return Err(StoreError::not_found(format!("op {}", op_id.0)));
                };
                let mut op: WriteOperation = serde_json::from_slice(op_guard.value())?;
                op.state = state;
                op.updated_at_ms = now_ms;
                op
            };
            let op_bytes = serde_json::to_vec(&op)?;
            oplog.insert(op_id.0, op_bytes.as_slice())?;
        }
        wtxn.commit()?;
        Ok(())
    }

    /// List incomplete operations for recovery.
    pub fn pending_ops(&self) -> StoreResult<Vec<WriteOperation>> {
        let rtxn = self.db.begin_read()?;
        let oplog = rtxn.open_table(TABLE_OPLOG)?;
        let mut out = Vec::new();
        for item in oplog.iter()? {
            let (_, value_guard) = item?;
            let op: WriteOperation = serde_json::from_slice(value_guard.value())?;
            if !matches!(op.state, OplogState::Committed | OplogState::RolledBack) {
                out.push(op);
            }
        }
        out.sort_by_key(|op| op.op_id);
        Ok(out)
    }

    /// Return all rows visible at current store state.
    pub fn live_chunks(&self) -> StoreResult<Vec<DocumentRecord>> {
        let revision = self.current_revision()?;
        self.visible_chunks_at(revision)
    }

    /// Return current live/tombstoned row counters.
    pub fn chunk_visibility_stats(&self) -> StoreResult<ChunkVisibilityStats> {
        let revision = self.current_revision()?;
        let rtxn = self.db.begin_read()?;
        let documents = rtxn.open_table(TABLE_DOCUMENTS)?;
        let mut stats = ChunkVisibilityStats::default();
        for item in documents.iter()? {
            let (_, record_guard) = item?;
            let record = deserialize_document(record_guard.value())?;
            if record.is_visible_at(revision) {
                stats.live_chunks += 1;
            } else if record.deleted_revision.is_some() {
                stats.tombstoned_chunks += 1;
            }
        }
        Ok(stats)
    }

    /// Physically remove tombstones whose deletion revision is older than retention.
    pub fn prune_tombstones_before(&self, min_retention_revision: Revision) -> StoreResult<usize> {
        let wtxn = self.db.begin_write()?;
        let mut removed = 0_usize;
        {
            let documents = wtxn.open_table(TABLE_DOCUMENTS)?;
            let mut ids = Vec::new();
            for item in documents.iter()? {
                let (id_guard, record_guard) = item?;
                let record = deserialize_document(record_guard.value())?;
                if record
                    .deleted_revision
                    .is_some_and(|deleted| deleted <= min_retention_revision.0)
                {
                    ids.push(id_guard.value());
                }
            }
            drop(documents);

            let mut documents = wtxn.open_table(TABLE_DOCUMENTS)?;
            for id in ids {
                if documents.remove(id)?.is_some() {
                    removed += 1;
                }
            }
        }
        wtxn.commit()?;
        Ok(removed)
    }

    /// Return all rows visible at `revision`.
    pub fn visible_chunks_at(&self, revision: Revision) -> StoreResult<Vec<DocumentRecord>> {
        let rtxn = self.db.begin_read()?;
        let documents = rtxn.open_table(TABLE_DOCUMENTS)?;
        let mut out = Vec::new();
        for item in documents.iter()? {
            let (_, record_guard) = item?;
            let record = deserialize_document(record_guard.value())?;
            if record.is_visible_at(revision) {
                out.push(record);
            }
        }
        Ok(out)
    }

    /// Validate and hydrate a row at snapshot revision.
    pub fn get_document_at(&self, document_id: DocumentId, revision: Revision) -> StoreResult<Option<DocumentRecord>> {
        let rtxn = self.db.begin_read()?;
        let documents = rtxn.open_table(TABLE_DOCUMENTS)?;
        let Some(record_guard) = documents.get(document_id.0)? else {
            return Ok(None);
        };
        let record = deserialize_document(record_guard.value())?;
        if !record.is_visible_at(revision) {
            return Ok(None);
        }
        Ok(Some(record))
    }

    /// Get a live logical document by caller-visible document ID at the current revision.
    pub fn get_document_by_external_id(&self, doc_id: &str) -> StoreResult<Vec<StoredDocument>> {
        let revision = self.current_revision()?;
        let rtxn = self.db.begin_read()?;
        let documents = rtxn.open_table(TABLE_DOCUMENTS)?;
        let mut records = Vec::new();
        for item in documents.iter()? {
            let (_, record_guard) = item?;
            let record = deserialize_document(record_guard.value())?;
            if record.doc_id == doc_id && record.is_visible_at(revision) {
                records.push(record);
            }
        }
        records.sort_by_key(|record| (record.chunk_no, record.id));
        Ok(stored_documents(doc_id.to_owned(), &records))
    }
}

fn init_counter(counters: &mut ::redb::Table<'_, &str, u64>, key: &str, value: u64) -> StoreResult<()> {
    if counters.get(key)?.is_none() {
        counters.insert(key, value)?;
    }
    Ok(())
}

fn next_counter(counters: &mut ::redb::Table<'_, &str, u64>, key: &str) -> StoreResult<u64> {
    let current = counters.get(key)?.map(|g| g.value()).unwrap_or(1);
    counters.insert(key, current + 1)?;
    Ok(current)
}

fn validate_input_chunk(chunk: &InputChunk) -> StoreResult<()> {
    if chunk.text.trim().is_empty() {
        return Err(StoreError::invalid("chunk text must not be empty"));
    }
    if chunk.vector.is_empty() {
        return Err(StoreError::invalid("chunk vector must not be empty"));
    }
    Ok(())
}

fn live_ids_for_doc(documents: &::redb::Table<'_, u64, &[u8]>, doc_id: &str, revision: Revision) -> StoreResult<Vec<u64>> {
    let mut ids = Vec::new();
    for item in documents.iter()? {
        let (id_guard, record_guard) = item?;
        let record = deserialize_document(record_guard.value())?;
        if record.doc_id == doc_id && record.is_visible_at(revision) {
            ids.push(id_guard.value());
        }
    }
    Ok(ids)
}

fn deserialize_document(bytes: &[u8]) -> StoreResult<DocumentRecord> {
    let alignment = std::mem::align_of::<rkyv::Archived<DocumentRecord>>().max(16);
    if (bytes.as_ptr() as usize) % alignment == 0 {
        let archived = rkyv::access::<rkyv::Archived<DocumentRecord>, rkyv::rancor::Error>(bytes)
            .map_err(|e| StoreError::Serialization(e.to_string()))?;
        rkyv::deserialize::<DocumentRecord, rkyv::rancor::Error>(archived)
            .map_err(|e| StoreError::Serialization(e.to_string()))
    } else {
        let mut aligned = rkyv::util::AlignedVec::<16>::new();
        aligned.extend_from_slice(bytes);
        let archived = rkyv::access::<rkyv::Archived<DocumentRecord>, rkyv::rancor::Error>(&aligned)
            .map_err(|e| StoreError::Serialization(e.to_string()))?;
        rkyv::deserialize::<DocumentRecord, rkyv::rancor::Error>(archived)
            .map_err(|e| StoreError::Serialization(e.to_string()))
    }
}

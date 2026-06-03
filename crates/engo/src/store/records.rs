//! Store records and rkyv-compatible payload types.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::oplog::WriteOperation;
use crate::store::{DocumentId, Revision};

/// Source-of-truth row. Documents and chunks are the same store entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct DocumentRecord {
    /// Internal numeric row ID.
    pub id: u64,
    /// Caller-visible document ID.
    pub doc_id: String,
    /// Optional title.
    pub title: Option<String>,
    /// Caller-visible ordinal within a logical document.
    pub chunk_no: u32,
    /// Text payload.
    pub text: String,
    /// Dense vector payload retained for replay/rebuild.
    pub vector: Vec<f32>,
    /// Canonical merged metadata.
    pub metadata: MetadataValue,
    /// Optional source path.
    pub source_path: Option<String>,
    /// Revision when created.
    pub created_revision: u64,
    /// Last update revision.
    pub updated_revision: u64,
    /// Revision when deleted.
    pub deleted_revision: Option<u64>,
    /// Created timestamp in milliseconds since epoch.
    pub created_at_ms: u64,
    /// Updated timestamp in milliseconds since epoch.
    pub updated_at_ms: u64,
}

impl DocumentRecord {
    /// Internal ID as a document/row identifier.
    pub const fn document_id(&self) -> DocumentId {
        DocumentId(self.id)
    }

    /// True if visible at `revision`.
    pub fn is_visible_at(&self, revision: Revision) -> bool {
        self.created_revision <= revision.0 && self.deleted_revision.map_or(true, |deleted| deleted > revision.0)
    }
}

/// Result of source-of-truth put mutation.
#[derive(Clone, Debug)]
pub struct PutResult {
    /// Oplog entry.
    pub op: WriteOperation,
    /// New rows.
    pub chunks: Vec<DocumentRecord>,
    /// Old rows made invisible by this put.
    pub old_chunks: Vec<DocumentRecord>,
}

/// Result of source-of-truth delete mutation.
#[derive(Clone, Debug)]
pub struct DeleteResult {
    /// Oplog entry.
    pub op: WriteOperation,
    /// Deleted rows.
    pub chunks: Vec<DocumentRecord>,
}

/// Current row visibility counters used by background maintenance.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ChunkVisibilityStats {
    /// Rows visible at the current revision.
    pub live_chunks: usize,
    /// Rows that have been tombstoned at or before the current revision.
    pub tombstoned_chunks: usize,
}

impl ChunkVisibilityStats {
    /// Total stored rows.
    pub const fn total_chunks(self) -> usize {
        self.live_chunks + self.tombstoned_chunks
    }

    /// Fraction of stored rows that are tombstoned.
    pub fn tombstone_ratio(self) -> f64 {
        let total = self.total_chunks();
        if total == 0 {
            return 0.0;
        }
        self.tombstoned_chunks as f64 / total as f64
    }
}

/// Stored logical document returned by `get_document`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredDocument {
    /// Internal numeric ID for this row/chunk.
    pub document_id: DocumentId,
    /// Caller-visible document ID.
    pub external_id: String,
    /// Title.
    pub title: Option<String>,
    /// Chunk ordinal.
    pub chunk_no: u32,
    /// Text payload.
    pub text: String,
    /// Metadata.
    pub metadata: Value,
    /// Optional source path.
    pub source_path: Option<String>,
    /// Revision when this row became visible.
    pub created_revision: Revision,
    /// Revision when this row was deleted.
    pub deleted_revision: Option<Revision>,
}

pub(crate) fn stored_documents(doc_id: String, records: &[DocumentRecord]) -> Vec<StoredDocument> {
    records
        .iter()
        .map(|record| StoredDocument {
            document_id: record.document_id(),
            external_id: doc_id.clone(),
            title: record.title.clone(),
            chunk_no: record.chunk_no,
            text: record.text.clone(),
            metadata: record.metadata.clone().into(),
            source_path: record.source_path.clone(),
            created_revision: Revision(record.created_revision),
            deleted_revision: record.deleted_revision.map(Revision),
        })
        .collect()
}

/// Helper used internally for JSON metadata projection.
pub fn merge_metadata(document: &Value, chunk: &Value) -> Value {
    let mut merged = BTreeMap::new();
    if let Value::Object(map) = document {
        for (key, value) in map {
            merged.insert(key.clone(), value.clone());
        }
    }
    if let Value::Object(map) = chunk {
        for (key, value) in map {
            merged.insert(key.clone(), value.clone());
        }
    }
    Value::Object(merged.into_iter().collect())
}

/// An rkyv-compatible representation of serde_json::Value for store metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[rkyv(
    bytecheck(
        bounds(
            __C: rkyv::validation::ArchiveContext,
            <__C as rkyv::rancor::Fallible>::Error: rkyv::rancor::Source,
        )
    ),
    serialize_bounds(
        __S: rkyv::ser::Writer + rkyv::ser::Allocator,
    ),
    deserialize_bounds(
        __D: rkyv::rancor::Fallible,
        <__D as rkyv::rancor::Fallible>::Error: rkyv::rancor::Source,
    ),
)]
pub enum MetadataValue {
    /// Representing a JSON null value.
    Null,
    /// Representing a boolean value.
    Bool(bool),
    /// Representing a 64-bit integer.
    I64(i64),
    /// Representing a 64-bit floating point number.
    F64(f64),
    /// Representing a string value.
    String(String),
    /// Representing a list of metadata values.
    Array(#[rkyv(omit_bounds)] Vec<MetadataValue>),
    /// Representing a map/dictionary of key-value metadata pairs.
    Object(#[rkyv(omit_bounds)] Vec<(String, MetadataValue)>),
}

impl From<serde_json::Value> for MetadataValue {
    fn from(value: serde_json::Value) -> Self {
        match value {
            serde_json::Value::Null => Self::Null,
            serde_json::Value::Bool(b) => Self::Bool(b),
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Self::I64(i)
                } else if let Some(f) = n.as_f64() {
                    Self::F64(f)
                } else {
                    Self::F64(n.as_f64().unwrap_or(0.0))
                }
            }
            serde_json::Value::String(s) => Self::String(s),
            serde_json::Value::Array(arr) => Self::Array(arr.into_iter().map(MetadataValue::from).collect()),
            serde_json::Value::Object(map) => {
                let mut vec = map
                    .into_iter()
                    .map(|(k, v)| (k, MetadataValue::from(v)))
                    .collect::<Vec<_>>();
                vec.sort_by(|(k1, _), (k2, _)| k1.cmp(k2));
                Self::Object(vec)
            }
        }
    }
}

impl From<MetadataValue> for serde_json::Value {
    fn from(value: MetadataValue) -> Self {
        match value {
            MetadataValue::Null => Self::Null,
            MetadataValue::Bool(b) => Self::Bool(b),
            MetadataValue::I64(i) => Self::Number(serde_json::Number::from(i)),
            MetadataValue::F64(f) => serde_json::Number::from_f64(f).map(Self::Number).unwrap_or(Self::Null),
            MetadataValue::String(s) => Self::String(s),
            MetadataValue::Array(arr) => Self::Array(arr.into_iter().map(serde_json::Value::from).collect()),
            MetadataValue::Object(vec) => {
                Self::Object(vec.into_iter().map(|(k, v)| (k, serde_json::Value::from(v))).collect())
            }
        }
    }
}

impl From<&ArchivedMetadataValue> for serde_json::Value {
    fn from(value: &ArchivedMetadataValue) -> Self {
        match value {
            ArchivedMetadataValue::Null => Self::Null,
            ArchivedMetadataValue::Bool(b) => Self::Bool(*b),
            ArchivedMetadataValue::I64(i) => {
                let native_i: i64 = (*i).into();
                Self::Number(serde_json::Number::from(native_i))
            }
            ArchivedMetadataValue::F64(f) => {
                let native_f: f64 = (*f).into();
                serde_json::Number::from_f64(native_f)
                    .map(Self::Number)
                    .unwrap_or(Self::Null)
            }
            ArchivedMetadataValue::String(s) => Self::String(s.as_str().to_owned()),
            ArchivedMetadataValue::Array(arr) => Self::Array(arr.iter().map(serde_json::Value::from).collect()),
            ArchivedMetadataValue::Object(vec) => Self::Object(
                vec.iter()
                    .map(|item| (item.0.as_str().to_owned(), serde_json::Value::from(&item.1)))
                    .collect(),
            ),
        }
    }
}

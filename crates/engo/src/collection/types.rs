//! Public collection configuration and write payload types.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::search::SearchMode;
use crate::store::{CollectionId, OpId, Revision};

/// Declared metadata field type that may be projected into retrieval indexes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum MetadataFieldKind {
    /// Exact string/token value.
    String,
    /// Facet/path-like string value.
    Facet,
    /// Signed integer.
    I64,
    /// Unsigned integer.
    U64,
    /// Floating-point number.
    F64,
    /// Boolean value.
    Bool,
}

/// Metadata field promoted from the canonical JSON payload into indexes.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IndexedFieldConfig {
    /// Logical field name used in filters.
    pub name: String,
    /// Dot-separated path in the metadata JSON object.
    pub path: String,
    /// Declared value type.
    pub kind: MetadataFieldKind,
    /// Whether text search should include the field.
    pub searchable: bool,
    /// Whether filters may target the field.
    pub filterable: bool,
    /// Whether the field should be indexed as a facet/path value.
    pub facetable: bool,
    /// Whether Tantivy should store the projected value.
    pub stored: bool,
}

impl IndexedFieldConfig {
    /// Build a filterable string field under `metadata.<name>`.
    pub fn metadata_string(name: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            path: format!("metadata.{name}"),
            name,
            kind: MetadataFieldKind::String,
            searchable: false,
            filterable: true,
            facetable: false,
            stored: true,
        }
    }
}

/// Collection creation/open configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollectionConfig {
    /// Human-readable collection name.
    pub name: String,
    /// Embedding dimensionality.
    pub dim: usize,
    /// Turbovec quantization bit width.
    pub bit_width: usize,
    /// Metadata fields promoted into lexical filtering.
    pub indexed_fields: Vec<IndexedFieldConfig>,
    /// Default candidate overfetch multiplier.
    pub candidate_overfetch: usize,
    /// Default hybrid search mode.
    pub default_search_mode: SearchMode,
    /// Maximum chunks before sealing an active vector shard.
    pub max_active_chunks: usize,
}

impl CollectionConfig {
    /// Create a config with default indexing options.
    pub fn new(name: impl Into<String>, dim: usize) -> Self {
        Self {
            name: name.into(),
            dim,
            ..Self::default()
        }
    }
}

impl Default for CollectionConfig {
    fn default() -> Self {
        Self {
            name: "default".to_owned(),
            dim: 1536,
            bit_width: 4,
            indexed_fields: Vec::new(),
            candidate_overfetch: 4,
            default_search_mode: SearchMode::ParallelRrf,
            max_active_chunks: 100_000,
        }
    }
}

/// Document-level input. A document contains one or more searchable chunks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PutDocumentRequest {
    /// Target collection.
    pub collection: CollectionId,
    /// Stable external ID supplied by the caller.
    pub external_id: String,
    /// Optional title stored with the document and indexed lexically.
    pub title: Option<String>,
    /// Canonical document metadata.
    pub metadata: Value,
    /// Searchable chunks.
    pub chunks: Vec<InputChunk>,
    /// Optional expected previous revision for compare-and-set updates.
    pub expected_revision: Option<Revision>,
    /// Requested write acknowledgement level.
    pub ack: WriteAckLevel,
}

/// Searchable chunk input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputChunk {
    /// Optional caller-provided chunk ordinal.
    pub chunk_no: u32,
    /// Text body indexed by Tantivy.
    pub text: String,
    /// Dense embedding indexed by turbovec.
    #[serde(default)]
    pub vector: Vec<f32>,
    /// Chunk metadata merged with document metadata for filtering/hydration.
    pub metadata: Value,
    /// Optional source path.
    pub source_path: Option<String>,
}

/// Requested durability/visibility level for a write.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum WriteAckLevel {
    /// Operation was accepted into the oplog.
    Accepted,
    /// Source-of-truth payload is durable and recoverable.
    Durable,
    /// The write is visible through a newly published search snapshot.
    #[default]
    Searchable,
}

/// Actual write acknowledgement returned by the engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteAck {
    /// Operation identifier.
    pub op_id: OpId,
    /// Revision assigned to the operation.
    pub revision: Revision,
    /// Level satisfied by this call.
    pub level: WriteAckLevel,
}
